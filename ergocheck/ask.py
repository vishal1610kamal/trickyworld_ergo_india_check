"""Send one prompt to Ergo and time it: time to first token, time to first answer token, total time, tokens, cost.

Two transports:

* Converse (ConverseStream) through boto3, signed with your normal AWS credentials (a profile, SSO, a role).
* The OpenAI-compatible Chat Completions endpoint with a Bedrock API key in AWS_BEARER_TOKEN_BEDROCK, which is what
  OpenCode, Codex and LiteLLM use. This path needs only the standard library.

Ergo always reasons and spends part of the output limit on reasoning before it answers, so the default output limit
is 8,192 tokens, the floor AWS recommends. A run that stops on the limit before any answer text is reported as such.
"""

import json
import time
import urllib.error
import urllib.request

from . import cost as costmod

DEFAULT_MODEL = "global.amazon.ergo-1.0"
DEFAULT_MAX_TOKENS = 8192


def converse_stream(client, prompt, model=DEFAULT_MODEL, max_tokens=DEFAULT_MAX_TOKENS, system=None, extra=None,
                    clock=time.perf_counter):
    """Run one ConverseStream request on a boto3 bedrock-runtime client and measure it."""
    kwargs = {"modelId": model, "messages": [{"role": "user", "content": [{"text": prompt}]}],
              "inferenceConfig": {"maxTokens": max_tokens}}
    if system:
        kwargs["system"] = [{"text": system}]
    if extra:
        kwargs["additionalModelRequestFields"] = extra
    t0 = clock()
    resp = client.converse_stream(**kwargs)
    first_any = first_text = None
    text, reasoning_chars, usage, metrics, stop = [], 0, {}, {}, None
    for ev in resp["stream"]:
        if "contentBlockDelta" in ev:
            delta = ev["contentBlockDelta"].get("delta", {})
            now = clock() - t0
            if first_any is None:
                first_any = now
            if "text" in delta:
                if first_text is None and delta["text"]:
                    first_text = now
                text.append(delta["text"])
            elif "reasoningContent" in delta:
                reasoning_chars += len(delta["reasoningContent"].get("text", "") or "")
        elif "messageStop" in ev:
            stop = ev["messageStop"].get("stopReason")
        elif "metadata" in ev:
            usage = ev["metadata"].get("usage", {}) or {}
            metrics = ev["metadata"].get("metrics", {}) or {}
    total = clock() - t0
    return _result(model, "converse", first_any, first_text, total, "".join(text), reasoning_chars, stop,
                   input_tokens=usage.get("inputTokens", 0), output_tokens=usage.get("outputTokens", 0),
                   cache_read=usage.get("cacheReadInputTokens", 0) or 0,
                   cache_write=usage.get("cacheWriteInputTokens", 0) or 0,
                   server_latency_ms=metrics.get("latencyMs"))


def chat_stream(base_url, api_key, prompt, model=DEFAULT_MODEL, max_tokens=DEFAULT_MAX_TOKENS, effort=None,
                system=None, include_usage=True, timeout=600, opener=urllib.request.urlopen, clock=time.perf_counter):
    """Run one streaming Chat Completions request against Bedrock's OpenAI-compatible endpoint and measure it."""
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    body = {"model": model, "messages": messages, "max_completion_tokens": max_tokens, "stream": True}
    if include_usage:
        body["stream_options"] = {"include_usage": True}
    if effort:
        body["reasoning_effort"] = effort
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json",
                                          "Accept": "text/event-stream"}, method="POST")
    t0 = clock()
    first_any = first_text = None
    text, reasoning_chars, usage, stop = [], 0, {}, None
    try:
        resp = opener(req, timeout=timeout)
    except urllib.error.HTTPError as err:
        detail = err.read().decode("utf-8", "replace")[:500]
        raise RuntimeError(f"HTTP {err.code} from {base_url}: {detail}") from None
    with resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            for choice in obj.get("choices") or []:
                delta = choice.get("delta") or {}
                now = clock() - t0
                reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                content = delta.get("content")
                if (reasoning or content) and first_any is None:
                    first_any = now
                if reasoning:
                    reasoning_chars += len(reasoning)
                if content:
                    if first_text is None:
                        first_text = now
                    text.append(content)
                if choice.get("finish_reason"):
                    stop = choice["finish_reason"]
    total = clock() - t0
    cached = ((usage.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0
    reasoning_tokens = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
    return _result(model, "chat-completions", first_any, first_text, total, "".join(text), reasoning_chars, stop,
                   input_tokens=max(0, (usage.get("prompt_tokens") or 0) - cached),
                   output_tokens=usage.get("completion_tokens") or 0, cache_read=cached, cache_write=0,
                   reasoning_tokens=reasoning_tokens)


def _result(model, transport, first_any, first_text, total, text, reasoning_chars, stop, input_tokens,
            output_tokens, cache_read, cache_write, server_latency_ms=None, reasoning_tokens=None):
    try:
        price = costmod.cost(input_tokens, output_tokens, cache_read, cache_write, costmod.profile_of(model))
    except ValueError:
        price = None
    return {"model": model, "transport": transport, "first_token_s": _r(first_any), "first_answer_s": _r(first_text),
            "total_s": _r(total), "server_latency_ms": server_latency_ms, "stop_reason": stop,
            "input_tokens": input_tokens, "output_tokens": output_tokens, "cache_read_tokens": cache_read,
            "cache_write_tokens": cache_write, "reasoning_tokens": reasoning_tokens,
            "reasoning_chars": reasoning_chars, "answer_chars": len(text),
            "answer_tokens_per_s": _r(output_tokens / (total - first_any)) if first_any is not None and total > first_any else None,
            "cost_usd": round(price["total"], 8) if price else None,
            "empty_answer": not text.strip(), "answer": text}


def _r(x):
    return None if x is None else round(x, 3)


def render(res, show_answer=True):
    lines = [f'{res["model"]} via {res["transport"]}: stop reason {res["stop_reason"]}',
             f'  first token after {res["first_token_s"]} s, first answer text after {res["first_answer_s"]} s,'
             f' done after {res["total_s"]} s',
             f'  tokens: {res["input_tokens"]} in, {res["output_tokens"]} out'
             + (f' ({res["reasoning_tokens"]} reasoning)' if res["reasoning_tokens"] is not None else "")
             + (f', {res["cache_read_tokens"]} cache read' if res["cache_read_tokens"] else ""),
             f'  reasoning text streamed: {res["reasoning_chars"]} chars; answer: {res["answer_chars"]} chars']
    if res["answer_tokens_per_s"] is not None:
        lines.append(f'  output rate after the first token: {res["answer_tokens_per_s"]} tokens/s')
    if res["cost_usd"] is not None:
        lines.append(f'  cost at list price: ${res["cost_usd"]:.6f}')
    if res["empty_answer"]:
        lines.append("  NO ANSWER TEXT: raise the output limit (Ergo reasons first; AWS says keep it at 8,192 or more)")
    if show_answer and res["answer"]:
        lines.append("--- answer ---")
        lines.append(res["answer"].strip())
    return "\n".join(lines)
