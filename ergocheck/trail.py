"""Where did your Bedrock requests actually run? Read it from CloudTrail.

Bedrock logs cross-Region requests in the Region you called (the source Region). The event for the API call carries
`additionalEventData.inferenceRegion`. For ConverseStream and InvokeModelWithResponseStream, Bedrock also writes a
stream-completion event (`eventType` "AwsServiceEvent") after the stream ends. That event keeps the Region and token
counts under `serviceEventDetails.AdditionalEventData.additionalEntries` (capital A), has no `requestParameters`,
and names the model only in `resources`. It is not an API call, so it must not be counted as one: it is joined back to
its call through `serviceEventDetails.parentRequestId`.

Input can be CloudTrail Event history (LookupEvents, live through boto3), the JSON that
`aws cloudtrail lookup-events` prints, trail log files from S3 (`{"Records": [...]}`, gzipped or not), a JSON list of
events, or JSON Lines. Nothing about who made a call (identity, IP address, access key, request IDs) is printed.
"""

import gzip
import json
import os
import time
from datetime import datetime, timedelta, timezone

from .regions import INDIA, label

BEDROCK_SOURCE = "bedrock.amazonaws.com"
INVOKE_NAMES = {"InvokeModel", "InvokeModelWithResponseStream", "Converse", "ConverseStream"}


# ---------------------------------------------------------------- reading events

def _events_from_obj(obj):
    if isinstance(obj, list):
        for item in obj:
            yield from _events_from_obj(item)
    elif isinstance(obj, dict):
        if "Records" in obj and isinstance(obj["Records"], list):  # trail log file
            yield from obj["Records"]
        elif "Events" in obj and isinstance(obj["Events"], list):  # lookup-events output
            yield from _events_from_obj(obj["Events"])
        elif "CloudTrailEvent" in obj:  # one LookupEvents entry: the full event is a JSON string
            raw = obj["CloudTrailEvent"]
            yield json.loads(raw) if isinstance(raw, str) else raw
        elif "eventName" in obj or "eventSource" in obj:
            yield obj


def read_text(text):
    """Events from a JSON document or from JSON Lines."""
    text = text.strip()
    if not text:
        return []
    try:
        return list(_events_from_obj(json.loads(text)))
    except json.JSONDecodeError:
        events = []
        for line in text.splitlines():
            line = line.strip()
            if line:
                events.extend(_events_from_obj(json.loads(line)))
        return events


def read_paths(paths):
    """Events from files and folders (.json, .json.gz, .jsonl); folders are walked."""
    events = []
    for path in paths:
        if os.path.isdir(path):
            for root, _dirs, files in os.walk(path):
                for name in sorted(files):
                    if name.endswith((".json", ".json.gz", ".jsonl", ".gz")):
                        events.extend(read_paths([os.path.join(root, name)]))
            continue
        with open(path, "rb") as fh:
            data = fh.read()
        if data[:2] == b"\x1f\x8b":
            data = gzip.decompress(data)
        events.extend(read_text(data.decode("utf-8")))
    return events


def lookup(client, start, end, sleep=0.6, max_pages=200):
    """Bedrock events from CloudTrail Event history (management events, last 90 days) of the client's Region.

    LookupEvents is limited to 2 requests per second per account and Region, hence the pause between pages.
    """
    kwargs = {"LookupAttributes": [{"AttributeKey": "EventSource", "AttributeValue": BEDROCK_SOURCE}],
              "StartTime": start, "EndTime": end, "MaxResults": 50}
    events = []
    for page in range(max_pages):
        resp = client.lookup_events(**kwargs)
        events.extend(_events_from_obj(resp.get("Events", [])))
        token = resp.get("NextToken")
        if not token:
            break
        kwargs["NextToken"] = token
        if sleep:
            time.sleep(sleep)
    return events


# ---------------------------------------------------------------- fields

def _ci(d, *keys):
    """Nested dict lookup that ignores the case of each key."""
    for key in keys:
        if not isinstance(d, dict):
            return None
        hit = d.get(key)
        if hit is None:
            low = key.lower()
            hit = next((v for k, v in d.items() if k.lower() == low), None)
        d = hit
    return d


def inference_region(ev):
    return (_ci(ev, "additionalEventData", "inferenceRegion")
            or _ci(ev, "serviceEventDetails", "additionalEventData", "additionalEntries", "inferenceRegion")
            or _ci(ev, "serviceEventDetails", "additionalEventData", "inferenceRegion"))


def tokens(ev):
    for path in (("serviceEventDetails", "additionalEventData", "additionalEntries"), ("additionalEventData",)):
        d = _ci(ev, *path)
        if isinstance(d, dict) and ("inputTokens" in d or "outputTokens" in d):
            return d.get("inputTokens"), d.get("outputTokens")
    return None, None


def model_of(ev):
    """The model or inference profile a call named, else the model resource on a stream-completion event."""
    mid = _ci(ev, "requestParameters", "modelId")
    if mid:
        return mid.split("/")[-1]
    for res in ev.get("resources") or []:
        arn = res.get("ARN") or res.get("arn") or ""
        if "foundation-model/" in arn or "inference-profile/" in arn:
            return arn.split("/")[-1]
    return None


def _when(ev):
    t = ev.get("eventTime")
    if isinstance(t, datetime):
        return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return t


# ---------------------------------------------------------------- analysis

def invocations(events, match=None):
    """One row per model invocation (AwsApiCall), with the Region it ran in and its token counts.

    A stream-completion event fills in what its API call lacks. Rows are sorted by time and carry no identities.
    """
    calls, completions = [], {}
    for ev in events:
        if ev.get("eventSource") not in (None, BEDROCK_SOURCE) or ev.get("eventName") not in INVOKE_NAMES:
            continue
        if ev.get("eventType") == "AwsServiceEvent":
            parent = _ci(ev, "serviceEventDetails", "parentRequestId")
            completions[parent or id(ev)] = ev
        else:
            calls.append(ev)
    rows, used = [], set()
    for ev in calls:
        done = completions.get(ev.get("requestID"))
        if done is not None:
            used.add(ev.get("requestID"))
        model = model_of(ev) or (model_of(done) if done else None)
        tin, tout = tokens(ev)
        if done is not None and tin is None and tout is None:
            tin, tout = tokens(done)
        rows.append({"time": _when(ev), "event": ev.get("eventName"), "source_region": ev.get("awsRegion"),
                     "inference_region": inference_region(ev) or (inference_region(done) if done else None),
                     "model": model, "input_tokens": tin, "output_tokens": tout,
                     "error": ev.get("errorCode"), "stream_completed": done is not None})
    # completions whose API call is outside the window or missing from the input
    for key, done in completions.items():
        if key in used:
            continue
        tin, tout = tokens(done)
        rows.append({"time": _when(done), "event": done.get("eventName") + " (completion only)",
                     "source_region": done.get("awsRegion"), "inference_region": inference_region(done),
                     "model": model_of(done), "input_tokens": tin, "output_tokens": tout, "error": None,
                     "stream_completed": True})
    if match:
        rows = [r for r in rows if r["model"] and match.lower() in r["model"].lower()]
    rows.sort(key=lambda r: r["time"] or "")
    return rows


def summarize(rows):
    by_region, outside, unknown, failed = {}, 0, 0, 0
    tin = tout = 0
    for r in rows:
        if r["error"]:
            failed += 1
            continue
        reg = r["inference_region"]
        by_region[reg or "unknown"] = by_region.get(reg or "unknown", 0) + 1
        if reg is None:
            unknown += 1
        elif reg not in INDIA:
            outside += 1
        tin += r["input_tokens"] or 0
        tout += r["output_tokens"] or 0
    ok = sum(by_region.values())
    return {"invocations": len(rows), "failed": failed, "succeeded": ok, "by_inference_region": by_region,
            "outside_india": outside, "region_unknown": unknown, "input_tokens": tin, "output_tokens": tout}


def render(rows, summary, show_rows=True):
    lines = []
    if show_rows:
        for r in rows:
            where = label(r["inference_region"]) if r["inference_region"] else "not recorded"
            tok = "" if r["input_tokens"] is None else f'  in {r["input_tokens"]} / out {r["output_tokens"]} tokens'
            err = f'  ERROR {r["error"]}' if r["error"] else ""
            lines.append(f'{r["time"]}  {r["event"]:<30} {r["model"] or "?":<28} called {r["source_region"]}'
                         f' -> ran in {where}{tok}{err}')
        lines.append("")
    s = summary
    lines.append(f'{s["invocations"]} invocation(s): {s["succeeded"]} succeeded, {s["failed"]} failed')
    for reg, n in sorted(s["by_inference_region"].items(), key=lambda x: (-x[1], x[0])):
        tag = "" if reg == "unknown" else ("  (India)" if reg in INDIA else "  (outside India)")
        lines.append(f"  ran in {label(reg) if reg != 'unknown' else 'Region not recorded'}: {n}{tag}")
    if s["succeeded"]:
        lines.append(f'Outside India: {s["outside_india"]} of {s["succeeded"]}'
                     + (f' ({s["region_unknown"]} with no Region recorded)' if s["region_unknown"] else ""))
    if s["input_tokens"] or s["output_tokens"]:
        lines.append(f'Tokens logged: {s["input_tokens"]} in, {s["output_tokens"]} out')
    return "\n".join(lines)


def window(minutes=None, start=None, end=None):
    end = end or datetime.now(timezone.utc)
    start = start or end - timedelta(minutes=minutes or 60)
    return start, end
