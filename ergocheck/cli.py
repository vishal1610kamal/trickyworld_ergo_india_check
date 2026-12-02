"""Command line: python3 -m ergocheck <routes|profiles|ask|trail|fit|cost> ..."""

import argparse
import json
import os
import sys
from datetime import datetime, timezone

from . import __version__, ask, cost, fit, profiles, routes, trail

ERGO_GLOBAL = "global.amazon.ergo-1.0"


def _session(args):
    try:
        import boto3  # optional: only the commands that call AWS need it
    except ImportError:
        sys.exit("This command calls AWS and needs boto3: pip install boto3")
    return boto3.Session(profile_name=args.aws_profile or None, region_name=args.region)


def _when(text):
    t = datetime.fromisoformat(text.replace("Z", "+00:00"))
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def _print_json(obj):
    print(json.dumps(obj, indent=2, default=str))


def cmd_routes(args):
    source = routes.DocsSource(folder=args.docs_dir)
    results = routes.survey(args.region, source, match=args.model, today=args.as_of)
    if args.json:
        _print_json(results)
    else:
        print(routes.render(results, args.region, show_all=args.all))
    return 0


def cmd_profiles(args):
    client = _session(args).client("bedrock", region_name=args.region)
    if args.list is not None:
        ids = profiles.list_ids(client, prefix=args.list or None)
        if args.json:
            _print_json(ids)
            return 0
        if not ids:
            print(f"No system-defined inference profiles starting with {args.list!r} in {args.region}")
        for pid in ids:
            print(profiles.render(profiles.describe(client, pid)) if args.describe else pid)
        return 0
    rows = [profiles.describe(client, pid) for pid in (args.id or [ERGO_GLOBAL])]
    if args.json:
        _print_json(rows)
    else:
        print("\n".join(profiles.render(r) for r in rows))
    return 0


def cmd_ask(args):
    prompt = args.prompt
    if args.prompt_file:
        with open(args.prompt_file, encoding="utf-8") as fh:
            prompt = fh.read()
    if not prompt:
        sys.exit("Give --prompt or --prompt-file")
    extra = json.loads(args.extra) if args.extra else None
    results = []
    for _ in range(args.repeat):
        if args.bearer:
            key = os.environ.get("AWS_BEARER_TOKEN_BEDROCK")
            if not key:
                sys.exit("Set AWS_BEARER_TOKEN_BEDROCK to a Bedrock API key (or drop --bearer to use AWS credentials)")
            base = args.base_url or f"https://bedrock-runtime.{args.region}.amazonaws.com/openai/v1"
            res = ask.chat_stream(base, key, prompt, args.model, args.max_tokens, args.effort, args.system,
                                  include_usage=not args.no_usage)
        else:
            if args.effort and not extra:
                extra = {"reasoning_effort": args.effort}
            client = _session(args).client("bedrock-runtime", region_name=args.region)
            res = ask.converse_stream(client, prompt, args.model, args.max_tokens, args.system, extra)
        res["source_region"] = args.region
        results.append(res)
        if not args.json:
            print(ask.render(res, show_answer=not args.quiet))
            print()
    if args.json:
        _print_json(results if args.repeat > 1 else results[0])
    return 0


def cmd_trail(args):
    if args.file:
        events = trail.read_paths(args.file)
    else:
        start, end = trail.window(args.minutes, _when(args.start) if args.start else None,
                                  _when(args.end) if args.end else None)
        client = _session(args).client("cloudtrail", region_name=args.region)
        events = trail.lookup(client, start, end)
    rows = trail.invocations(events, match=args.model)
    summary = trail.summarize(rows)
    if args.json:
        _print_json({"rows": rows, "summary": summary})
    else:
        print(trail.render(rows, summary, show_rows=not args.quiet))
    return 1 if (args.fail_outside_india and summary["outside_india"]) else 0


def cmd_fit(args):
    if args.config:
        with open(args.config, encoding="utf-8") as fh:
            cfg = json.load(fh)
    else:
        cfg = fit.hf_config(args.repo or fit.MEASURED["mxfp4"][0])
    if args.weights_gb:
        weights = int(args.weights_gb * fit.GB)
    elif args.repo:
        weights = fit.hf_weight_bytes(args.repo)
    else:
        weights = fit.MEASURED[args.variant][1]
    p = fit.plan(cfg, weights, args.context, args.sequences, args.kv_dtype, args.gpu_mem, args.gpus, args.reserve)
    if args.json:
        _print_json(p)
    else:
        print(fit.render(p))
    return 0


def cmd_cost(args):
    profile = args.profile or cost.profile_of(args.model)
    parts = cost.cost(args.input, args.output, args.cache_read, args.cache_write, profile)
    if args.json:
        _print_json({"profile": profile, "prices_as_of": cost.PRICES_AS_OF, **parts})
    else:
        print(cost.render(parts, profile, args.inr, args.gst))
    return 0


def build_parser():
    ap = argparse.ArgumentParser(prog="ergocheck", description="Amazon Ergo from India: where it runs, what it "
                                 "costs, what self-hosting needs.")
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def aws(p, region="ap-south-1"):
        p.add_argument("--region", default=region, help=f"AWS Region you call from (default {region}, Mumbai)")
        p.add_argument("--aws-profile", help="named profile from your AWS config (default: the normal credential chain)")

    p = sub.add_parser("routes", help="which Bedrock models have an option that keeps requests in India (from AWS docs)")
    p.add_argument("--region", default="ap-south-1", help="Region to read the table for (default ap-south-1)")
    p.add_argument("--model", help="only models whose provider or name contains this text, e.g. ergo or kimi")
    p.add_argument("--docs-dir", help="read the availability page and model cards from saved .md copies here")
    p.add_argument("--all", action="store_true", help="also list models with no option in that Region, or past their end date")
    p.add_argument("--as-of", metavar="YYYY-MM-DD", help="judge end-of-life dates as of this day (default: today)")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_routes)

    p = sub.add_parser("profiles", help="ask Bedrock where an inference profile can send requests (free, read-only)")
    aws(p)
    p.add_argument("--id", action="append", help=f"inference profile ID (repeatable; default {ERGO_GLOBAL})")
    p.add_argument("--list", nargs="?", const="", metavar="PREFIX",
                   help="list system-defined profiles, optionally only those starting with PREFIX such as in.")
    p.add_argument("--describe", action="store_true", help="with --list: also show each profile's Regions")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_profiles)

    p = sub.add_parser("ask", help="send a prompt and time it (this costs money: a few cents at most per run)")
    aws(p)
    p.add_argument("--prompt")
    p.add_argument("--prompt-file")
    p.add_argument("--system")
    p.add_argument("--model", default=ERGO_GLOBAL)
    p.add_argument("--max-tokens", type=int, default=ask.DEFAULT_MAX_TOKENS)
    p.add_argument("--effort", choices=["low", "medium", "high", "xhigh", "max"],
                   help="reasoning effort (Chat Completions reasoning_effort; with Converse it is sent as an "
                        "additional model request field)")
    p.add_argument("--extra", help="JSON for Converse additionalModelRequestFields")
    p.add_argument("--bearer", action="store_true",
                   help="use the OpenAI-compatible endpoint with AWS_BEARER_TOKEN_BEDROCK instead of AWS credentials")
    p.add_argument("--base-url", help="override the OpenAI-compatible base URL")
    p.add_argument("--no-usage", action="store_true", help="don't send stream_options.include_usage")
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--quiet", action="store_true", help="don't print the answer text")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("trail", help="read CloudTrail and count where Bedrock requests actually ran")
    aws(p)
    p.add_argument("--file", nargs="+", help="CloudTrail JSON/JSONL/.json.gz files or folders instead of LookupEvents")
    p.add_argument("--minutes", type=int, default=60, help="look back this many minutes (default 60)")
    p.add_argument("--start", help="ISO time, e.g. 2026-12-02T05:00:00Z")
    p.add_argument("--end", help="ISO time")
    p.add_argument("--model", help="only rows whose model or profile contains this text, e.g. ergo")
    p.add_argument("--fail-outside-india", action="store_true", help="exit 1 if any request ran outside India")
    p.add_argument("--quiet", action="store_true", help="summary only")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_trail)

    p = sub.add_parser("fit", help="memory needed to self-host Ergo: weights + KV cache")
    p.add_argument("--config", help="config.json to read (default: fetch Amazon-FMR/Ergo's from Hugging Face)")
    p.add_argument("--repo", help="Hugging Face repo to measure weights from, e.g. Amazon-FMR/Ergo-mxfp8")
    p.add_argument("--variant", choices=sorted(fit.MEASURED), default="mxfp4",
                   help="use the weight size measured on 2 Dec 2026 (default mxfp4)")
    p.add_argument("--weights-gb", type=float, help="weight size in GB (10^9 bytes), overrides --variant/--repo")
    p.add_argument("--context", type=int, default=131072, help="tokens of context per sequence (default 131072)")
    p.add_argument("--sequences", type=int, default=1, help="sequences served at once (default 1)")
    p.add_argument("--kv-dtype", choices=sorted(fit.KV_BYTES), default="fp8")
    p.add_argument("--gpu-mem", type=float, help="memory per GPU in GB as the vendor states it")
    p.add_argument("--gpus", type=int, help="GPUs you have")
    p.add_argument("--reserve", type=float, default=0.10, help="share of each GPU kept free (default 0.10)")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_fit)

    p = sub.add_parser("cost", help="price a request from its token counts")
    p.add_argument("--input", type=int, default=0)
    p.add_argument("--output", type=int, default=0, help="output tokens, reasoning included")
    p.add_argument("--cache-read", type=int, default=0)
    p.add_argument("--cache-write", type=int, default=0)
    p.add_argument("--model", default=ERGO_GLOBAL, help="profile ID; global. or us. decides the price")
    p.add_argument("--profile", choices=sorted(cost.PRICES))
    p.add_argument("--inr", type=float, help="rupees per US dollar to convert at (your own rate)")
    p.add_argument("--gst", type=float, help="GST percent to add on top of the rupee figure")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_cost)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.func(args)
