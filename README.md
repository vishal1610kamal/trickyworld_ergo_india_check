# ergo-india-check: where do your Amazon Ergo requests from India actually run?

Amazon released Ergo, an open-weights model for coding and agent work, on 1 December 2026. You can call it on Amazon Bedrock from both
Indian AWS Regions, Mumbai (`ap-south-1`) and Hyderabad (`ap-south-2`). But the Bedrock model card puts a tick in only
one column for them: **Global**. There is no In-Region option and no India geography for Ergo. The US geography profile
is only for callers in US Regions.

A Global cross-Region request can be processed "in any supported commercial Region", and AWS's own guidance is that
"Organizations with data residency or compliance requirements should assess whether Global cross-Region inference fits
their compliance framework". So for a team in India, "can I use Ergo?" turns into three questions this tool answers
with data:

1. **Which Bedrock models have an option that keeps a request in India?** (`routes`, `profiles`)
2. **Where did my requests actually run?** (`trail` reads CloudTrail's `inferenceRegion`; `ask` sends a test prompt)
3. **What would it cost, and could I run the weights myself instead?** (`cost`, `fit`)

This is the companion code to the TrickyWorld article "Amazon Ergo in India: How to Use It Today".

## Install

Python 3.10 or newer. The `routes`, `fit` and `cost` commands use only the standard library. The commands that call
AWS (`profiles`, `ask`, `trail`) also need boto3:

```bash
git clone https://github.com/vishal1610kamal/trickyworld_ergo_india_check.git
cd trickyworld_ergo_india_check
pip install boto3          # only for profiles, ask and trail
python3 -m ergocheck --help
```

## Which models can keep a request in India? (`routes`)

`routes` reads AWS's "Regional availability by models" page (Markdown, straight from docs.aws.amazon.com). A tick in
the Geo column is not enough on its own: from Mumbai, some geographic profiles route only between Mumbai and Hyderabad
(the `in.` profiles), while older ones route across Asia Pacific (the `apac.` profiles). So for each model with a Geo tick, the
tool also reads the model card's "Geo" route tables and decides from the actual destination Regions.

```text
$ python3 -m ergocheck routes --model ergo
Amazon Bedrock models seen from ap-south-1 (Mumbai), per AWS's Regional availability page
LEAVES INDIA    Amazon Ergo-1.0  global only
```

The full survey for Mumbai on 2 December 2026 (`python3 -m ergocheck routes`):

| Verdict | Models | What it means |
| --- | --- | --- |
| STAYS IN INDIA | 48 | 41 run In-Region in Mumbai; 7 have an `in.` profile that routes only between Mumbai and Hyderabad (2 of those 7 can also run In-Region on the `bedrock-mantle` endpoint) |
| LEAVES INDIA | 30 | 28 are Global only (Ergo among them; 2 of the 28, Claude Opus 4.5 and Claude Sonnet 4.5, are legacy models with an end date); 2 use `apac.` profiles that reach Tokyo, Seoul, Osaka, Singapore and Sydney |
| CHECK GEO | 1 | The availability page shows a Geo tick for Mumbai, but the model card has no route table for it |
| ENDED | 6 | Every option in Mumbai has passed its end-of-life date |
| **Total** | **85** | Models that have a Mumbai row. The other models on the page are not offered there |

The CHECK GEO row is Amazon Nova Micro: AWS's two pages disagree, so the tool says so instead of guessing. For
anything you depend on, ask your own account with `profiles`.

Some cells hold a date instead of a tick, such as "EOL: 2027-04-08" (EOL means end of life). AWS's
[model lifecycle page](https://docs.aws.amazon.com/bedrock/latest/userguide/model-lifecycle.html) explains it: the model
keeps working for customers who already use it until that date, and new customers can't start. So a date still to come
counts as offered and is shown as legacy, and a date that has passed counts as ended. If a cell or table can't be read
with confidence, the verdict is CHECK NOTE, never a guess.

Options: `--region ap-south-2` (Hyderabad), `--model <text>` to filter, `--all` to list every model on the page,
`--as-of 2026-12-02` to judge end dates as of another day, `--json`, and `--docs-dir <folder>` to read saved copies of
the pages instead of fetching them.

## Ask Bedrock itself (`profiles`)

`GetInferenceProfile` and `ListInferenceProfiles` are free and read-only. They answer for your account and Region.

```bash
python3 -m ergocheck profiles --aws-profile <name>                 # where global.amazon.ergo-1.0 may run
python3 -m ergocheck profiles --aws-profile <name> --list in. --describe   # every India-only profile you can use
```

A global profile lists a Region-agnostic model ARN (`arn:aws:bedrock:::foundation-model/...`), which the tool reports
as "can run in any supported commercial Region".

## Where did my requests run? (`trail`)

Bedrock records cross-Region calls in the Region you called, with the Region that did the work in
`additionalEventData.inferenceRegion`. Streaming calls (`ConverseStream`, `InvokeModelWithResponseStream`) also get a
second, stream-completion event (`eventType` `AwsServiceEvent`) carrying the Region and token counts under
`serviceEventDetails.AdditionalEventData.additionalEntries`. That event is not an API call, so `trail` joins it back to
its call through `parentRequestId` instead of counting it twice.

```bash
# Event history in Mumbai for the last 60 minutes (CloudTrail keeps 90 days of management events)
python3 -m ergocheck trail --aws-profile <name> --model ergo

# Trail log files from S3 (gzipped or not), or saved `aws cloudtrail lookup-events` output
python3 -m ergocheck trail --file ./AWSLogs/ --model ergo

# In CI: exit 1 if any request ran outside India
python3 -m ergocheck trail --aws-profile <name> --minutes 1440 --fail-outside-india --quiet
```

The output has the time, API name, model, source Region, inference Region and token counts. It never prints who made
a call: no user, role, access key, IP address or request ID.

## Send a test prompt (`ask`)

```bash
# Converse API, signed with your AWS credentials (profile, SSO or role)
python3 -m ergocheck ask --aws-profile <name> --prompt "Write a Python function that reverses a string."

# The OpenAI-compatible endpoint with a Bedrock API key, as OpenCode, Codex and LiteLLM use it
AWS_BEARER_TOKEN_BEDROCK=... python3 -m ergocheck ask --bearer --effort low --prompt "..."
```

It reports the time to the first token, the time to the first answer token (Ergo always reasons first), the total
time, tokens in and out, and the cost at list price. The default output limit is 8,192 tokens, the floor AWS
recommends because reasoning uses part of it. A run that hits the limit before any answer text is flagged. Each
run costs money (a short prompt costs a fraction of a cent at $1/$3 per million tokens).

## What would it cost? (`cost`)

```text
$ python3 -m ergocheck cost --input 2000 --output 6000
Prices: global profile, per the Bedrock model card as of 2026-12-02
  input        $0.002000
  output       $0.018000
  total        $0.020000
```

Prices per million tokens on the model card: Global $1.00 in, $3.00 out, $0.03 cache read, $1.25 cache write (30
minutes); US $1.10, $3.30, $0.033, $1.375. Reasoning tokens bill as output. `--inr <rate>` converts at a rate you
give, and `--gst 18` adds GST on top. The tool never fetches an exchange rate.

## Could I run it myself? (`fit`)

Ergo has 64 layers. Three of every four look back only 512 tokens, so their key/value cache stops growing. Only the 16
global layers grow with context. `fit` reads the model's `config.json` from Hugging Face and does the arithmetic:

```text
$ python3 -m ergocheck fit --gpu-mem 141 --gpus 8
Weights: 626.1 GB (583.1 GiB)
KV cache per token of context (fp8): 32.0 KiB + 48.0 MiB fixed per sequence for the sliding-window layers
KV cache for 1 x 131,072 tokens: 4.3 GB (4.0 GiB)
Total before activations and overhead: 630.4 GB (587.1 GiB)
Fewest GPUs by memory alone: 5 (tensor parallel usually wants a power of two: 8)
8 GPUs: fits; room for about 11,872,835 tokens of KV cache in total
```

The weight sizes are summed from the Hugging Face file trees (2 December 2026): MXFP4 `Amazon-FMR/Ergo` 626.1 GB, MXFP8
1,167.3 GB, BF16 2,215.8 GB. Re-measure with `--repo`. In BF16, a full 1,048,576-token context needs 64 GiB of KV cache
for one sequence. This is a memory floor, not a deployment plan: start from the vLLM recipe or the SGLang cookbook.

## Permissions

| Command | IAM actions |
| --- | --- |
| `profiles` | `bedrock:GetInferenceProfile`, `bedrock:ListInferenceProfiles` |
| `ask` (Converse) | `bedrock:InvokeModelWithResponseStream` on the profile and on the foundation model, including the Region-agnostic `arn:aws:bedrock:::foundation-model/amazon.ergo-1.0` that Global routing needs |
| `trail` | `cloudtrail:LookupEvents` |

## Tests

```bash
python3 -m unittest discover -s tests -t .                       # 84 offline tests, no network
ERGOCHECK_LIVE=1 python3 -m unittest tests.test_live -v           # + AWS docs and Hugging Face (free)
ERGOCHECK_LIVE=1 ERGOCHECK_AWS_PROFILE=<name> python3 -m unittest tests.test_live -v   # + read-only AWS calls
ERGOCHECK_PAID=1 ERGOCHECK_AWS_PROFILE=<name> python3 -m unittest tests.test_live -v   # + one short paid request
```

The offline tests use synthetic pages in AWS's layout (`tests/fixtures/`), stand-in AWS clients, and CloudTrail events
built on the placeholder values from AWS's documentation. They pass on Python 3.10, 3.11, 3.12 and 3.13. The live
tests pin the facts the article states as of 2 December 2026, so a failure can mean AWS changed something.

## Sources

- Amazon Bedrock model card: [Amazon Ergo-1.0](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-ergo-1-0.html)
  and [Use Amazon Ergo-1.0 with coding tools](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-ergo-1-0-coding-tools.html)
- [Regional availability by models](https://docs.aws.amazon.com/bedrock/latest/userguide/models-region-compatibility.html)
- [Global cross-Region inference](https://docs.aws.amazon.com/bedrock/latest/userguide/global-cross-region-inference.html)
- [Monitor Amazon Bedrock API calls using CloudTrail](https://docs.aws.amazon.com/bedrock/latest/userguide/logging-using-cloudtrail.html)
- [Amazon-FMR/Ergo on Hugging Face](https://huggingface.co/Amazon-FMR/Ergo)

Not affiliated with Amazon or AWS. Prices and Region lists change; the tool reads them live where it can.

## License

MIT
