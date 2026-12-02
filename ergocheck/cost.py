"""What an Ergo request costs on Amazon Bedrock.

Prices are US dollars per million tokens from the Amazon Bedrock model card for amazon.ergo-1.0 (Standard tier,
read 2 December 2026). Flex and Batch are listed at the same rate. Bedrock prices by the Region you call from, and
these are the prices the card lists; check the card or the Bedrock pricing page before you rely on them.

Ergo always reasons, and reasoning tokens are billed as output tokens, so the output count of a real request is the
number to use, not the length of the visible answer.
"""

PRICES_AS_OF = "2026-12-02"

PRICES = {
    "global": {"input": 1.00, "output": 3.00, "cache_read": 0.03, "cache_write": 1.25},
    "us": {"input": 1.10, "output": 3.30, "cache_read": 0.033, "cache_write": 1.375},
}


def profile_of(model_id):
    """'global' or 'us' from an inference profile ID such as global.amazon.ergo-1.0."""
    head = (model_id or "").split(".")[0]
    if head in PRICES:
        return head
    raise ValueError(f"no Ergo price for {model_id!r}: use the global. or us. inference profile")


def cost(input_tokens=0, output_tokens=0, cache_read=0, cache_write=0, profile="global"):
    p = PRICES[profile]
    parts = {"input": input_tokens * p["input"] / 1e6, "output": output_tokens * p["output"] / 1e6,
             "cache_read": cache_read * p["cache_read"] / 1e6, "cache_write": cache_write * p["cache_write"] / 1e6}
    parts["total"] = sum(parts.values())
    return parts


def render(parts, profile, inr=None, gst=None):
    lines = [f"Prices: {profile} profile, per the Bedrock model card as of {PRICES_AS_OF}"]
    for key in ("input", "output", "cache_read", "cache_write"):
        if parts[key]:
            lines.append(f"  {key.replace('_', ' '):<12} ${parts[key]:.6f}")
    lines.append(f"  total        ${parts['total']:.6f}")
    if inr:
        rupees = parts["total"] * inr
        lines.append(f"  at Rs {inr} per US$: Rs {rupees:.4f}")
        if gst:
            lines.append(f"  with {gst}% GST: Rs {rupees * (1 + gst / 100):.4f}")
    return "\n".join(lines)
