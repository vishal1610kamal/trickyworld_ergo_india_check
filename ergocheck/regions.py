"""AWS Region helpers shared by the commands."""

import re

# The two AWS Regions in India.
INDIA = frozenset({"ap-south-1", "ap-south-2"})
INDIA_NAMES = {"ap-south-1": "Mumbai", "ap-south-2": "Hyderabad"}

# Matches commercial and GovCloud Region codes such as ap-south-1, us-gov-west-1, eu-central-2.
REGION_RE = re.compile(r"\b([a-z]{2}(?:-gov)?-[a-z]+-\d{1,2})\b")


def region_codes(text):
    """Every Region code that appears in `text`, in order."""
    return REGION_RE.findall(text or "")


def label(region):
    """'ap-south-1 (Mumbai)' for the Indian Regions, the bare code for the rest; '' means a Region-agnostic ARN."""
    if not region:
        return "any commercial Region"
    name = INDIA_NAMES.get(region)
    return f"{region} ({name})" if name else region


def all_in_india(regions):
    """True when there is at least one Region and every one of them is in India."""
    regions = [r for r in regions if r is not None]
    return bool(regions) and all(r in INDIA for r in regions)
