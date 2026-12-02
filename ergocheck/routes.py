"""Which Amazon Bedrock models can keep a request inside India, read from AWS's own documentation.

AWS publishes a "Regional availability by models" page as Markdown. For every model it has a table with one row per
Region and one column per inference option: In-Region (per endpoint), Geo cross-Region and Global cross-Region.

A tick in the Geo column is not enough to say "stays in India": from Mumbai, some Geo profiles route only between
Mumbai and Hyderabad (the `in.` profiles), while older ones route across Asia Pacific (the `apac.` profiles). So for
every model with a Geo tick in the chosen Region, this module also reads the model's card, finds the "Geo: <name>"
sections and their source -> destination Region tables, and decides from the destinations.
"""

import os
import re

from . import http
from .regions import INDIA, all_in_india, label, region_codes

DOCS = "https://docs.aws.amazon.com/bedrock/latest/userguide/"
COMPAT_PAGE = "models-region-compatibility.md"

_YES = ("icon-yes.png", "✓")  # the "supported" icon, or a check mark
_NO = ("icon-no.png",)


def _split_row(line):
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    return [c.strip() for c in s.split("|")]


def _clean(cell):
    return re.sub(r"\s+", " ", re.sub(r"[*`]", "", cell)).strip()


def _state(cell):
    if any(mark in cell for mark in _YES):
        return "yes"
    if any(mark in cell for mark in _NO) or _clean(cell) in ("", "-", "—", "N/A"):
        return "no"
    return "note"  # free text such as "Legacy (EOL: 2026-11-26)"


def _option(header):
    """'In-Region (bedrock-runtime)' -> ('in-region', 'bedrock-runtime'); 'Global' -> ('global', None)."""
    h = header.lower()
    kind = "in-region" if h.startswith("in-region") else "geo" if h.startswith("geo") else \
        "global" if h.startswith("global") else h
    m = re.search(r"\(([^)]+)\)", header)
    return kind, (m.group(1) if m else None)


def parse_compat(md):
    """Parse the Regional availability page into a list of models with their per-Region options.

    Returns [{"provider", "model", "card", "regions": {region: [{"option", "kind", "endpoint", "state", "note"}]}}].
    """
    models, provider, cur, header = [], None, None, None
    for line in md.splitlines():
        h = re.match(r"^## (.+?)\s*$", line)
        if h:
            provider, cur, header = h.group(1).strip(), None, None
            continue
        m = re.match(r"^\*\*\[(.+?)\]\(([^)\s]+)\)\*\*", line.strip())
        if m:
            cur = {"provider": provider, "model": m.group(1).strip(), "card": m.group(2), "regions": {}}
            models.append(cur)
            header = None
            continue
        if cur is None or not line.lstrip().startswith("|"):
            continue
        cells = _split_row(line)
        if _clean(cells[0]).lower() == "region":
            header = [_clean(c) for c in cells[1:]]
            continue
        if header is None or set(cells[0]) <= set("-: "):
            continue
        codes = region_codes(cells[0])
        if not codes:
            continue
        opts = []
        for name, cell in zip(header, cells[1:]):
            kind, endpoint = _option(name)
            st = _state(cell)
            opts.append({"option": name, "kind": kind, "endpoint": endpoint, "state": st,
                         "note": _clean(cell) if st == "note" else None})
        cur["regions"][codes[0]] = opts
    return models


def parse_card_geos(md):
    """Parse a model card's "Geo: <name>" sections.

    Returns [{"geo": "India", "profile": "in.vendor.model", "routes": {source: [destinations]}}].
    """
    geos, cur = [], None
    for line in md.splitlines():
        s = line.strip()
        g = re.match(r"^(?:#{2,4}\s*|\*\*)Geo:\s*(.+?)(?:\*\*)?\s*$", s)
        if g:
            cur = {"geo": g.group(1).strip(), "profile": None, "routes": {}}
            geos.append(cur)
            continue
        if cur is None:
            continue
        if re.match(r"^#{1,4} ", s) or s.startswith("***"):  # any other heading ends the Geo section
            cur = None
            continue
        p = re.match(r"^Geo inference ID:\s*`([^`]+)`", s, re.I)
        if p:
            cur["profile"] = p.group(1)
            continue
        if s.startswith("|"):
            cells = _split_row(s)
            if len(cells) >= 2:
                src, dst = region_codes(cells[0]), region_codes(cells[1])
                if src and dst:
                    cur["routes"][src[0]] = dst
    return geos


def assess(model, region, geos=None):
    """Decide what a model offers a caller in `region`.

    Returns {"provider", "model", "listed", "in_region": [endpoints], "geo": [{"profile", "geo", "destinations"}],
    "geo_unknown": bool, "global": bool, "india_only": [descriptions], "verdict": str}.
    """
    opts = model["regions"].get(region)
    out = {"provider": model["provider"], "model": model["model"], "listed": opts is not None, "in_region": [],
           "geo": [], "geo_unknown": False, "global": False, "india_only": [], "notes": []}
    for o in opts or []:
        if o["state"] == "note":
            out["notes"].append(f'{o["option"]}: {o["note"]}')
        if o["state"] != "yes":
            continue
        if o["kind"] == "in-region":
            out["in_region"].append(o["endpoint"] or "default endpoint")
        elif o["kind"] == "geo":
            routes = [(g, g["routes"][region]) for g in (geos or []) if region in g["routes"]]
            if not routes:
                out["geo_unknown"] = True
            for g, dst in routes:
                out["geo"].append({"profile": g["profile"], "geo": g["geo"], "destinations": dst})
        elif o["kind"] == "global":
            out["global"] = True
    if region in INDIA:
        out["india_only"] += [f"In-Region ({e})" for e in out["in_region"]]
    out["india_only"] += [f'{g["profile"]} -> {", ".join(g["destinations"])}' for g in out["geo"]
                          if all_in_india(g["destinations"])]
    if out["india_only"]:
        out["verdict"] = "STAYS IN INDIA" if region in INDIA else "STAYS IN REGION"
    elif out["geo_unknown"]:
        out["verdict"] = "CHECK GEO"
    elif out["geo"] or out["global"] or out["in_region"]:
        out["verdict"] = "LEAVES INDIA" if region in INDIA else "LEAVES REGION"
    else:
        out["verdict"] = "NOT OFFERED"
    return out


def describe(a, region):
    """One human line per assessed model."""
    if a["india_only"]:
        detail = "; ".join(a["india_only"])
        others = []
        if a["global"]:
            others.append("global.* also offered (any commercial Region)")
        others += [f'{g["profile"]} -> {", ".join(g["destinations"])}' for g in a["geo"]
                   if not all_in_india(g["destinations"])]
        if others:
            detail += "  [also: " + "; ".join(others) + "]"
        return detail
    if a["geo_unknown"]:
        return "Geo tick on the availability page, but the model card has no route table for " + label(region)
    parts = [f'{g["profile"]} -> {", ".join(g["destinations"])}' for g in a["geo"]]
    if a["in_region"]:
        parts.append("In-Region (" + ", ".join(a["in_region"]) + ")")
    if a["global"]:
        parts.append("global only" if not parts else "global (any commercial Region)")
    if not parts:
        return "no inference option in " + label(region) + (f' ({"; ".join(a["notes"])})' if a["notes"] else "")
    return "; ".join(parts)


class DocsSource:
    """Reads the availability page and model cards from AWS, or from a folder of saved copies."""

    def __init__(self, folder=None, base=DOCS, fetch=None):
        self.folder, self.base, self.fetch = folder, base, fetch or http.get_text

    def read(self, name):
        if self.folder:
            with open(os.path.join(self.folder, os.path.basename(name)), encoding="utf-8") as fh:
                return fh.read()
        return self.fetch(self.base + name)


def survey(region="ap-south-1", source=None, match=None):
    """Assess every model on the availability page for `region`. `match` filters model names (case-insensitive)."""
    source = source or DocsSource()
    models = parse_compat(source.read(COMPAT_PAGE))
    if match:
        models = [m for m in models if match.lower() in f'{m["provider"]} {m["model"]}'.lower()]
    results = []
    for m in models:
        geos = None
        opts = m["regions"].get(region) or []
        if any(o["kind"] == "geo" and o["state"] == "yes" for o in opts):
            card = m["card"].split("#")[0]
            if not card.endswith(".md"):
                card = re.sub(r"\.html?$", "", card) + ".md"
            try:
                geos = parse_card_geos(source.read(card))
            except OSError:
                geos = None
        results.append(assess(m, region, geos))
    return results


def display_name(r):
    """'Moonshot AI Kimi K3', but 'Amazon Ergo-1.0' rather than 'Amazon Amazon Ergo-1.0'."""
    provider, model = r.get("provider") or "", r["model"]
    if not provider or model.lower().startswith(provider.lower()):
        return model
    return f"{provider} {model}"


ORDER = {"STAYS IN INDIA": 0, "STAYS IN REGION": 0, "CHECK GEO": 1, "LEAVES INDIA": 2, "LEAVES REGION": 2,
         "NOT OFFERED": 3}


def render(results, region, show_all=False):
    lines = [f"Amazon Bedrock models seen from {label(region)}, per AWS's Regional availability page"]
    rows = [r for r in results if r["listed"] or show_all]
    rows.sort(key=lambda r: (ORDER[r["verdict"]], r["provider"] or "", r["model"]))
    width = max([len(display_name(r)) for r in rows] + [10])
    for r in rows:
        if r["verdict"] == "NOT OFFERED" and not show_all:
            continue
        name = display_name(r)
        lines.append(f'{r["verdict"]:<15} {name:<{width}}  {describe(r, region)}')
    counts = {}
    for r in rows:
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
    lines.append("")
    lines.append("Totals: " + ", ".join(f"{k.lower()} {v}" for k, v in sorted(counts.items(), key=lambda x: ORDER[x[0]])))
    return "\n".join(lines)
