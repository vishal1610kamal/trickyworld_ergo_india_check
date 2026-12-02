"""Which Amazon Bedrock models can keep a request inside India, read from AWS's own documentation.

AWS publishes a "Regional availability by models" page as Markdown. For every model it has a table with one row per
Region and one column per inference option: In-Region (per endpoint), Geo cross-Region and Global cross-Region.

A tick in the Geo column is not enough to say "stays in India": from Mumbai, some Geo profiles route only between
Mumbai and Hyderabad (the `in.` profiles), while older ones route across Asia Pacific (the `apac.` profiles). So for
every model with a Geo tick in the chosen Region, this module also reads the model's card, finds the "Geo: <name>"
sections and their source -> destination Region tables, and decides from the destinations.

Some cells hold a date instead of a tick, such as "EOL: 2027-04-08". AWS's model lifecycle page says what that means: a
model in its Legacy period keeps working for customers who already use it until its end-of-life (EOL) date, new customers
can't start using it, and after the date requests fail. So a date still to come counts as offered (and is shown as
legacy), and a date that has passed counts as ended.
"""

import os
import re
from datetime import date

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
    return "note"  # text such as "Legacy (EOL: 2026-11-26)" or "EOL: 2027-04-08"


def _eol(cell):
    """The end-of-life date in a cell such as "Legacy (EOL: 2026-11-26)", or None."""
    m = re.search(r"EOL:\s*(\d{4}-\d{2}-\d{2})", cell)
    return m.group(1) if m else None


def _merge(old, new):
    """Join two rows for the same model and Region (AWS lists some models twice): per option, yes beats text beats no."""
    rank = {"yes": 2, "note": 1, "no": 0}
    best = {o["option"]: o for o in old}
    for o in new:
        if o["option"] not in best or rank[o["state"]] > rank[best[o["option"]]["state"]]:
            best[o["option"]] = o
    return list(best.values())


def _offered(option, today):
    """True if an option can be used on `today` (ISO date): a tick, or text with an EOL date that has not passed."""
    return option["state"] == "yes" or (option["state"] == "note" and bool(option["eol"]) and option["eol"] >= today)


def _option(header):
    """'In-Region (bedrock-runtime)' -> ('in-region', 'bedrock-runtime'); 'Global' -> ('global', None)."""
    h = header.lower()
    kind = "in-region" if h.startswith("in-region") else "geo" if h.startswith("geo") else \
        "global" if h.startswith("global") else h
    m = re.search(r"\(([^)]+)\)", header)
    return kind, (m.group(1) if m else None)


# A model heading is a line that is all bold: a link to the model card, a link followed by a model ID, or (for retired
# models) just the name.
_HEADING = re.compile(r"^\*\*(?:\[(?P<linked>[^\]]+)\]\((?P<card>[^)\s]+)\)|(?P<plain>[^*\[\]]+?))"
                      r"(?:\s+—\s+`(?P<id>[^`]+)`)?\*\*$")


def parse_compat(md):
    """Parse the Regional availability page into a list of models with their per-Region options.

    Returns [{"provider", "model", "card", "stray", "regions": {region: [{"option", "kind", "endpoint", "state", "note",
    "eol"}]}}]. "stray" marks a model whose heading is followed by two tables, which this parser refuses to guess about.
    """
    models, seen, provider, cur, header = [], {}, None, None, None
    own_table = False  # True once the current heading has had its table
    for line in md.splitlines():
        h = re.match(r"^## (.+?)\s*$", line)
        if h:
            provider, cur, header = h.group(1).strip(), None, None
            continue
        m = _HEADING.match(line.strip())
        if m and provider:
            name = (m["linked"] or m["plain"]).strip() + (f' ({m["id"]})' if m["id"] else "")
            key = (provider, name, m["card"])
            cur = seen.get(key)
            if cur is None:
                cur = seen[key] = {"provider": provider, "model": name, "card": m["card"], "regions": {}, "stray": False}
            header, own_table = None, False
            continue
        if cur is None or not line.lstrip().startswith("|"):
            continue
        cells = _split_row(line)
        if _clean(cells[0]).lower() == "region":
            if cur not in models:
                models.append(cur)
            if own_table:
                cur["stray"] = True  # a second table under one heading: its rows may belong to another model
            header, own_table = [_clean(c) for c in cells[1:]], True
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
                         "note": _clean(cell) if st == "note" else None, "eol": _eol(cell) if st == "note" else None})
        cur["regions"][codes[0]] = _merge(cur["regions"].get(codes[0], []), opts)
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


def assess(model, region, geos=None, today=None):
    """Decide what a model offers a caller in `region` on `today` (an ISO date; default: the current date).

    Returns {"provider", "model", "listed", "in_region": [endpoints], "geo": [{"profile", "geo", "destinations"}],
    "geo_unknown": bool, "global": bool, "india_only": [descriptions], "legacy_until": date or None, "ended": [notes],
    "unclear": [notes], "verdict": str}.
    """
    today = today or date.today().isoformat()
    opts = model["regions"].get(region)
    out = {"provider": model["provider"], "model": model["model"], "listed": opts is not None, "in_region": [],
           "geo": [], "geo_unknown": False, "global": False, "india_only": [], "legacy_until": None, "ended": [],
           "unclear": ["two tables under one heading"] if model.get("stray") else []}
    for o in opts or []:
        if o["state"] == "note":
            text = f'{o["option"]}: {o["note"]}'
            if not o["eol"]:
                out["unclear"].append(text)  # text we can't read: never guess
            elif not _offered(o, today):
                out["ended"].append(text)
            else:
                out["legacy_until"] = min(filter(None, [out["legacy_until"], o["eol"]]))
        if not _offered(o, today):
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
    if model.get("stray"):
        out["verdict"] = "CHECK NOTE"
    elif out["india_only"]:
        out["verdict"] = "STAYS IN INDIA" if region in INDIA else "STAYS IN REGION"
    elif out["geo_unknown"]:
        out["verdict"] = "CHECK GEO"
    elif out["unclear"]:
        out["verdict"] = "CHECK NOTE"
    elif out["geo"] or out["global"] or out["in_region"]:
        out["verdict"] = "LEAVES INDIA" if region in INDIA else "LEAVES REGION"
    elif out["ended"]:
        out["verdict"] = "ENDED"
    else:
        out["verdict"] = "NOT OFFERED"
    return out


def describe(a, region):
    """One human line per assessed model."""
    line = _describe(a, region)
    return line + f'  (legacy: ends {a["legacy_until"]})' if a["legacy_until"] else line


def _describe(a, region):
    if a["verdict"] == "CHECK NOTE":
        return "read the page yourself: " + "; ".join(a["unclear"])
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
    if not parts and a["ended"]:
        return "past its end-of-life date: " + "; ".join(a["ended"])
    if not parts:
        return "no inference option in " + label(region)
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


def survey(region="ap-south-1", source=None, match=None, today=None):
    """Assess every model on the availability page for `region`. `match` filters model names (case-insensitive)."""
    source, today = source or DocsSource(), today or date.today().isoformat()
    models = parse_compat(source.read(COMPAT_PAGE))
    if match:
        models = [m for m in models if match.lower() in f'{m["provider"]} {m["model"]}'.lower()]
    results = []
    for m in models:
        geos = None
        opts = m["regions"].get(region) or []
        if any(o["kind"] == "geo" and _offered(o, today) for o in opts):
            card = (m["card"] or "").split("#")[0]
            if card and not card.endswith(".md"):
                card = re.sub(r"\.html?$", "", card) + ".md"
            try:
                geos = parse_card_geos(source.read(card)) if card else None
            except OSError:
                geos = None
        results.append(assess(m, region, geos, today))
    return results


def display_name(r):
    """'Moonshot AI Kimi K3', but 'Amazon Ergo-1.0' rather than 'Amazon Amazon Ergo-1.0'."""
    provider, model = r.get("provider") or "", r["model"]
    if not provider or model.lower().startswith(provider.lower()):
        return model
    return f"{provider} {model}"


ORDER = {"STAYS IN INDIA": 0, "STAYS IN REGION": 0, "CHECK GEO": 1, "CHECK NOTE": 2, "LEAVES INDIA": 3,
         "LEAVES REGION": 3, "ENDED": 4, "NOT OFFERED": 5}
HIDDEN = ("ENDED", "NOT OFFERED")  # counted in the totals, listed only with --all


def render(results, region, show_all=False):
    lines = [f"Amazon Bedrock models seen from {label(region)}, per AWS's Regional availability page"]
    rows = [r for r in results if r["listed"] or show_all]
    rows.sort(key=lambda r: (ORDER[r["verdict"]], r["provider"] or "", r["model"]))
    width = max([len(display_name(r)) for r in rows] + [10])
    for r in rows:
        if r["verdict"] in HIDDEN and not show_all:
            continue
        name = display_name(r)
        lines.append(f'{r["verdict"]:<15} {name:<{width}}  {describe(r, region)}')
    counts = {}
    for r in rows:
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
    if len(rows) < 2:  # one model needs no totals
        return "\n".join(lines)
    lines.append("")
    scope = f"{len(rows)} models" + ("" if show_all else f" with a row for {label(region)}")
    lines.append(f"Totals for {scope}: " + ", ".join(f"{k.lower()} {v}" for k, v in
                                                     sorted(counts.items(), key=lambda x: ORDER[x[0]])))
    return "\n".join(lines)
