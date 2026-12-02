"""Ask Bedrock itself where an inference profile may send requests (GetInferenceProfile, ListInferenceProfiles).

These calls are free and read-only. They answer for the account and Region you call from, which can differ from the
documentation. For a geographic profile, the model ARNs list the destination Regions. For a global profile, the list
includes a Region-agnostic ARN (arn:aws:bedrock:::foundation-model/...), which means any supported commercial Region.
"""

from .regions import all_in_india, label


def arn_region(arn):
    parts = (arn or "").split(":")
    return parts[3] if len(parts) > 3 else None


def describe(client, ident):
    p = client.get_inference_profile(inferenceProfileIdentifier=ident)
    regions = []
    for m in p.get("models") or []:
        reg = arn_region(m.get("modelArn"))
        if reg not in regions:
            regions.append(reg)
    named = [r for r in regions if r]
    return {"id": p.get("inferenceProfileId", ident), "name": p.get("inferenceProfileName"), "type": p.get("type"),
            "status": p.get("status"), "regions": regions,
            "any_region": "" in regions, "india_only": "" not in regions and all_in_india(named)}


def list_ids(client, prefix=None, type_equals="SYSTEM_DEFINED"):
    ids, token = [], None
    while True:
        kwargs = {"maxResults": 1000, "typeEquals": type_equals}
        if token:
            kwargs["nextToken"] = token
        resp = client.list_inference_profiles(**kwargs)
        for s in resp.get("inferenceProfileSummaries") or []:
            pid = s.get("inferenceProfileId", "")
            if not prefix or pid.startswith(prefix):
                ids.append(pid)
        token = resp.get("nextToken")
        if not token:
            return sorted(ids)


def render(d):
    where = ", ".join(label(r) for r in d["regions"]) or "no Regions listed"
    verdict = "stays in India" if d["india_only"] else ("can run in any supported commercial Region"
                                                       if d["any_region"] else "can leave India")
    return f'{d["id"]} ({d["type"]}, {d["status"]}): {where} -> {verdict}'
