"""Tiny HTTP helpers (standard library only)."""

import json
import urllib.request

USER_AGENT = "ergo-india-check/1.0 (python-urllib)"


def get(url, timeout=60, headers=None):
    """GET a URL and return (body bytes, response headers)."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read(), resp.headers


def get_text(url, timeout=60):
    body, _ = get(url, timeout)
    return body.decode("utf-8", "replace")


def get_json(url, timeout=60):
    body, headers = get(url, timeout)
    return json.loads(body), headers
