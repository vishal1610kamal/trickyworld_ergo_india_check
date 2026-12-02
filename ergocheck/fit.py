"""Can you run Ergo yourself? Memory arithmetic from the model's own config.json and file sizes.

Ergo mixes two kinds of attention layers. Most layers look back only `local_attention_window` tokens (512), so their
key/value cache stops growing after 512 tokens. Every `global_attention_every_n_layers`-th layer (every 4th) attends to
the whole context, and only those layers grow with context length. Per token, the growing part is:

    global layers x num_key_value_heads x head_dim x 2 (key and value) x bytes per element

This is a memory floor, not a serving recipe: it leaves out activations, CUDA graphs, the speculative draft model and
framework overhead, which is why the default keeps 10% of every GPU in reserve. Real deployments should start from the
vLLM recipe or the SGLang cookbook.
"""

import math
import re

from . import http

GIB = 2 ** 30
GB = 10 ** 9

# Total size of the weight files (.safetensors) in each official repository, summed from the Hugging Face file tree
# on 2 December 2026. Re-measure with --repo when it matters; repositories can change.
MEASURED = {
    "mxfp4": ("Amazon-FMR/Ergo", 626_100_593_969),
    "mxfp8": ("Amazon-FMR/Ergo-mxfp8", 1_167_266_185_192),
    "bf16": ("Amazon-FMR/Ergo-bf16", 2_215_775_065_924),
}

KV_BYTES = {"bf16": 2, "fp16": 2, "fp8": 1}


def layer_split(cfg):
    """(global layers, local layers) from the config; a config without the keys is treated as all-global."""
    n = int(cfg["num_hidden_layers"])
    every = cfg.get("global_attention_every_n_layers")
    window = cfg.get("local_attention_window") or cfg.get("sliding_window")
    if not every or not window:
        return n, 0
    glob = n // int(every)
    return glob, n - glob


def head_dim(cfg):
    return int(cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"])


def kv_per_token(cfg, kv_dtype="bf16"):
    """Bytes of key/value cache that each extra token of context adds (global layers only)."""
    glob, _ = layer_split(cfg)
    return glob * int(cfg["num_key_value_heads"]) * head_dim(cfg) * 2 * KV_BYTES[kv_dtype]


def kv_local_per_sequence(cfg, kv_dtype="bf16"):
    """Fixed key/value cache of the sliding-window layers for one sequence (reached once the context passes the window)."""
    _, local = layer_split(cfg)
    window = int(cfg.get("local_attention_window") or cfg.get("sliding_window") or 0)
    return local * window * int(cfg["num_key_value_heads"]) * head_dim(cfg) * 2 * KV_BYTES[kv_dtype]


def kv_for(cfg, context, sequences=1, kv_dtype="bf16"):
    window = int(cfg.get("local_attention_window") or 0)
    per_seq = context * kv_per_token(cfg, kv_dtype)
    if window:
        _, local = layer_split(cfg)
        per_seq += local * min(context, window) * int(cfg["num_key_value_heads"]) * head_dim(cfg) * 2 * KV_BYTES[kv_dtype]
    return per_seq * sequences


def plan(cfg, weights_bytes, context, sequences=1, kv_dtype="fp8", gpu_mem_gb=None, gpus=None, reserve=0.10):
    need = weights_bytes + kv_for(cfg, context, sequences, kv_dtype)
    out = {"weights_bytes": weights_bytes, "kv_bytes": need - weights_bytes, "total_bytes": need,
           "kv_per_token_bytes": kv_per_token(cfg, kv_dtype), "kv_local_bytes": kv_local_per_sequence(cfg, kv_dtype),
           "context": context, "sequences": sequences, "kv_dtype": kv_dtype}
    if gpu_mem_gb:
        usable = gpu_mem_gb * GB * (1 - reserve)
        out["min_gpus"] = math.ceil(need / usable)
        out["min_gpus_power_of_two"] = 1 << (out["min_gpus"] - 1).bit_length()
        if gpus:
            out["gpus"] = gpus
            out["usable_bytes"] = usable * gpus
            out["fits"] = need <= usable * gpus
            per_token = kv_per_token(cfg, kv_dtype)
            spare = usable * gpus - weights_bytes - kv_local_per_sequence(cfg, kv_dtype) * sequences
            out["max_kv_tokens"] = max(0, int(spare // per_token)) if per_token else None
    return out


def hf_weight_bytes(repo, revision="main", get_json=None):
    """Sum the sizes of a Hugging Face repo's .safetensors files, following the API's Link pagination."""
    get_json = get_json or http.get_json
    url = f"https://huggingface.co/api/models/{repo}/tree/{revision}?recursive=true"
    total = 0
    while url:
        items, headers = get_json(url)
        for item in items:
            if item.get("type") == "file" and item["path"].endswith(".safetensors"):
                total += (item.get("lfs") or {}).get("size") or item.get("size") or 0
        m = re.search(r'<([^>]+)>;\s*rel="next"', (headers or {}).get("Link", "") or "")
        url = m.group(1) if m else None
    return total


def hf_config(repo, revision="main", get_json=None):
    get_json = get_json or http.get_json
    cfg, _ = get_json(f"https://huggingface.co/{repo}/resolve/{revision}/config.json")
    return cfg


def human(n):
    if n >= GIB:
        return f"{n / GB:,.1f} GB ({n / GIB:,.1f} GiB)"
    if n >= 2 ** 20:
        return f"{n / 2 ** 20:,.1f} MiB"
    return f"{n / 1024:,.1f} KiB"


def render(p):
    lines = [f'Weights: {human(p["weights_bytes"])}',
             f'KV cache per token of context ({p["kv_dtype"]}): {human(p["kv_per_token_bytes"])}'
             f' + {human(p["kv_local_bytes"])} fixed per sequence for the sliding-window layers',
             f'KV cache for {p["sequences"]} x {p["context"]:,} tokens: {human(p["kv_bytes"])}',
             f'Total before activations and overhead: {human(p["total_bytes"])}']
    if "min_gpus" in p:
        lines.append(f'Fewest GPUs by memory alone: {p["min_gpus"]} (tensor parallel usually wants a power of two:'
                     f' {p["min_gpus_power_of_two"]})')
    if "fits" in p:
        lines.append(f'{p["gpus"]} GPUs: {"fits" if p["fits"] else "does NOT fit"}; room for about'
                     f' {p["max_kv_tokens"]:,} tokens of KV cache in total')
    return "\n".join(lines)
