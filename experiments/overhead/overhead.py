"""Speed cost of each handoff step, compared with the prefill that produced the KV data.

Each step handles all layers in one call per tensor kind, as a server with pooled KV memory could; --layerwise
runs one call per layer instead. Stacking the layers is not timed. Prefill uses Hugging Face Transformers, which is slower
than a tuned server such as vLLM, so percentages of prefill are optimistic. Absolute times and GB/s are
reported for that reason. Random token ids are used because timing does not depend on the text.

Usage: python overhead.py [--model M] [--tokens 512 2048 8192] [--batch 1] [--reps 10] [--compile] [--layerwise]
"""
import argparse, json, platform, statistics, sys, time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from kvwitness import FORMATS, TagMaker, conversion_ok, mx_decode, mx_encode, rope_check_vectors, score, tag_vectors  # noqa: E402
from kvwitness.handoff import digest_tensor  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-7B")
ap.add_argument("--tokens", type=int, nargs="+", default=[512, 2048, 8192])
ap.add_argument("--batch", type=int, default=1)
ap.add_argument("--reps", type=int, default=10)
ap.add_argument("--compile", action="store_true")
ap.add_argument("--layerwise", action="store_true")
a = ap.parse_args()

gpu = torch.cuda.is_available()
dev = "cuda" if gpu else "cpu"
hw = torch.cuda.get_device_name(0) if gpu else platform.processor()
tag_name = "cpu" if not gpu else "mi300x" if "MI300X" in hw else "cuda"
fmt = FORMATS["MXFP8"]
wrap = torch.compile if a.compile else (lambda f: f)
f_enc, f_dec, f_dig = wrap(lambda x: mx_encode(x, fmt)), wrap(lambda c, s: mx_decode(c, s, fmt)[0].to(torch.bfloat16)), digest_tensor
f_check = wrap(lambda x, t, w: score(x, t, w).amax())
f_conv = wrap(lambda x, c, s: conversion_ok(x, c, s, fmt).all())


@wrap
def f_receive(c, s, t, w):
    """Convert for local use and check the result against the tag, in one pass."""
    v, step = mx_decode(c, s, fmt)
    return v.to(torch.bfloat16), score(v, t, w, step).amax()


def timed(fn):
    if gpu: torch.cuda.synchronize()
    t = time.perf_counter(); r = fn()
    if gpu: torch.cuda.synchronize()
    return (time.perf_counter() - t) * 1e3, r


@torch.no_grad()
def main():
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to(dev).eval()
    c = model.config; H, dim = c.num_key_value_heads, c.hidden_size // c.num_attention_heads
    layers = model.model.layers; tags, on = {}, [False]
    for l, layer in enumerate(layers):                                      # K and V share their input, so tag both at once
        k, v = layer.self_attn.k_proj, layer.self_attn.v_proj
        both = TagMaker(torch.cat((k.weight, v.weight)), None if k.bias is None else torch.cat((k.bias, v.bias)), 2 * H)
        def hook(_m, inp, _out, l=l, make=both):
            if on[0]: tags[l] = make(inp[0])
        k.register_forward_hook(hook)
    u = tag_vectors(dim, dev)
    commit = ROOT / "COMMIT"
    out = dict(commit=commit.read_text().strip() if commit.exists() else None, model=a.model, hardware=hw, torch=torch.__version__, compiled=a.compile, layerwise=a.layerwise, batch=a.batch, reps=a.reps,
               attention=c._attn_implementation, runs=[])
    d = ROOT / "results" / "overhead"; d.mkdir(parents=True, exist_ok=True)
    name = f"{a.model.split('/')[-1]}_{tag_name}_b{a.batch}{'_compiled' if a.compile else ''}{'_layerwise' if a.layerwise else ''}.json"
    for T in a.tokens:
        ids = torch.randint(1000, c.vocab_size, (a.batch, T), device=dev)
        cos, sin = model.model.rotary_emb(torch.zeros(1, 1, device=dev), torch.arange(T, device=dev)[None])
        w = {"K": rope_check_vectors(cos[0], sin[0]), "V": u}
        def prefill(tagged):
            on[0] = tagged
            return model(ids, use_cache=True, logits_to_keep=1).past_key_values
        cache = prefill(True)
        kv, tg = {}, {}
        for n, (k, field) in enumerate((("K", "keys"), ("V", "values"))):
            e = [getattr(cache.layers[l], field) for l in range(len(layers))]; g = [tags[l][:, n * H:(n + 1) * H] for l in range(len(layers))]
            for i in (range(len(layers)) if a.layerwise else [slice(None)]):
                x, y = e[i], g[i]
                kv[k, str(i)] = x.contiguous() if a.layerwise else torch.stack(x)
                tg[k, str(i)] = y.contiguous() if a.layerwise else torch.stack(y)
        enc = {i: f_enc(x) for i, x in kv.items()}
        base = max(f_check(x, tg[i], w[i[0]]).item() for i, x in kv.items())
        mx = max(f_receive(*enc[i], tg[i], w[i[0]])[1].item() for i in kv)
        assert all(f_conv(x, *enc[i]).item() for i, x in kv.items())
        steps = {
            "prefill": lambda: prefill(False),
            "prefill_with_tags": lambda: prefill(True),
            "check_bf16": lambda: [f_check(x, tg[i], w[i[0]]) for i, x in kv.items()],
            "encode_mxfp8": lambda: [f_enc(x) for x in kv.values()],
            "check_conversion": lambda: [f_conv(x, *enc[i]) for i, x in kv.items()],
            "digest_mxfp8": lambda: [f_dig(*x) for x in enc.values()],
            "decode_mxfp8": lambda: [f_dec(*x) for x in enc.values()],
            "decode_and_check": lambda: [f_receive(*enc[i], tg[i], w[i[0]]) for i in kv],
        }
        for f in steps.values(): f(); f()                                   # warm up, including compilation
        ms = {k: [] for k in steps}
        for _ in range(a.reps):                                             # interleaved, so drift hits all steps
            for k, f in steps.items(): ms[k].append(timed(f)[0])
        med = {k: statistics.median(v) for k, v in ms.items()}; p = med["prefill"]
        paired = statistics.median(y - x for x, y in zip(ms["prefill"], ms["prefill_with_tags"]))
        size = sum(x.numel() * 2 for x in kv.values())
        sender = paired + med["check_bf16"] + med["check_conversion"]; recv = med["decode_and_check"] - med["decode_mxfp8"]
        r = dict(tokens=T, kv_bytes=size, median_ms={k: round(v, 3) for k, v in med.items()},
                 range_ms={k: [round(min(v), 3), round(max(v), 3)] for k, v in ms.items()},
                 tag_ms=round(paired, 3), check_bf16_gb_s=round(size / med["check_bf16"] / 1e6, 1),
                 sender_verification_ms=round(sender, 3), sender_verification_pct_of_prefill=round(100 * sender / p, 2),
                 receiver_verification_ms=round(recv, 3), receiver_verification_pct_of_prefill=round(100 * recv / p, 2),
                 bf16_check_only_pct_of_prefill=round(100 * (paired + med["check_bf16"]) / p, 2),
                 max_clean_score=dict(BF16=round(base, 2), MXFP8=round(mx, 2)))
        out["runs"].append(r); print(json.dumps(r), flush=True)
        (d / name).write_text(json.dumps(out, indent=1) + "\n", newline="\n")      # after every run, so a later failure loses nothing


main()
