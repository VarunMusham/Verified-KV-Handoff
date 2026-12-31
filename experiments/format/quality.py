"""What does converting the cache do to a model when nothing goes wrong? This decides the payload format, before any fault is injected.

The cache of the first tokens of each prompt is converted, as a handoff would do, and the next token's distribution is compared
with that of the unconverted cache.
Usage: python quality.py --model M [--prompts 120] [--batch 12]     Results: results/format
"""
import argparse, json, os, sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
from kvwitness import FORMATS, mx_decode, mx_encode  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--prompts", type=int, default=120); ap.add_argument("--batch", type=int, default=12); ap.add_argument("--tokens", type=int, default=1024); ap.add_argument("--keep", type=int, default=64)
a = ap.parse_args(); S = a.tokens - a.keep


def convert(x, name):
    f = FORMATS[name]; return mx_decode(*mx_encode(x.contiguous(), f), f)[0].to(x.dtype)


@torch.inference_mode()
def main():
    torch.cuda.set_per_process_memory_fraction(float(os.environ.get("GPU_SHARE", 1)))
    tok = AutoTokenizer.from_pretrained(a.model); sets = json.loads((ROOT / "data" / "prompts.json").read_text(encoding="utf-8")); out = {}; n = -(-a.prompts // len(sets))
    ids = torch.stack([tok("\n\n".join(texts), return_tensors="pt").input_ids[0][: n * a.tokens].view(n, -1) for texts in sets.values()]).transpose(0, 1).flatten(0, 1)[: a.prompts].cuda()
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).cuda().eval(); rows = {}
    for x in ids.split(a.batch):
        base = None
        for name in ("BF16", "MXINT8", "MXFP8", "MXFP6", "MXFP4"):
            c = model(x[:, :S], use_cache=True, logits_to_keep=1).past_key_values
            for l in c.layers if base is not None else ():
                l.keys, l.values = convert(l.keys, name), convert(l.values, name)
            p = model(x[:, S:], past_key_values=c, use_cache=True, logits_to_keep=1).logits[:, -1].float().log_softmax(-1); del c
            if base is None: base = p; continue
            r = rows.setdefault(name, dict(kl=[], same=[])); r["kl"] += (base.exp() * (base - p)).sum(-1).tolist(); r["same"] += (p.argmax(-1) == base.argmax(-1)).tolist()
    for k, r in rows.items():
        kl = sorted(r["kl"]); out[k] = dict(same_first_token=sum(r["same"]) / len(kl), kl_median=kl[len(kl) // 2], kl_p90=kl[int(0.9 * len(kl))], kl_max=kl[-1], above_001=sum(z > 0.01 for z in kl) / len(kl))
        print(f"{a.model.split('/')[-1]:16s} {k:7s}", {i: round(j, 4) for i, j in out[k].items()}, flush=True)
    commit = ROOT / "COMMIT"; d = ROOT / "results" / "format"; d.mkdir(parents=True, exist_ok=True)
    (d / f"{a.model.split('/')[-1]}_mi300x.json").write_text(json.dumps(dict(commit=commit.read_text().strip() if commit.exists() else None, model=a.model, prompts=len(ids), tokens=a.tokens, converted=S, formats=out)) + "\n")


main()
