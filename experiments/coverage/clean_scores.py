"""How high do fault-free entries score, on inputs unlike the ones used for calibration?

Runs clean prefills on four kinds of input and records the largest score, a histogram and the alarms at fixed limits.
"""
import argparse, json, os, sys, sysconfig, time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from kvwitness import FORMATS, TagMaker, conversion_ok, mx_decode, mx_encode, rope_check_vectors, score, tag_vectors  # noqa: E402
from kvwitness.tag import apply_rope  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-7B")
ap.add_argument("--prompt", type=int, default=1024)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--batches", type=int, default=25, help="per kind of input")
ap.add_argument("--formats", nargs="+", default=["MXFP8", "MXFP4"], choices=list(FORMATS))
ap.add_argument("--limits", type=float, nargs=2, default=[8.0, 12.0], metavar=("BF16", "MX"))
a = ap.parse_args()
DEV = "cuda" if torch.cuda.is_available() else "cpu"
P, B, BINS = a.prompt, a.batch, 80                                          # histogram bins of 0.25, up to 20


@torch.no_grad()
def main():
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to(DEV).eval(); c = model.config
    H = c.num_key_value_heads; D = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    cos, sin = model.model.rotary_emb(torch.zeros(1, 1, device=DEV), torch.arange(P, device=DEV)[None]); cos, sin = cos[0].float(), sin[0].float()
    check = (rope_check_vectors(cos, sin), tag_vectors(D, DEV)); names = ["BF16"] + a.formats
    stat = {}

    def record(name, z):
        m, h, n = stat[name]; z = z.flatten()
        m.copy_(torch.maximum(m, z.max())); n += z.numel(); h += torch.histc(z.clamp(max=19.99), BINS, 0, 20).long()
        stat[name] = [m, h, n]

    for layer in model.model.layers:
        for j, p in enumerate((layer.self_attn.k_proj, layer.self_attn.v_proj)):
            def hook(_m, inp, out, j=j, make=TagMaker(p.weight, p.bias, H)):
                e, t = out.view(B, P, H, D).transpose(1, 2), make(inp[0])
                if j == 0: e = apply_rope(e.float(), cos, sin).to(torch.bfloat16)
                record("BF16", score(e, t, check[j]))
                for f in a.formats:
                    cs = mx_encode(e, FORMATS[f]); v, st = mx_decode(*cs, FORMATS[f]); record(f, score(v, t, check[j], st))
                    stat["conversion"] += (~conversion_ok(e, *cs, FORMATS[f])).sum()
            p.register_forward_hook(hook)

    enc = lambda s: tok(s, return_tensors="pt").input_ids[0]
    text = enc((ROOT / "data" / "corpus.txt").read_text(encoding="utf-8", errors="ignore"))
    lib = sorted(Path(sysconfig.get_paths()["stdlib"]).glob("*.py"))
    code = enc("\n".join(f.read_text(encoding="utf-8", errors="ignore") for f in lib)[:4_000_000])
    slices = lambda ids, g: torch.stack([ids[i:i + P] for i in torch.randint(len(ids) - P, (B,), generator=g).tolist()])
    kinds = dict(text=lambda g: slices(text, g), code=lambda g: slices(code, g),
                 random=lambda g: torch.randint(c.vocab_size, (B, P), generator=g),
                 repeated=lambda g: torch.randint(c.vocab_size, (B, 1), generator=g).expand(B, P))
    commit = ROOT / "COMMIT"
    out = dict(commit=commit.read_text().strip() if commit.exists() else None, model=a.model, device=torch.cuda.get_device_name(0) if DEV == "cuda" else "cpu",
               prompt=P, batch=B, batches=a.batches, limits=dict(BF16=a.limits[0], MX=a.limits[1]), histogram_bin=0.25, inputs={})
    d = ROOT / "results" / "clean_scores"; d.mkdir(parents=True, exist_ok=True)
    for i, (kind, draw) in enumerate(kinds.items()):
        g = torch.Generator().manual_seed(i); t0 = time.time()
        stat.update({n: [torch.zeros((), device=DEV), torch.zeros(BINS, dtype=torch.long, device=DEV), 0] for n in names})
        stat["conversion"] = torch.zeros((), dtype=torch.long, device=DEV)
        for _ in range(a.batches): model.model(draw(g).to(DEV), use_cache=False)
        r = dict(checks=stat["BF16"][2], conversion_alarms=stat["conversion"].item())
        for n in names:
            m, h, _ = stat[n]; lim = a.limits[0] if n == "BF16" else a.limits[1]
            r[n] = dict(max=round(m.item(), 3), alarms=int(h[int(lim / 0.25):].sum()), histogram=h.tolist())
        out["inputs"][kind] = r
        print(kind, json.dumps({k: v if not isinstance(v, dict) else {x: v[x] for x in ("max", "alarms")} for k, v in r.items()}), f"{time.time() - t0:.0f}s", flush=True)
        (d / f"{a.model.split('/')[-1]}_{'mi300x' if 'MI300X' in out['device'] else DEV}_p{P}.json").write_text(json.dumps(out) + "\n", newline="\n")
    print("CLEAN_DONE")


main()
