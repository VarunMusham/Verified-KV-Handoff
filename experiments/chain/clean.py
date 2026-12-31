"""How high do scores get when nothing is wrong? Full distributions for every tag check, on five kinds of text.

Every head and token of the K and V cache is scored in BF16 and again after the MX round trip with the sealed noise byte, and every
512-column group of the other linear layers is scored in BF16. Scores are counted in bins of 0.1, so that the tail is visible and not only the highest value.

Usage: python clean.py --model M [--tokens 1024 4000 8000] [--fresh]     (--fresh takes text that the default runs do not touch)
"""
import argparse, json, os, sys, time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from kvwitness.tag import lasting  # noqa: E402
from kvwitness import FORMATS, TagMaker, mx_decode, mx_encode, noise_code, normalise, rope_check_vectors, score, tag_vectors  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-7B"); ap.add_argument("--tokens", type=int, nargs="+", default=[1024, 4000, 8000]); ap.add_argument("--formats", nargs="+", default=["MXINT8", "MXFP8", "MXFP6", "MXFP4"])
ap.add_argument("--fresh", action="store_true"); ap.add_argument("--all-tokens", action="store_true", help="also judge all tokens of a head together, and leave out the other linear layers"); a = ap.parse_args(); DEV, GROUP, BINS = "cuda" if torch.cuda.is_available() else "cpu", 512, 400


@torch.no_grad()
def main():
    if DEV == "cuda": torch.cuda.set_per_process_memory_fraction(float(os.environ.get("GPU_SHARE", 1)))
    tok = AutoTokenizer.from_pretrained(a.model); model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to(DEV).eval(); c = model.config
    L, H = c.num_hidden_layers, c.num_key_value_heads; D = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    normed = hasattr(model.model.layers[0].self_attn, "k_norm"); rounds = 4 if normed else 2, 2; tags, hist, top = {}, {}, {}
    def count(name, z, where):
        h = hist.setdefault(name, torch.zeros(BINS, dtype=torch.int64, device=DEV)); h += torch.bincount((z.flatten() * 10).long().clamp(0, BINS - 1), minlength=BINS)
        m = z.max().item()
        if m > top.get(name, [0])[0]: top[name] = [round(m, 3)] + where + [int(i) for i in torch.unravel_index(z.argmax(), z.shape)]
    now = dict(where=None)
    for l, layer in enumerate(model.model.layers):
        at = layer.self_attn
        for j, p in enumerate((at.k_proj, at.v_proj)):
            norm = at.k_norm if normed and j == 0 else None
            def hook(_m, inp, out, l=l, j=j, norm=norm, make=TagMaker(p.weight, p.bias, H, None if norm is None else norm.weight), plain=TagMaker(p.weight, p.bias, H) if norm is not None else None, u=tag_vectors(D, DEV)):
                t = make(inp[0])
                if norm is not None: raw = out.unflatten(-1, (H, D)).transpose(1, 2); count("BF16 K before norm", score(raw[0], plain(inp[0])[0], u), now["where"] + [l]); t = normalise(t, raw, norm.variance_epsilon)
                tags[l, j] = t[0]
            p.register_forward_hook(hook)
        for name, p in () if a.all_tokens else (("q", at.q_proj), ("o", at.o_proj), ("gate", layer.mlp.gate_proj), ("up", layer.mlp.up_proj), ("down", layer.mlp.down_proj)):
            def hook(_m, inp, out, l=l, name=name, make=TagMaker(p.weight, p.bias, p.out_features // GROUP), u=tag_vectors(GROUP, DEV)):
                count("layer " + name, score(out[0].unflatten(-1, (-1, GROUP)).transpose(0, 1), make(inp[0])[0], u), now["where"] + [l])
            p.register_forward_hook(hook)
    sets = json.loads((ROOT / "data" / "prompts.json").read_text(encoding="utf-8")); t0 = time.time(); used = {}
    for T in a.tokens:
        cos, sin = model.model.rotary_emb(torch.zeros(1, 1, device=DEV), torch.arange(T, device=DEV)[None]); check = rope_check_vectors(cos[0], sin[0]), tag_vectors(D, DEV)
        for domain, texts in sets.items():
            ids = tok("\n\n".join(texts), return_tensors="pt").input_ids[0]; ids = ids[60 * 1024:] if a.fresh else ids; n = min(len(ids) // T, 60 * 1024 // T); used[f"{domain} {T}"] = n
            for i in range(n):
                now["where"] = [domain, T, i]; kv = model(ids[i * T:(i + 1) * T][None].to(DEV), use_cache=True, logits_to_keep=1).past_key_values
                for l, y in enumerate(kv.layers):
                    for j, x in enumerate((y.keys[0], y.values[0])):
                        w = [domain, T, i, l]; z = score(x, tags[l, j], check[j], roundings=rounds[j]); count(f"BF16 {'KV'[j]}", z, w); a.all_tokens and count(f"BF16 {'KV'[j]} all tokens", lasting(z), w)
                        for f in a.formats:
                            v, step = mx_decode(*mx_encode(x, FORMATS[f]), FORMATS[f])
                            z = score(v, tags[l, j], check[j], noise=noise_code(x, check[j], step, rounds[j])); count(f"{f} {'KV'[j]}", z, w); a.all_tokens and count(f"{f} {'KV'[j]} all tokens", lasting(z), w)
        print(T, f"{time.time() - t0:.0f}s", {k: v[0] for k, v in top.items()}, flush=True)
    commit = ROOT / "COMMIT"; d = ROOT / "results" / ("clean_all_tokens" if a.all_tokens else "clean"); d.mkdir(parents=True, exist_ok=True)
    out = dict(commit=commit.read_text().strip() if commit.exists() else None, model=a.model, prompts=used, bin_width=0.1, checks={k: int(h.sum()) for k, h in hist.items()},
               highest={k: dict(score=v[0], domain=v[1], tokens=v[2], prompt=v[3], layer=v[4], head_or_group=v[-2], position=v[-1]) for k, v in top.items()}, histogram={k: h.tolist()[: int(h.nonzero().max()) + 1] for k, h in hist.items()})
    (d / f"{a.model.split('/')[-1]}_{'mi300x' if DEV == 'cuda' else 'cpu'}{'_fresh' if a.fresh else ''}.json").write_text(json.dumps(out) + "\n", newline="\n"); print("CLEAN_DONE", flush=True)


main()
