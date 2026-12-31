"""Cost of the obvious alternative to the tag: run each K and V projection twice and compare the results exactly.

Both checks start from the same stored projection inputs and outputs, so only the checking work is timed.
Recomputing catches every transient fault in the projection, but it needs the projection input, so a receiver cannot use it.

Usage: python recompute_cost.py [--model M] [--tokens 2048] [--reps 20]
"""
import argparse, json, statistics, sys, time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from kvwitness import TagMaker, score, tag_vectors  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-7B")
ap.add_argument("--tokens", type=int, default=2048)
ap.add_argument("--reps", type=int, default=20)
a = ap.parse_args(); dev = "cuda" if torch.cuda.is_available() else "cpu"
check = torch.compile(lambda y, t, u: score(y, t, u).amax())
differ = torch.compile(lambda p, q: (p != q).any())


def timed(fn):
    if dev == "cuda": torch.cuda.synchronize()
    t = time.perf_counter(); r = fn()
    if dev == "cuda": torch.cuda.synchronize()
    return (time.perf_counter() - t) * 1e3, r


@torch.no_grad()
def main():
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to(dev).eval(); c = model.config
    H = c.num_key_value_heads; jobs = []
    normed = {id(l.self_attn.k_proj) for l in model.model.layers if hasattr(l.self_attn, "k_norm")}     # these keys are checked twice, before the norm and in the cache
    def hook(p, inp, out):
        n = 1 + (id(p) in normed); jobs.append((p, inp[0].clone(), out.clone(), TagMaker(torch.cat([p.weight] * n), None if p.bias is None else torch.cat([p.bias] * n), H * n)))
    for layer in model.model.layers:
        for p in (layer.self_attn.k_proj, layer.self_attn.v_proj): p.register_forward_hook(hook)
    model(torch.randint(1000, c.vocab_size, (1, a.tokens), device=dev), use_cache=False, logits_to_keep=1)
    done, u = list(jobs), tag_vectors(c.hidden_size // c.num_attention_heads, dev)
    heads = torch.stack([y[0].unflatten(-1, (H, -1)).transpose(0, 1) for _, _, y, _ in done])
    linear = torch.nn.functional.linear
    def tag():
        t = [m(x)[0] for _, x, _, m in done]; z = check(heads, torch.stack([y[:H] for y in t]), u)
        return torch.maximum(z, check(heads[::2], torch.stack([y[H:] for y in t[::2]]), u)) if normed else z
    steps = {"tag": tag,
             "recompute": lambda: torch.stack([differ(linear(x, p.weight, p.bias), y) for p, x, y, _ in done]).any()}
    first = {k: f().item() for k, f in steps.items()}
    for f in steps.values(): f(); f()
    ms = {k: [] for k in steps}
    for _ in range(a.reps):
        for k, f in steps.items(): ms[k].append(timed(f)[0])
    commit = ROOT / "COMMIT"
    out = dict(commit=commit.read_text().strip() if commit.exists() else None, model=a.model, hardware=torch.cuda.get_device_name(0) if dev == "cuda" else "cpu", tokens=a.tokens, reps=a.reps,
               clean_max_score=round(first["tag"], 2), clean_recompute_differs=bool(first["recompute"]),
               median_ms={k: round(statistics.median(v), 3) for k, v in ms.items()}, range_ms={k: [round(min(v), 3), round(max(v), 3)] for k, v in ms.items()})
    print(json.dumps(out)); d = ROOT / "results" / "baselines"; d.mkdir(parents=True, exist_ok=True)
    (d / f"{a.model.split('/')[-1]}_{'mi300x' if 'MI300X' in out['hardware'] else dev}_recompute_t{a.tokens}.json").write_text(json.dumps(out, indent=1) + "\n", newline="\n")


main()
