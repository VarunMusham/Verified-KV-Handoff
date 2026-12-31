"""Cost of guarding an entry from the projection to the conversion, with one travelling tag or with a separate check for each step.

    tag       the tag of each K and V projection, scored on the rotated entry (Qwen3: also on the key before its norm)
    tag_all   the same, and all tokens of a head judged together
    separate  the same product checksum, scored on the raw projection, then norm and rotation of the keys done again and compared, and
              a digest of the entry taken after rotation and again before conversion, for the time it is stored
Both chains go on with the same comparison after conversion and the same digests of the record, which are left out here.
All inputs are stored first, so only the checking work is timed.

Usage: python chain_cost.py [--model M] [--tokens 2048] [--reps 20]
"""
import argparse, json, statistics, sys, time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from kvwitness import TagMaker, normalise, rope_check_vectors, score, tag_vectors  # noqa: E402
from kvwitness.handoff import digest_tensor, sum_words  # noqa: E402
from kvwitness.tag import apply_rope, lasting  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-7B"); ap.add_argument("--tokens", type=int, default=2048); ap.add_argument("--reps", type=int, default=20)
ap.add_argument("--layers", type=int, help="keep only the first layers, to test this script; nothing is saved")
a = ap.parse_args(); dev = "cuda" if torch.cuda.is_available() else "cpu"; build = torch.compile if dev == "cuda" else lambda f: f
check = build(lambda y, t, u, r: score(y, t, u, roundings=r).amax()); kernel = build(sum_words)
def both_ways(y, t, u, r): z = score(y, t, u, roundings=r); return torch.maximum(z.amax(), 4 * lasting(z).amax())      # limits 8 and 2
check_all = build(both_ways); turn = build(apply_rope); differ = build(lambda x, y: (x != y).any())      # rotation and its repetition must be the same compiled code, or rounding differs


def timed(fn):
    if dev == "cuda": torch.cuda.synchronize()
    t = time.perf_counter(); r = fn()
    if dev == "cuda": torch.cuda.synchronize()
    return (time.perf_counter() - t) * 1e3, r


@torch.no_grad()
def main():
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, **(dict(num_hidden_layers=a.layers) if a.layers else {})).to(dev).eval(); c = model.config
    H = c.num_key_value_heads; D = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads; T, layers = a.tokens, model.model.layers; store = {}
    for l, layer in enumerate(layers):
        for j, p in enumerate((layer.self_attn.k_proj, layer.self_attn.v_proj)): p.register_forward_hook(lambda _m, i, o, key=(l, j): store.update({key: (i[0].clone(), o.clone())}))
    model(torch.randint(1000, c.vocab_size, (1, T), device=dev), use_cache=False, logits_to_keep=1)
    where = torch.arange(T, device=dev)[None]; cos, sin = (x[0] for x in model.model.rotary_emb(torch.zeros(1, 1, device=dev, dtype=torch.bfloat16), where))
    u = rope_check_vectors(*(x[0] for x in model.model.rotary_emb(torch.zeros(1, 1, device=dev), where))), tag_vectors(D, dev); norms = [getattr(x.self_attn, "k_norm", None) for x in layers]; normed = norms[0] is not None
    split = lambda y: y[0].unflatten(-1, (H, D)).transpose(0, 1); raw = [[split(store[l, j][1]) for l in range(len(layers))] for j in (0, 1)]
    again = lambda: torch.stack([n(x) for n, x in zip(norms, raw[0])]) if normed else keys
    raws = [torch.stack(x) for x in raw]; keys = raws[0]; keys = again(); K, V = turn(keys, cos, sin), raws[1]
    plain = [[TagMaker(p.weight, p.bias, H) for p in (x.self_attn.k_proj, x.self_attn.v_proj)] for x in layers]
    both = [TagMaker(torch.cat([x.self_attn.k_proj.weight] * 2), None if x.self_attn.k_proj.bias is None else torch.cat([x.self_attn.k_proj.bias] * 2), 2 * H, torch.cat((torch.ones(H, D, device=dev), n.weight.expand(H, D)))) for x, n in zip(layers, norms)] if normed else None

    def tags(j): return torch.stack([m[j](store[l, j][0])[0] for l, m in enumerate(plain)])
    def tag(check=check):
        z = check(V, tags(1), u[1], 2)
        if not normed: return torch.maximum(z, check(K, tags(0), u[0], 2))
        t = torch.stack([m(store[l, 0][0])[0] for l, m in enumerate(both)])
        return torch.stack((z, check(raws[0], t[:, :H], u[1], 2), check(K, normalise(t[:, H:], raws[0], norms[0].variance_epsilon), u[0], 4))).amax()
    def separate():
        z = torch.maximum(check(raws[0], tags(0), u[1], 2), check(V, tags(1), u[1], 2)); wrong = differ(turn(again(), cos, sin), K)
        first, last = (digest_tensor(K, V, kernel=kernel) for _ in range(2)); return torch.where(wrong | (first != last), torch.inf, z)
    steps = dict(tag=tag, tag_all=lambda: tag(check_all), separate=separate); clean = {k: round(f().item(), 2) for k, f in steps.items()}
    for f in steps.values(): f(); f()
    ms = {k: [] for k in steps}
    for i in range(a.reps):
        for k, f in list(steps.items())[:: 1 if i % 2 else -1]: ms[k].append(timed(f)[0])
    commit = ROOT / "COMMIT"
    out = dict(commit=commit.read_text().strip() if commit.exists() else None, model=a.model, hardware=torch.cuda.get_device_name(0) if dev == "cuda" else "cpu", tokens=T, reps=a.reps, clean_max_score=clean,
               median_ms={k: round(statistics.median(v), 3) for k, v in ms.items()}, range_ms={k: [round(min(v), 3), round(max(v), 3)] for k, v in ms.items()})
    print(json.dumps(out))
    if a.layers: return
    d = ROOT / "results" / "baselines"; d.mkdir(parents=True, exist_ok=True); (d / f"{a.model.split('/')[-1]}_{'mi300x' if dev == 'cuda' else dev}_chain_t{T}.json").write_text(json.dumps(out, indent=1) + "\n", newline="\n")


main()
