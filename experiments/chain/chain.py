"""Faults at every step between the prefill arithmetic and the first decoded token, against complete chains of protection.

One batch holds the same prompt many times, and every row gets one fault while the real prefill runs, so that a fault spreads as it
would in a server. Sites:
    upstream     output of another linear layer (query, output, or MLP projection)
    project      output of the K or V projection
    project_tag  the same, and the same fault also hits the arithmetic that makes the tag (a broken unit used twice)
    rope         a key after position encoding, before attention uses it
    store        the cached entry, after attention has used it
    encode       MX codes or scales, at the sender
    ulp          only the lowest bit of one projection output: a control, no larger than one rounding step
    decode       the receiver's conversion back to BF16, after the digest of the payload was checked
Every row records the evidence of each check, so any chain of checks can be judged afterwards (see summarize.py).

Damage is measured by decoding 24 tokens of the original text in float32 and comparing with the same row of a batch without faults.
Two such batches must agree in every bit, or the run stops. BF16 rounding falls differently in another batch size, so each prompt is also
prefilled in five other batch sizes. The rule, fixed before the first run: a fault is damaging if its KL divergence at any of the
24 tokens is above 0.01 and above every fault-free rerun of the same prompt.

Usage: python chain.py --model M [--prompts 100] [--groups 6]   (after data/build_prompts.py)
"""
import argparse, json, os, random, sys, time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments" / "demo")]
from handoff_demo import CONVERT, VALUES, corrupt_conversion, corrupt_values, draw  # noqa: E402
from kvwitness import FORMATS, TagMaker, conversion_ok, mx_decode, mx_encode, noise_code, normalise, rope_check_vectors, score, tag_vectors  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-7B"); ap.add_argument("--prompt", type=int, default=1024); ap.add_argument("--cont", type=int, default=24)
ap.add_argument("--prompts", type=int, default=100); ap.add_argument("--groups", type=int, default=6); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--format", default="MXINT8", choices=[f for f in FORMATS])
ap.add_argument("--parts", type=int, default=1, help="measure the damage of a batch in so many parts, to save memory; reference and faulty rows are split alike")
ap.add_argument("--rescore", help="an earlier result file: inject the same faults, compute only the checks of the K and V path again and take the rest from the file")
a = ap.parse_args(); P, F, GROUP, RERUNS = a.prompt, FORMATS[a.format], 512, (1, 2, 3, 5, 8)
LAST = VALUES[:1] + VALUES[2:] + ("scale_bit",)
ROWS = [(s, k) for s in ("upstream", "project", "project_tag", "rope", "store") for k in VALUES if (s, k) != ("project_tag", "stale")]
ROWS += [("encode", k) for k in CONVERT + ("scale_bit",)] + [("decode", k) for k in LAST] + [("ulp", "ulp")] * 6
R = len(ROWS)
COMMIT = (ROOT / "COMMIT").read_text().strip() if (ROOT / "COMMIT").exists() else None; SOURCE = {}


def prompts():
    tok = AutoTokenizer.from_pretrained(a.model); sets = json.loads((ROOT / "data" / "prompts.json").read_text(encoding="utf-8")); need = P + a.cont; out = []
    for i in range(max(map(len, sets.values()))):                           # one of each set in turn
        for name, texts in sets.items():
            if i < len(texts):
                ids = tok(texts[i], return_tensors="pt").input_ids[0]
                if len(ids) >= need: out.append((name, ids[:need].to(DEV)))
    return out


@torch.no_grad()
def main():
    if DEV == "cuda": torch.cuda.set_per_process_memory_fraction(float(os.environ.get("GPU_SHARE", 1)))
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to(DEV).eval(); c = model.config
    L, H = c.num_hidden_layers, c.num_key_value_heads; D = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    cos, sin = model.model.rotary_emb(torch.zeros(1, 1, device=DEV), torch.arange(P, device=DEV)[None]); check = (rope_check_vectors(cos[0], sin[0]), tag_vectors(D, DEV))
    rounds = 4 if hasattr(model.model.layers[0].self_attn, "k_norm") else 2, 2
    now = dict(plan={}, watch=False, layer=0, keep=None); others = []

    def hit(out, key, tags=None):
        """Apply the faults planned for this tensor; out [B, T, columns]."""
        for r, t, col, f, donor, both in now["plan"].get(key, ()):
            s = slice(t, t + f["span"]), slice(col, col + D); x = out[(r,) + s]
            if f["values"] == "ulp": out[r, t, col].view(torch.int16).bitwise_xor_(1); continue
            out[(r,) + s] = corrupt_values(x, donor if donor is not None else out[r, (t + P // 2) % (P - 32):][: f["span"], s[1]], f)
            if both:                                                        # the same broken unit makes the tag
                i = f["lane"] % 2; y = tags[r, col // D, s[0], i]
                tags[r, col // D, s[0], i] = 0 if f["values"].startswith("zero") else (y.view(torch.int32) | 1 << (f["bit"] + 16) if f["values"] == "stuck_lane" else y.view(torch.int32) ^ 1 << (f["bit"] + 16)).view(torch.float32)

    for l, layer in enumerate(model.model.layers):
        at = layer.self_attn; norm = getattr(at, "k_norm", None)
        for j, p in enumerate((at.k_proj, at.v_proj)):
            gain = norm if j == 0 else None
            makers = TagMaker(p.weight, p.bias, H), TagMaker(p.weight, p.bias, H, gain.weight) if gain is not None else None
            def hook(_m, inp, out, l=l, j=j, makers=makers, gain=gain):
                now["layer"] = l
                if now["keep"] is not None: now["keep"][l, j] = out[0].clone()
                if not now["watch"]: return None
                out = out.clone(); tags = makers[0](inp[0]); hit(out, (l, j), tags); raw = out.unflatten(-1, (H, D)).transpose(1, 2)
                now["abft"] = torch.maximum(now["abft"], score(raw, tags, check[1]).amax((1, 2)))
                now["tags"][l, j] = tags if gain is None else normalise(makers[1](inp[0]), raw, gain.variance_epsilon)
                return out
            p.register_forward_hook(hook)
        for name, p in (("q", at.q_proj), ("o", at.o_proj), ("gate", layer.mlp.gate_proj), ("up", layer.mlp.up_proj), ("down", layer.mlp.down_proj)):
            others.append((l, name)); make = TagMaker(p.weight, p.bias, p.out_features // GROUP); u = tag_vectors(GROUP, DEV)
            def hook(_m, inp, out, key=(l, name), make=make, u=u):
                if not now["watch"]: return None
                out = out.clone(); hit(out, key)
                if a.rescore: return out
                tags = make(inp[0])
                now["upstream"] = torch.maximum(now["upstream"], score(out.unflatten(-1, (-1, GROUP)).transpose(1, 2), tags, u).amax((1, 2)))
                return out
            p.register_forward_hook(hook)
    lib = sys.modules[type(model).__module__]; rope = lib.apply_rotary_pos_emb
    def rope_with_faults(q, k, *x, **y):
        q, k = rope(q, k, *x, **y)
        if now["watch"] and now["plan"].get((now["layer"], "rope")):
            k = k.clone()
            for r, t, col, f, donor, _ in now["plan"][now["layer"], "rope"]:
                s = r, col // D, slice(t, t + f["span"]); k[s] = corrupt_values(k[s], donor, f)
        return q, k
    lib.apply_rotary_pos_emb = rope_with_faults

    def prefill(ids, n):
        k = model(ids[None, :P].expand(n, -1), use_cache=True, logits_to_keep=1).past_key_values
        return [torch.stack([getattr(y, m) for y in k.layers]) for m in ("keys", "values")]          # [L, B, H, P, D]

    data = prompts(); assert len(data) >= a.prompts + 20, len(data); test, calibration = data[: a.prompts], data[-20:]
    zero = lambda x: layerwise(lambda y: (y == 0).sum(-1), x); size = lambda x: layerwise(lambda y: y.float().norm(dim=-1), x); peak = lambda x: layerwise(lambda y: y.float().abs().amax(-1), x)
    seen = [[f(x) for f in (peak, zero, size) for x in prefill(ids, 1)] for _, ids in calibration]    # normal ranges from 20 other prompts
    hi = [torch.stack([s[i] for s in seen]).float().amax((0, 2, 4), keepdim=True)[0] for i in range(6)]; lo = [torch.stack([s[i] for s in seen]).amin((0, 2, 4), keepdim=True)[0] for i in (4, 5)]
    def simple(kv):
        """How far range, zero count and norm leave their normal range, as three ratios per row. Limits are chosen afterwards."""
        w = lambda x: x.nan_to_num(nan=1e9, posinf=1e9).amax((0, 2, 3))
        both = [torch.stack((w(peak(x) / hi[j]), w(zero(x).float()), torch.maximum(w(size(x) / hi[4 + j]), w(lo[j] / size(x).clamp_min(1e-9))))) for j, x in enumerate(kv)]
        return torch.maximum(*both).T.tolist()
    exact = None if a.rescore else AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).to(DEV).eval(); lib.apply_rotary_pos_emb = rope_with_faults
    before = json.load(open(a.rescore)) if a.rescore else None
    if before: assert (before["model"], before["format"], before["prompt"], before["seed"], before["rows_per_batch"]) == (a.model, a.format, P, a.seed, R); SOURCE["rescored_from"] = before["commit"]

    def logp(kv, ids):
        n = kv[0].shape[1]; step = -(-R // a.parts)
        return torch.cat([logp_part([x[:, i:i + step] for x in kv], ids) for i in range(0, n, step)])

    def logp_part(kv, ids):
        k = DynamicCache(); n = kv[0].shape[1]
        for l in range(L): k.update(kv[0][l].float(), kv[1][l].float(), l)
        return exact(ids[P:][None].expand(n, -1), past_key_values=k, position_ids=torch.arange(P, P + a.cont, device=DEV)[None].expand(n, -1)).logits.log_softmax(-1)

    trip = lambda kv: [layerwise(got_clean, x) for x in kv]
    def moved(ref, x):
        d = (ref.exp() * (ref - x)).sum(-1).amax(-1); return torch.nan_to_num(d, nan=1e9, posinf=1e9).tolist(), (x.argmax(-1) != ref.argmax(-1)).any(-1).tolist()

    rows, clean_rows, t0, old = [], [], time.time(), None
    for s, (domain, ids) in enumerate([calibration[0]] + test, -1):          # the first round only provides stale data
        now["keep"] = {}; clean = prefill(ids, R); raw, now["keep"] = now["keep"], None
        donor = dict(raw=raw, kv=[x[:, 0].clone() for x in clean])
        if old is None: old = donor; continue
        assert before or all(torch.equal(x, y) for x, y in zip(clean, prefill(ids, R))), "two identical batches differ"
        ref = None if before else logp(trip(clean), ids); reruns = []
        for n in () if before else RERUNS:
            kl, top = moved(ref[:1], logp(trip(prefill(ids, n)), ids)[:1]); reruns.append((round(kl[0], 6), top[0]))
        clean_rows.append(dict(prompt=s, domain=domain, reruns=before["clean"][s]["reruns"] if before else reruns, simple=before["clean"][s]["simple"] if before else simple([x[:, :1] for x in clean])[0]))
        for g in range(a.groups):
            plan, info, late = {}, [], []
            for r, (site, kind) in enumerate(ROWS):
                rng = random.Random(f"{a.seed}-{s}-{g}-{r}"); f = draw(rng, D, 0) | dict(values=kind, convert=kind, span=rng.choice((1, 4, 32))); f["row"] %= f["span"]
                l, j, h, t = rng.randrange(L), rng.randrange(2), rng.randrange(H), rng.randrange(P - 32 + 1); w = slice(t, t + f["span"]); key = None
                if site == "upstream":
                    key = rng.choice(others); wide = dict(model.model.layers[key[0]].named_modules()); wide = next(m for n, m in wide.items() if n.endswith(key[1] + "_proj")).out_features
                    plan.setdefault(key, []).append((r, t, D * rng.randrange(wide // D), f, None, False)); l = key[0]
                elif site in ("project", "project_tag", "ulp"): plan.setdefault((l, j), []).append((r, t, h * D, f, old["raw"][l, j][w, h * D:(h + 1) * D], site == "project_tag"))
                elif site == "rope": j = 0; plan.setdefault((l, "rope"), []).append((r, t, h * D, f, old["kv"][0][l, h, w], False))
                else: late.append((site, r, l, j, h, w, f))
                info.append(dict(site=site, kind=kind, span=f["span"], bit=f["bit"], layer=l, kv=j, module=key[1] if key else None))
            kv = got = v = codes = scales = sealed = g_ = None                  # free the last group before the next prefill
            now.update(plan=plan, watch=True, tags={}, abft=torch.zeros(R, device=DEV), upstream=torch.zeros(R, device=DEV)); kv = prefill(ids, R); now.update(plan={}, watch=False)
            for site, r, l, j, h, w, f in late:
                if site == "store": kv[j][l, r, h, w] = corrupt_values(kv[j][l, r, h, w], old["kv"][j][l, h, w], f)
            tag, rx, compared, got = torch.zeros(R, device=DEV), torch.zeros(R, device=DEV), torch.zeros(R, dtype=torch.bool, device=DEV), []
            for j in (0, 1):
                codes, scales = layerwise(lambda x: mx_encode(x, F), kv[j])
                for site, r, l, jj, h, w, f in late:
                    if site == "encode" and jj == j:
                        x, y = codes[l, r, h, w], scales[l, r, h, w]
                        if f["convert"] == "scale_bit": y[:, f["block"]] ^= 1 << f["code_bit"]
                        else: corrupt_conversion(x, y, f)
                compared |= layerwise(lambda x, c, y: (~conversion_ok(x, c, y, F)).any(-1).any(-1).any(-1), kv[j], codes, scales).any(0)
                def seal(x, c, y): v, step = mx_decode(c, y, F); return v.to(torch.bfloat16), noise_code(x, check[j], step, rounds[j])
                v, sealed = layerwise(seal, kv[j], codes, scales); g_ = torch.stack([now["tags"][l, j] for l in range(L)])
                for site, r, l, jj, h, w, f in late:
                    if site == "decode" and jj == j:
                        if f["values"] == "scale_bit":
                            y = scales[l, r, h, w].clone(); y[:, f["block"]] ^= 1 << f["code_bit"]; v[l, r, h, w] = mx_decode(codes[l, r, h, w], y, F)[0].to(torch.bfloat16)
                        else: v[l, r, h, w] = corrupt_values(v[l, r, h, w], got_clean(old["kv"][j][l, h, w]), f)
                for l in range(L):
                    tag = torch.maximum(tag, score(kv[j][l], g_[l], check[j], roundings=rounds[j]).amax((1, 2))); rx = torch.maximum(rx, score(v[l], g_[l], check[j], noise=sealed[l]).amax((1, 2)))
                got.append(v)
            value = lambda x: [round(min(y, 1e9), 3) for y in x.tolist()]
            if before: was = [dict(zip(before["columns"], x)) for x in before["rows"][len(rows):len(rows) + R]]; kl, top, cheap = ([x[k] for x in was] for k in ("kl", "top1", "simple"))
            else: cheap = simple(kv); kl, top = moved(ref, logp(got, ids))
            for i, k, t1, *e in zip(info, kl, top, [x["upstream"] for x in was] if before else value(now["upstream"]), value(now["abft"]), value(tag), compared.tolist(), value(rx), cheap):
                rows.append(i | dict(prompt=s, kl=round(k, 6), top1=t1, upstream=e[0], abft=e[1], tag=e[2], compare=e[3], receive=e[4], simple=[round(min(y, 1e9), 3) for y in e[5]]))
            if before:                                                       # same faults, same check of the product up to float32 rounding, same comparison after conversion
                same = lambda k, x, y: abs(x - y) <= 1e-5 * abs(y) + 2e-3 if k == "abft" else x == y
                assert all(same(k, x[k], y[k]) for x, y in zip(rows[-R:], was) for k in x if k not in ("tag", "receive")), f"prompt {s}: a fault differs from the earlier run"
        old = donor
        if s % 5 == 0:
            print(f"prompt {s}, {time.time() - t0:.0f}s", flush=True)
            save(rows, clean_rows)
    save(rows, clean_rows); print("CHAIN_DONE", len(rows), f"{time.time() - t0:.0f}s", flush=True)


def layerwise(fn, *x):
    """fn on one layer at a time, which needs far less memory than all layers at once and gives the same bits."""
    y = [fn(*z) for z in zip(*x)]; return tuple(map(torch.stack, zip(*y))) if isinstance(y[0], tuple) else torch.stack(y)


got_clean = lambda x: mx_decode(*mx_encode(x, F), F)[0].to(torch.bfloat16)


def save(rows, clean_rows):
    d = ROOT / "results" / "chain"; d.mkdir(parents=True, exist_ok=True); keys = list(rows[0]) if rows else []
    out = dict(commit=COMMIT, **SOURCE, model=a.model, format=a.format, prompt=P, continuation=a.cont, seed=a.seed, rows_per_batch=R, parts=a.parts, reruns=RERUNS,
               hardware=torch.cuda.get_device_name(0) if DEV == "cuda" else "cpu", clean=clean_rows, columns=keys, rows=[[r[k] for k in keys] for r in rows])
    (d / f"{a.model.split('/')[-1]}_{'mi300x' if DEV == 'cuda' else 'cpu'}_{a.format}_p{P}{f'_seed{a.seed}' if a.seed else ''}.json").write_text(json.dumps(out) + "\n", newline="\n")


if __name__ == "__main__": main()
