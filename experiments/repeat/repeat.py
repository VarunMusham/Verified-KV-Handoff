"""Defects that repeat: the sender computes the same wrong value every time, so running a step twice cannot show them.

Production studies report faulty units that return on the same device, while chain.py injects faults that strike once. Here every row of
a batch is a prefill on a sender with one lasting defect:
    table_bit    one bit is wrong in one column of the cos or sin table of position encoding, at every position
    table_row    one position of the table holds the row of another position
    table_shift  from some position on, the table is off by a few positions
    rope_lane    one bit is stuck in one of 32 lanes that write rotated queries and keys
    project_lane one bit is stuck in one of 32 lanes that write K or V projections
Table defects reach all layers, since the table is made once. Lane defects reach one layer or all of them, by draw.

Every row records what each check sees. "twice" repeats the rotation with the same defect and compares. The sender's tag check uses the
sender's own table, and the receiver's check a table of its own. Limits, damage rule and payload format are those of chain.py.

Usage: python repeat.py --model M [--prompts 40] [--each 6]   (uses data/corpus.txt if data/prompts.json does not exist)
"""
import argparse, copy, json, random, sys, time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from kvwitness.handoff import digest_tensor  # noqa: E402
from kvwitness.tag import lasting  # noqa: E402
from kvwitness import FORMATS, TagMaker, conversion_ok, mx_decode, mx_encode, noise_code, normalise, rope_check_vectors, score, tag_vectors  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"; KINDS = ("table_bit", "table_row", "table_shift", "rope_lane", "project_lane")
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B"); ap.add_argument("--prompt", type=int, default=1024); ap.add_argument("--cont", type=int, default=24)
ap.add_argument("--prompts", type=int, default=40); ap.add_argument("--each", type=int, default=6); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--skip", type=int, default=0, help="leave out so many prompts, for a run on text that earlier runs did not use")
ap.add_argument("--other-hardware", action="store_true", help="the receiver also runs on the CPU, with a position table made there")
ap.add_argument("--simple", action="store_true", help="also range, zero count and norm at both servers, with ranges from 20 other prompts")
ap.add_argument("--layers", type=int, help="keep only the first layers, to test this script; nothing is saved")
a = ap.parse_args(); P, F, RERUNS, R = a.prompt, FORMATS["MXINT8"], (1, 2, 3, 5, 8), len(KINDS) * a.each


def prompts():
    tok = AutoTokenizer.from_pretrained(a.model); need = P + a.cont; path = ROOT / "data" / "prompts.json"
    if not path.exists():
        ids = tok((ROOT / "data" / "corpus.txt").read_text(encoding="utf-8", errors="ignore"), return_tensors="pt").input_ids[0]; out = [("corpus", x.to(DEV)) for x in ids[: len(ids) // need * need].view(-1, need)]; return out[: a.prompts], out[-3:]
    sets, out = json.loads(path.read_text(encoding="utf-8")), []
    for i in range(max(map(len, sets.values()))):
        for name, texts in sets.items():
            if i < len(texts):
                ids = tok(texts[i], return_tensors="pt").input_ids[0]
                if len(ids) >= need: out.append((name, ids[:need].to(DEV)))
    return (out[a.skip: a.skip + a.prompts], out[-20:]) if a.simple else (out[a.skip: a.skip + a.prompts], [])


def cpu_name():
    try: return next(x.split(":")[1].strip() for x in open("/proc/cpuinfo") if x.startswith("model name"))
    except OSError: return "cpu"


def stuck(x, d):
    """x [..., D] in BF16 with one bit stuck at 1 in one of 32 lanes."""
    x = x.clone(); x.view(torch.int16)[..., d["lane"]::32] |= 1 << d["bit"]; return x


layerwise = lambda fn, *x: torch.stack([fn(*z) for z in zip(*x)])
convert = lambda x: mx_decode(*mx_encode(x, F), F)[0].to(torch.bfloat16)


@torch.no_grad()
def main():
    cut = dict(num_hidden_layers=a.layers) if a.layers else {}; load = lambda t: AutoModelForCausalLM.from_pretrained(a.model, dtype=t, **cut).to(DEV).eval()
    model, exact = load(torch.bfloat16), load(torch.float32); c = model.config; L, H = c.num_hidden_layers, c.num_key_value_heads
    D = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads; where = torch.arange(P, device=DEV)[None]
    good = [x[0] for x in model.model.rotary_emb(torch.zeros(1, 1, device=DEV), where)]; check = rope_check_vectors(*good), tag_vectors(D, DEV)
    table = [x[0] for x in model.model.rotary_emb(torch.zeros(1, 1, device=DEV, dtype=torch.bfloat16), where)]     # as the model uses it
    if a.other_hardware: far = copy.deepcopy(model.model.rotary_emb).cpu(); far = far(torch.zeros(1, 1), where.cpu()); far_check = rope_check_vectors(far[0][0], far[1][0]), tag_vectors(D, "cpu")
    normed = hasattr(model.model.layers[0].self_attn, "k_norm"); rounds = 4 if normed else 2, 2
    now = dict(watch=False, layer=0, plan=[])
    lib = sys.modules[type(model).__module__]; rope = lib.apply_rotary_pos_emb

    def rotate(q, k, cos, sin, *x, **y):
        if not now["watch"]: return rope(q, k, cos, sin, *x, **y)
        def once():
            out = [z.clone() for z in rope(q, k, *now["table"], *x, **y)]
            for r, d in enumerate(now["plan"]):
                if d["kind"] == "rope_lane" and d["layer"] in (None, now["layer"]):
                    for z in out: z[r] = stuck(z[r], d)
            return out
        one, two = once(), once(); now["twice"] |= (one[1].view(torch.int16) != two[1].view(torch.int16)).flatten(1).any(1); return tuple(one)
    lib.apply_rotary_pos_emb = rotate

    for l, layer in enumerate(model.model.layers):
        at = layer.self_attn; norm = getattr(at, "k_norm", None)
        for j, p in enumerate((at.k_proj, at.v_proj)):
            gain = norm if j == 0 else None; makers = TagMaker(p.weight, p.bias, H), TagMaker(p.weight, p.bias, H, gain.weight) if gain is not None else None
            def hook(_m, inp, out, l=l, j=j, makers=makers, gain=gain):
                now["layer"] = l
                if not now["watch"]: return None
                out = out.clone()
                for r, d in enumerate(now["plan"]):
                    if d["kind"] == "project_lane" and d["kv"] == j and d["layer"] in (None, l): out[r] = stuck(out[r].unflatten(-1, (H, D)), d).flatten(-2)
                raw = out.unflatten(-1, (H, D)).transpose(1, 2); tags = makers[0](inp[0]); now["product"] = torch.maximum(now["product"], score(raw, tags, check[1]).amax((1, 2)))
                now["tags"][l, j] = tags if gain is None else normalise(makers[1](inp[0]), raw, gain.variance_epsilon); return out
            p.register_forward_hook(hook)

    def prefill(ids, n):
        k = model(ids[None, :P].expand(n, -1), use_cache=True, logits_to_keep=1).past_key_values
        return [torch.stack([getattr(y, m) for y in k.layers[:L]]) for m in ("keys", "values")]

    def logp(kv, ids):
        out = []
        for i in range(0, kv[0].shape[1], 8):                                # in parts, to save memory; reference and defective rows are split alike
            k = DynamicCache(); x = [y[:, i:i + 8] for y in kv]; n = x[0].shape[1]
            for l in range(L): k.update(x[0][l].float(), x[1][l].float(), l)
            out.append(exact(ids[P:][None].expand(n, -1), past_key_values=k, position_ids=torch.arange(P, P + a.cont, device=DEV)[None].expand(n, -1)).logits.log_softmax(-1))
        return torch.cat(out)

    def moved(ref, x): return torch.nan_to_num((ref.exp() * (ref - x)).sum(-1).amax(-1), nan=1e9, posinf=1e9).tolist()
    trip = lambda kv: [layerwise(convert, x) for x in kv]; rows, clean, t0 = [], [], time.time(); test, others = prompts(); assert len(test) == a.prompts or a.layers
    look = lambda x: (x.float().abs().amax(-1), (x == 0).sum(-1).float(), x.float().norm(dim=-1))                          # [B, H, P] each, as in chain.py
    big = lambda x: x.nan_to_num(nan=1e9, posinf=1e9).flatten(1).amax(1)
    if a.simple:                                                             # the normal range of each head, at the sender (BF16) and at the receiver (converted)
        normal = {}
        for _, ids in others:
            kv = prefill(ids, 1)
            for j in (0, 1):
                for l in range(L):
                    for side, x in enumerate((kv[j][l], convert(kv[j][l]))):
                        pk, _, n = look(x[:1]); new = pk.amax((0, 2)), n.amax((0, 2)), n.amin((0, 2)); q = normal.get((side, j, l), new); normal[side, j, l] = torch.maximum(q[0], new[0]), torch.maximum(q[1], new[1]), torch.minimum(q[2], new[2])
    def simple(x, side, j, l):
        """How far range, zero count and norm leave their normal range, [R, 3]. Limits are chosen afterwards."""
        (pk, z, n), (hp, hn, ln) = look(x), (y[None, :, None] for y in normal[side, j, l])
        return torch.stack((big(pk / hp), big(z), torch.maximum(big(n / hn), big(ln / n.clamp_min(1e-9)))), -1)
    for s, (domain, ids) in enumerate(test):
        ref = logp(trip(prefill(ids, R)), ids); floor = [moved(ref[:1], logp(trip(prefill(ids, n)), ids)[:1])[0] for n in RERUNS]; clean.append(dict(prompt=s, domain=domain, reruns=floor))
        for control in (True, False):                                        # the same harness without a defect must raise no alarm
            plan, cos, sin = [], *(x.expand(R, -1, -1).clone() for x in table)
            for r in range(R):
                rng = random.Random(f"{a.seed}-{s}-{r}"); t = rng.randrange(P - 64)
                d = dict(kind="none" if control else KINDS[r % len(KINDS)], lane=rng.randrange(32), bit=rng.randrange(15), pair=rng.randrange(D // 2), sine=rng.randrange(2), at=t, by=rng.choice((1, 2, 8, 32)), layer=rng.choice((None, rng.randrange(L))), kv=rng.randrange(2)); plan.append(d)
                if d["kind"] == "table_bit": (cos, sin)[d["sine"]].view(torch.int16)[r][:, [d["pair"], d["pair"] + D // 2]] ^= 1 << d["bit"]
                for x, y in zip((cos, sin), table):
                    if d["kind"] == "table_row": x[r, t] = y[t + d["by"]]
                    if d["kind"] == "table_shift": x[r, t + d["by"]:] = y[t: P - d["by"]]
            now.update(watch=True, plan=plan, table=(cos, sin), tags={}, twice=torch.zeros(R, dtype=torch.bool, device=DEV), product=torch.zeros(R, device=DEV)); kv = prefill(ids, R); now["watch"] = False
            tag, receive, tag_all, receive_all, differs, got = *(torch.zeros(R, device=DEV) for _ in range(4)), torch.zeros(R, dtype=torch.bool, device=DEV), []
            far_one, far_all, far_digest = [0.0] * R, [0.0] * R, [True] * R
            differs, got = torch.zeros(R, dtype=torch.bool, device=DEV), []
            own = [rope_check_vectors(x.float(), y.float()) / (x.float() ** 2 + y.float() ** 2)[:, None] for x, y in zip(cos, sin)]     # each sender knows only its own table
            ratio = torch.zeros(2, R, 3, device=DEV)
            for j in (0, 1):
                back = []
                for l in range(L):
                    x, g = kv[j][l], now["tags"][l, j]; codes, scales = mx_encode(x, F); v, step = mx_decode(codes, scales, F); differs |= (~conversion_ok(x, codes, scales, F)).flatten(1).any(1); back.append(v.to(torch.bfloat16))
                    for r in range(R):
                        u = own[r] if j == 0 else check[1]
                        z, w = score(x[r], g[r], u, roundings=rounds[j]), score(back[-1][r], g[r], check[j], noise=noise_code(x[r], u, step[r], rounds[j]))
                        tag[r] = torch.maximum(tag[r], z.max()); receive[r] = torch.maximum(receive[r], w.max()); tag_all[r] = torch.maximum(tag_all[r], lasting(z).max()); receive_all[r] = torch.maximum(receive_all[r], lasting(w).max())
                    if a.simple: ratio = torch.maximum(ratio, torch.stack((simple(x, 0, j, l), simple(back[-1], 1, j, l))))
                    if not a.other_hardware: continue
                    n = 1 if control else R                                 # without a defect all rows are the same prompt
                    seal = torch.stack([noise_code(x[r], own[r] if j == 0 else check[1], step[r], rounds[j]) for r in range(n)]).cpu()
                    sums = torch.stack([digest_tensor(z) for z in back[-1][:n]]).tolist()
                    y = mx_decode(codes[:n].cpu(), scales[:n].cpu(), F)[0].to(torch.bfloat16); w = score(y, g[:n].cpu(), far_check[j], noise=seal)
                    one, whole = w.flatten(1).amax(1).tolist(), lasting(w).flatten(1).amax(1).tolist()
                    for r in range(n): far_one[r] = max(far_one[r], one[r]); far_all[r] = max(far_all[r], whole[r]); far_digest[r] &= int(digest_tensor(y[r])) == sums[r]
                got.append(torch.stack(back))
            kl = [0.0] * R if control else moved(ref, logp(got, ids)); value = lambda x: [round(min(y, 1e9), 3) for y in x.tolist()]
            for f, d, k, *e in zip(zip([round(min(y, 1e9), 3) for y in far_one], [round(min(y, 1e9), 3) for y in far_all], far_digest), plan, kl, value(now["product"]), now["twice"].tolist(), value(tag), differs.tolist(), value(receive), value(tag_all), value(receive_all)):
                rows.append(d | dict(prompt=s, kl=round(k, 6), damaging=k > max([0.01] + floor)) | dict(zip(("product", "twice", "tag", "compare", "receive", "tag_all", "receive_all"), e)) | (dict(zip(("far", "far_all", "far_digest"), f)) if a.other_hardware else {}))
            if a.simple:
                for r, y, z in zip(rows[-R:], ratio[0].tolist(), ratio[1].tolist()): r["simple"], r["simple_late"] = ([round(min(v, 1e9), 3) for v in q] for q in (y, z))
        print(f"prompt {s}, {time.time() - t0:.0f}s", flush=True)
    commit = ROOT / "COMMIT"; out = dict(commit=commit.read_text().strip() if commit.exists() else None, model=a.model, format="MXINT8", prompt=P, continuation=a.cont, seed=a.seed, skipped=a.skip, hardware=torch.cuda.get_device_name(0) if DEV == "cuda" else "cpu", receiver=cpu_name() if a.other_hardware else None, clean=clean, rows=rows)
    report(rows)
    if a.layers: return
    d = ROOT / "results" / ("other_hardware" if a.other_hardware else "repeat_simple" if a.simple else "repeat"); d.mkdir(parents=True, exist_ok=True); (d / f"{a.model.split('/')[-1]}_{'mi300x' if DEV == 'cuda' else 'cpu'}_p{P}{f'_seed{a.seed}' if a.seed else ''}.json").write_text(json.dumps(out) + "\n", newline="\n"); print("REPEAT_DONE", flush=True)


def report(rows):
    print(f"{'defect':14s}{'all':>5s}{'damaging':>9s} | caught, of the damaging: product, rotate twice, no-tag chain, sender tag, receiver tag, KVWitness, KVWitness and all tokens together")
    for k in ("none",) + KINDS:
        x = [r for r in rows if r["kind"] == k]; y = x if k == "none" else [r for r in x if r["damaging"]]
        see = [(r["product"] > 8, r["twice"], r["product"] > 8 or r["twice"] or r["compare"], r["tag"] > 8, r["receive"] > 12, r["tag"] > 8 or r["compare"] or r["receive"] > 12, r["tag"] > 8 or r["compare"] or r["receive"] > 12 or max(r["tag_all"], r["receive_all"]) > 2) for r in y]
        print(f"{k:14s}{len(x):5d}{len(y):9d} |", *(sum(z) for z in zip(*see)), "| highest scores", *(max((r[n] for r in x), default=0) for n in ("product", "tag", "receive", "tag_all", "receive_all")) if k == "none" else ())


    if a.simple:
        none, bad = [r for r in rows if r["kind"] == "none"], [r for r in rows if r["kind"] != "none" and r["damaging"]]; top = [[max(r[k][i] for r in none) for i in range(3)] for k in ("simple", "simple_late")]
        hit = lambda r: any(x > y for k, t in zip(("simple", "simple_late"), top) for x, y in zip(r[k], t)); tag = lambda r: r["receive"] > 12 or r["receive_all"] > 2
        for k in KINDS + (None,): y = [r for r in bad if k in (None, r["kind"])]; print(f"{k or 'all':14s} damaging {len(y):4d} | simple checks {sum(map(hit, y)):4d}, with the product checksum {sum(hit(r) or r['product'] > 8 for r in y):4d} | tag of the receiver {sum(map(tag, y)):4d}")
        print("limits", top)
    if not a.other_hardware: return
    x, y = [r for r in rows if r["kind"] == "none" and r["lane"] == next(z["lane"] for z in rows if z["prompt"] == r["prompt"])], [r for r in rows if r["kind"] != "none" and r["damaging"]]
    print("receiver on the CPU: damaging", len(y), "caught", sum(r["far"] > 12 or r["far_all"] > 2 for r in y), "| on the GPU", sum(r["receive"] > 12 or r["receive_all"] > 2 for r in y), "| both agree", sum((r["far"] > 12 or r["far_all"] > 2) == (r["receive"] > 12 or r["receive_all"] > 2) for r in y),
          "| digests equal", all(r["far_digest"] for r in rows), "| highest clean", max(r["far"] for r in rows if r["kind"] == "none"), max(r["far_all"] for r in rows if r["kind"] == "none"))


if __name__ == "__main__": main()
