"""The simple checks (range, zero count, norm) at the receiver, on the conversion faults of an earlier run of chain.py.

chain.py runs these checks in the sender, before the conversion, where they cannot see a conversion fault. For a fair comparison they
get a second place here, on the converted entry, again with ranges from 20 other prompts and the tightest limits that raise no alarm
on any clean prompt of the test. Conversion faults strike after the prefill, so one clean prefill per prompt is enough. The replay is
checked against the file: the sender's values of the simple checks and the result of the comparison must be the same.

Usage: python receiver_simple.py --model M --rescore results/chain/M_mi300x_MXINT8_p1024.json [--groups 6]
"""
import json, random, sys, time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import chain as C  # noqa: E402  (reads the arguments)

a, F, P, R, DEV = C.a, C.F, C.P, C.R, C.DEV
LATE = [(r, s, k) for r, (s, k) in enumerate(C.ROWS) if s in ("encode", "decode")]


@torch.no_grad()
def main():
    before = json.load(open(a.rescore)); assert (before["model"], before["format"], before["prompt"], before["seed"], before["rows_per_batch"]) == (a.model, a.format, P, a.seed, R)
    model = C.AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to(DEV).eval(); c = model.config
    L, H = c.num_hidden_layers, c.num_key_value_heads; D = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads

    def prefill(ids, n):
        k = model(ids[None, :P].expand(n, -1), use_cache=True, logits_to_keep=1).past_key_values
        return [torch.stack([getattr(y, m)[:1] for y in k.layers]) for m in ("keys", "values")]

    parts = (lambda x: x.float().abs().amax(-1), lambda x: (x == 0).sum(-1).float(), lambda x: x.float().norm(dim=-1))
    each = lambda kv: [[C.layerwise(f, x) for f in parts] for x in kv]                             # per head and token [L, B, H, P]
    trip = lambda kv: [C.layerwise(C.got_clean, x) for x in kv]

    def ranges(sets):
        m = [[torch.stack([s[j][i] for s in sets]) for i in range(3)] for j in (0, 1)]
        return [(m[j][0].amax((0, 2, 4), keepdim=True)[0], m[j][2].amax((0, 2, 4), keepdim=True)[0], m[j][2].amin((0, 2, 4), keepdim=True)[0]) for j in (0, 1)]

    def simple(kv, lim):
        w = lambda x: x.nan_to_num(nan=1e9, posinf=1e9).amax((0, 2, 3)); out = []
        for (pk, z, n), (hp, hn, ln) in zip(each(kv), lim): out.append(torch.stack((w(pk / hp), w(z), torch.maximum(w(n / hn), w(ln / n.clamp_min(1e-9))))))
        return [[round(min(y, 1e9), 3) for y in x] for x in torch.maximum(*out).T.tolist()]

    data = C.prompts(); test, calibration = data[: a.prompts], data[-20:]
    normal = [prefill(ids, 1) for _, ids in calibration]; sender = ranges([each(x) for x in normal]); receiver = ranges([each(trip(x)) for x in normal]); del normal
    G = len(before["rows"]) // len(before["clean"]) // R; old = [x[:, 0] for x in prefill(calibration[0][1], R)]; rows, clean_rows, t0 = [], [], time.time(); n = G * len(LATE)
    for s, (_, ids) in enumerate(test):
        clean = prefill(ids, R); kv = [x.expand(-1, n, -1, -1, -1) for x in clean]; got = []; plan = [[], []]; info = []; compared = torch.zeros(n, dtype=torch.bool, device=DEV)
        for g in range(G):
            for r, site, kind in LATE:                                       # the same draws, in the same order, as in chain.py
                rng = random.Random(f"{a.seed}-{s}-{g}-{r}"); f = C.draw(rng, D, 0) | dict(values=kind, convert=kind, span=rng.choice((1, 4, 32))); f["row"] %= f["span"]
                l, j, h, t = rng.randrange(L), rng.randrange(2), rng.randrange(H), rng.randrange(P - 32 + 1); plan[j].append((site, len(info), l, h, slice(t, t + f["span"]), f))
                info.append((s, g, r, site, kind, l, j))
        for j in (0, 1):
            codes, scales = (x.clone() for x in C.layerwise(lambda x: C.mx_encode(x, F), clean[j])); codes, scales = (x.expand(-1, n, *x.shape[2:]).clone() for x in (codes, scales))
            for site, i, l, h, w, f in plan[j]:
                if site == "encode":
                    x, y = codes[l, i, h, w], scales[l, i, h, w]
                    if f["convert"] == "scale_bit": y[:, f["block"]] ^= 1 << f["code_bit"]
                    else: C.corrupt_conversion(x, y, f)
            compared |= C.layerwise(lambda x, q, y: (~C.conversion_ok(x, q, y, F)).any(-1).any(-1).any(-1), kv[j], codes, scales).any(0)
            v = C.layerwise(lambda q, y: C.mx_decode(q, y, F)[0].to(torch.bfloat16), codes, scales)
            for site, i, l, h, w, f in plan[j]:
                if site == "decode":
                    if f["values"] == "scale_bit":
                        y = scales[l, i, h, w].clone(); y[:, f["block"]] ^= 1 << f["code_bit"]; v[l, i, h, w] = C.mx_decode(codes[l, i, h, w], y, F)[0].to(torch.bfloat16)
                    else: v[l, i, h, w] = C.corrupt_values(v[l, i, h, w], C.got_clean(old[j][l, h, w]), f)
            got.append(v)
        old = [x[:, 0].clone() for x in clean]; mine = simple(clean, sender)[0]; clean_rows.append(simple(trip(clean), receiver)[0])
        for (s_, g, r, site, kind, l, j), x, y in zip(info, simple(got, receiver), compared.tolist()):
            was = dict(zip(before["columns"], before["rows"][(s_ * G + g) * R + r]))
            assert (was["prompt"], was["site"], was["kind"], was["layer"], was["kv"], was["compare"]) == (s_, site, kind, l, j, y) and was["simple"] == mine, (was, mine, y)
            rows.append([(s_ * G + g) * R + r, x])
        if s % 20 == 0: print(f"prompt {s}, {time.time() - t0:.0f}s", flush=True)
    out = Path(C.ROOT) / "results" / "chain_receiver"; out.mkdir(parents=True, exist_ok=True)
    (out / Path(a.rescore).name).write_text(json.dumps(dict(commit=C.COMMIT, faults_from=before["commit"], model=a.model, format=a.format, clean=clean_rows, rows=rows)))
    limit = [max(x[i] for x in clean_rows) for i in range(3)]; print("RECEIVER_DONE", len(rows), "limits", limit, "caught", sum(any(p > q for p, q in zip(x, limit)) for _, x in rows))


if __name__ == "__main__": main()
