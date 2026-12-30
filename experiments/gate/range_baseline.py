"""Does the tag beat a trivial range check on the same faults? Re-creates the harm trials (same seed) and
adds two baselines that need no tag: max |value| and entry norm against the clean calibration maximum
per layer and K/V (with the same 10% margin)."""
import importlib.util, json, sys
from pathlib import Path
import torch
sp = importlib.util.spec_from_file_location("g", Path(__file__).with_name("01_local_gate.py"))
m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
out = {}
for fmt in m.NBITS:
    g = m.Gate(fmt); h = torch.load(m.OUT / f"harm_{fmt}.pt", map_location=m.DEV); n = len(h["bit"])
    (s, l, j, hd, t), bit, det, live, bad = g.inject(n, "compute", 7)
    assert (bit == h["bit"]).all() and (l == h["layer"]).all() and (det == h["det"]).all()
    f = {"max": lambda v: v.abs().amax(-1), "norm": lambda v: v.double().pow(2).sum(-1).sqrt().float()}
    D = {"tag_norm1": det[:, 0], "tag_step2": det[:, 2]}; fp = {}
    for k, fn in f.items():
        c = fn(g.val); th = c[:m.N_CAL].amax((0, 3, 4)) * 1.1
        fp["range_" + k] = (c[m.N_CAL:] > th[None, :, :, None, None]).float().mean().item()
        D["range_" + k] = ~(fn(bad) <= th[l, j])
    H = live & ((h["kl"] > m.KL_HARM) | h["top"]); b14 = bit == 14
    out[fmt] = dict(harmful=int(H.sum()), harmful_by_bit={int(b): int((H & (bit == b)).sum()) for b in bit[H].unique()},
        K_V=[int((H & (j == 0)).sum()), int((H & (j == 1)).sum())], range_false_positive=fp,
        caught_all={k: int((d & H).sum()) for k, d in D.items()}, not_bit14=int((H & ~b14).sum()),
        caught_not_bit14={k: int((d & H & ~b14).sum()) for k, d in D.items()})
    print(fmt, json.dumps(out[fmt]))
(m.OUT / "range_baseline.json").write_text(json.dumps(out, indent=1))
