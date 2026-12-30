"""Tag vs range check on structured faults. One event hits 32 consecutive tokens of one head in one layer.
Patterns follow the qualitative findings of arXiv 2605.04213 (nullification, multi-bit flips weighted toward
low-order bits, periodic lanes); exact rates and spans here are our assumptions. 'stale' is another request's
data in the same slot, as in the KV overwrite race fixed in SGLang PR 46373.
An event is caught if any of its 32 entries is flagged. Limits come from clean calibration data only."""
import importlib.util, json, sys, time
from pathlib import Path
import torch
sp = importlib.util.spec_from_file_location("g", Path(__file__).with_name("01_local_gate.py"))
m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
from transformers import AutoModelForCausalLM, DynamicCache
N, SPAN, B = 620, 32, 62
PAT = ("zero_lane", "zero_block", "multibit_lane", "one_bit", "stale")
model = AutoModelForCausalLM.from_pretrained(m.MODEL, dtype=torch.float32).to(m.DEV).eval()
out = {}

def corrupt(v, other, pat):                                                # v [N, SPAN, D] BF16, raw projection output
    n, T, D = v.shape; v = v.clone(); lane = torch.arange(D)
    if pat == "stale": return other.clone()
    if pat == "zero_lane": return v * ((lane % 32)[None] != torch.randint(32, (n, 1)))[:, None]
    if pat == "zero_block": return v * ((lane // 32)[None] != torch.randint(D // 32, (n, 1)))[:, None]
    if pat == "one_bit":
        r = torch.arange(n); t, d = torch.randint(T, (n,)), torch.randint(D, (n,))
        v[r, t, d] = m.flip_bf16(v[r, t, d], torch.randint(16, (n,))); return v
    hit = ((lane % 8)[None] == torch.randint(8, (n, 1)))[:, None].expand(n, T, D)   # period 8
    w = torch.arange(16, 0, -1).float()                                    # P(bit) falls from LSB to MSB
    k = 2 + torch.randint(5, (1,)).item()
    bits = torch.multinomial(w.expand(n * T * D, -1), k).view(n, T, D, k)
    i = v.view(torch.int16).int() & 0xFFFF
    i = i ^ (1 << bits).sum(-1).int()
    f = torch.where(i > 32767, i - 65536, i).to(torch.int16).view(torch.bfloat16)
    return torch.where(hit, f, v)

def run(g, kv, q):
    c = DynamicCache()
    for l in range(g.L): c.update(kv[:, l, 0], kv[:, l, 1], l)
    return model(q[m.PROMPT:][None].expand(len(kv), -1), past_key_values=c,
                 position_ids=torch.arange(m.PROMPT, m.NEED)[None].expand(len(kv), -1)).logits.log_softmax(-1)

with torch.no_grad():
    for fmt in ("BF16", "MXFP8", "MXFP4"):
        g = m.Gate(fmt); amax = g.val.abs().amax(-1); lim = amax[:m.N_CAL].amax((0, 3, 4)) * 1.1
        for pi, pat in enumerate(PAT):
            torch.manual_seed(50 + pi); R = lambda k: torch.randint(k, (N,))
            s = m.N_CAL + R(m.N_TEST); l, j, h, t0 = R(g.L), R(2), R(g.H), R(m.PROMPT - SPAN)
            t = t0[:, None] + torch.arange(SPAN); X = lambda a: a[:, None]
            v = g.raw[X(s), X(l), X(j), X(h), t]; o = m.N_CAL + (s - m.N_CAL + 1 + R(m.N_TEST - 1)) % m.N_TEST
            bad = corrupt(v, g.raw[X(o), X(l), X(j), X(h), t], pat).to(torch.bfloat16)
            k = torch.where((j == 0)[:, None, None], m.rope(bad.float(), g.cos[t], g.sin[t]), bad.float()).to(torch.bfloat16)
            bad, st = m.pack(k, fmt)
            sc = g.score(bad, st, g.w[X(j), t], g.tag[X(s), X(l), X(j), X(h), t])
            det = (sc > g.thr[l, j][:, None]).any(1); rng = (~(bad.abs().amax(-1) <= lim[l, j][:, None])).any(1)
            live = ~(bad == g.val[X(s), X(l), X(j), X(h), t]).all(-1).all(-1)
            kl = torch.zeros(N); top = torch.zeros(N, dtype=torch.bool)
            for q in s.unique():
                for p in (s == q).nonzero()[:, 0].split(B):
                    kv = g.val[q][None].repeat(len(p) + 1, 1, 1, 1, 1, 1)
                    kv[X(torch.arange(len(p)) + 1), X(l[p]), X(j[p]), X(h[p]), t[p]] = bad[p]
                    lp = run(g, kv, g.seqs[q]); ref = lp[:1]; lp = lp[1:]
                    kl[p] = torch.nan_to_num((ref.exp() * (ref - lp)).sum(-1), nan=1e3, posinf=1e3).amax(-1)
                    top[p] = (lp.argmax(-1) != ref.argmax(-1)).any(-1)
            H = live & ((kl > m.KL_HARM) | top); f = lambda d, k_: round(d[k_].float().mean().item(), 3) if k_.any() else None
            r = dict(live=int(live.sum()), harmful=int(H.sum()),
                     harmful_caught=dict(tag=f(det[:, 0], H), tag2=f(det[:, 2], H), range=f(rng, H)),
                     all_caught=dict(tag=f(det[:, 0], live), tag2=f(det[:, 2], live), range=f(rng, live)))
            out[f"{fmt}/{pat}"] = r; print(fmt, pat, json.dumps(r), flush=True)
            (m.OUT / "structured.json").write_text(json.dumps(out, indent=1))
print("ALLDONE")
