"""Go/no-go gate: can an arithmetic tag follow a KV-cache entry from the K/V projection,
through RoPE and number-format conversion, and still separate faults from rounding?

Tag (from the projection INPUT x):   t = u . (W x + b), precomputed as (u W) . x + u . b
Check (from the STORED entry k'):    V: u . v     K: RoPE_pos(u) . k'
RoPE is orthogonal, so RoPE(u) . RoPE(k) = u . k: the tag stays fixed, the check vector rotates.

Detectors compared
  norm1  one tag, residual / ||k'||, calibrated per layer and K/V
  step1  one tag, residual / rounding noise predicted from each stored value's own step size
  step2  as step1 with two tags, whose rotated check vectors are orthogonal in every RoPE pair

On a GPU the whole capture pass runs in native BF16. On a CPU only the K/V projections are BF16 (rounded
from FP32 accumulation) and the rest runs in FP32. The output-damage pass always runs in FP32.
Faults are injected single-bit flips, not a model of real silicon fault rates.
Usage: python gate.py capture <text files...> | detect <fmt> | harm <fmt>
"""
import json, os, sys, time
from pathlib import Path
import torch

DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_default_device(DEV)
MODEL, PROMPT, CONT = os.environ.get("MODEL", "Qwen/Qwen2.5-0.5B"), 256, 24
N_CAL, N_TEST, N_DET, KL_HARM = 16, 16, 40000, 0.01
N_HARM, BATCH = int(os.environ.get("N_HARM", 480)), int(os.environ.get("BATCH", 16))
NEED = PROMPT + CONT
HW = "cpu" if DEV == "cpu" else "mi300x" if "MI300X" in torch.cuda.get_device_name(0) else "cuda"
OUT = Path(__file__).resolve().parents[2] / "results" / "gate" / f"{MODEL.split('/')[-1]}_{HW}"; OUT.mkdir(parents=True, exist_ok=True)
CAP = OUT / "capture.pt"
DET = ("norm1", "step1", "step2")


def minifloat_table(e, m, nan_top):
    bias, vals = 2 ** (e - 1) - 1, []
    for c in range(1 << (1 + e + m)):
        s, ex, ma = c >> (e + m), (c >> m) & ((1 << e) - 1), c & ((1 << m) - 1)
        v = (ma / 2**m) * 2.0 ** (1 - bias) if ex == 0 else (1 + ma / 2**m) * 2.0 ** (ex - bias)
        if nan_top and ex == (1 << e) - 1 and ma == (1 << m) - 1:
            v = float("nan")
        vals.append(-v if s else v)
    return torch.tensor(vals, dtype=torch.float32)


MX = {"MXFP8": (4, 3, True), "MXFP6": (3, 2, False), "MXFP4": (2, 1, False)}
TABLE = {k: minifloat_table(*v) for k, v in MX.items()}
NBITS = {"BF16": 16, "MXFP8": 8, "MXFP6": 6, "MXFP4": 4}


def log2floor(x):
    return torch.frexp(x.abs().clamp_min(1e-37))[1].float() - 1


def mx_encode(x, fmt, block=32):
    """OCP MX style: blocks of 32 share one power-of-two scale."""
    tab = TABLE[fmt]; pos = tab[: len(tab) // 2]; pos = pos[~pos.isnan()]
    b = torch.nan_to_num(x.float(), nan=0.0, posinf=3e38, neginf=-3e38).unflatten(-1, (-1, block))
    sc = (log2floor(b.abs().amax(-1, keepdim=True)) - log2floor(pos.max())).clamp(-126, 127)
    y = (b.abs() / 2.0**sc).clamp(max=pos.max().item())
    hi = torch.searchsorted(pos, y.contiguous()).clamp(1, len(pos) - 1); lo = hi - 1
    code = torch.where((y - pos[lo]) <= (pos[hi] - y), lo, hi)
    return code + (b < 0) * (len(tab) // 2), sc


def mx_decode(code, sc, fmt):
    """-> values, rounding step of each value"""
    e, m, _ = MX[fmt]; y = TABLE[fmt][code]
    step = 2.0 ** (log2floor(torch.nan_to_num(y)).clamp_min(2 - 2 ** (e - 1)) - m)
    return (y * 2.0**sc).flatten(-2), (step * 2.0**sc).flatten(-2)


def flip_bf16(x, bit):
    i = (x.to(torch.bfloat16).view(torch.int16).int() & 0xFFFF) ^ (1 << bit)
    return torch.where(i > 32767, i - 65536, i).to(torch.int16).view(torch.bfloat16)


def rope(k, cos, sin):
    a, b = k.chunk(2, -1)
    return k * cos + torch.cat((-b, a), -1) * sin


def bf16_step(x):
    return 2.0 ** (log2floor(torch.nan_to_num(x.float())) - 7)


def pack(k, fmt):
    """BF16 entry -> stored values and their steps (float32)."""
    return (k.float(), bf16_step(k)) if fmt == "BF16" else mx_decode(*mx_encode(k, fmt), fmt)


def capture(files):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    native = DEV == "cuda"
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16 if native else torch.float32).to(DEV).eval()
    c = model.config; L, H = c.num_hidden_layers, c.num_key_value_heads
    D = c.hidden_size // c.num_attention_heads
    ids = tok("\n".join(Path(f).read_text(encoding="utf-8", errors="ignore") for f in files),
              return_tensors="pt").input_ids[0].to(DEV)
    n = N_CAL + N_TEST; seqs = ids[: NEED * (len(ids) // NEED)].view(-1, NEED)
    assert len(seqs) >= n, f"need {n} sequences, have {len(seqs)}"
    torch.manual_seed(0); seqs = seqs[torch.randperm(len(seqs))[:n]]
    U = torch.ones(2, D); U[1, D // 2:] = -1                  # (1,1) and (1,-1) in every RoPE pair
    raw = torch.empty(n, L, 2, H, PROMPT, D, dtype=torch.bfloat16); tag = torch.empty(n, L, 2, H, PROMPT, 2)
    cur = [0]
    def hook(l, j, W, b):
        UW = torch.einsum("ud,hdi->hui", U, W.view(H, D, -1)); Ub = b.view(H, D) @ U.T
        def f(_m, inp, _out):
            x = inp[0].to(torch.bfloat16).float(); y = _out if native else (x @ W.T + b).to(torch.bfloat16)
            raw[cur[0], l, j] = y[0].view(PROMPT, H, D).transpose(0, 1)
            tag[cur[0], l, j] = torch.einsum("ti,hui->htu", x[0], UW) + Ub[:, None]
            return _out if native else y.float()
        return f
    for l, layer in enumerate(model.model.layers):
        for j, p in enumerate((layer.self_attn.k_proj, layer.self_attn.v_proj)):
            W = p.weight.data.to(torch.bfloat16).float()
            b = p.bias.data.to(torch.bfloat16).float() if p.bias is not None else torch.zeros(len(W))
            p.register_forward_hook(hook(l, j, W, b))
    cos, sin = model.model.rotary_emb(torch.zeros(1, 1), torch.arange(PROMPT)[None])
    with torch.no_grad():
        for s in range(n):
            cur[0] = s; model(seqs[s][None, :PROMPT], use_cache=False)
    torch.save(dict(raw=raw, tag=tag, seqs=seqs, cos=cos[0].float(), sin=sin[0].float(), U=U), CAP)
    print("captured", tuple(raw.shape))


class Gate:
    def __init__(self, fmt):
        d = torch.load(CAP, map_location=DEV); self.fmt = fmt
        self.raw, self.tag, self.seqs, self.cos, self.sin, U = (d[k] for k in ("raw", "tag", "seqs", "cos", "sin", "U"))
        self.n, self.L, _, self.H, _, self.D = self.raw.shape
        wk = torch.stack([rope(u.expand(PROMPT, -1), self.cos, self.sin) for u in U], 1)
        self.w = torch.stack((wk, U.expand(PROMPT, -1, -1)))                # [K/V, T, tag, D]
        self.val = torch.empty(self.raw.shape); self.step = torch.empty(self.raw.shape)
        for j in (0, 1):
            k = self.raw[:, :, j].float()
            if j == 0: k = rope(k, self.cos, self.sin)
            self.val[:, :, j], self.step[:, :, j] = pack(k.to(torch.bfloat16), fmt)
        sc = torch.stack([self.score(self.val[:, :, j], self.step[:, :, j], self.w[j], self.tag[:, :, j])
                          for j in (0, 1)], 2)                              # [n, L, 2, H, T, det]
        cal, tst = sc[:N_CAL], sc[N_CAL:]
        self.thr = cal.amax((0, 3, 4)) * 1.1                                # per layer, K/V
        self.thr[..., 1:] = cal[..., 1:].amax((0, 1, 2, 3, 4)) * 1.1        # one global limit
        self.fpr = (tst > self.thr[None, :, :, None, None]).float().mean((0, 1, 2, 3, 4))
        self.clean_checks = tst[..., 0].numel()

    @staticmethod
    def score(v, st, w, tag):
        v = v.double(); w = w.double()
        r = (torch.einsum("...d,...ud->...u", v, w) - tag).abs()
        noise = lambda a: (torch.einsum("...d,...ud->...u", a.double() ** 2, w**2) / 12).sqrt()
        z = r / (noise(st) ** 2 + 2 * noise(bf16_step(v)) ** 2).sqrt().clamp_min(1e-30)
        s = torch.stack((r[..., 0] / v.pow(2).sum(-1).sqrt().clamp_min(1e-30), z[..., 0], z.amax(-1)), -1)
        return torch.where(v.isfinite().all(-1, keepdim=True), s, torch.inf).float()

    def inject(self, n, where, seed):
        torch.manual_seed(seed); fmt = self.fmt; R = lambda k: torch.randint(k, (n,))
        s, l, j, h, t, d = N_CAL + R(N_TEST), R(self.L), R(2), R(self.H), R(PROMPT), R(self.D)
        rows = torch.arange(n); isk = (j == 0)[:, None]; v = self.raw[s, l, j, h, t].clone(); bit = R(16)
        if where == "compute": v[rows, d] = flip_bf16(v[rows, d], bit)
        k = torch.where(isk, rope(v.float(), self.cos[t], self.sin[t]), v.float()).to(torch.bfloat16)
        if where == "compute" or fmt == "BF16":
            if where != "compute": k[rows, d] = flip_bf16(k[rows, d], bit)
            bad, st = pack(k, fmt)
        else:
            code, sc = mx_encode(k, fmt)
            if where == "element":
                bit = R(NBITS[fmt]); code[rows, d // 32, d % 32] ^= 1 << bit
            else:
                bit = R(8); e = (sc[rows, d // 32, 0].long() + 127) ^ (1 << bit)
                sc[rows, d // 32, 0] = torch.where(e == 255, torch.nan, (e - 127).float())
            bad, st = mx_decode(code, sc, fmt)
        det = self.score(bad, st, self.w[j, t], self.tag[s, l, j, h, t]) > self.thr[l, j]
        live = ~(bad == self.val[s, l, j, h, t]).all(-1)
        return (s, l, j, h, t), bit, det, live, bad


def save(name, r):
    (OUT / name).write_text(json.dumps(r, indent=1)); print(name, json.dumps(r))


def detect(fmt):
    g = Gate(fmt); r = dict(clean_checks=g.clean_checks, false_positive_rate=dict(zip(DET, g.fpr.tolist())),
                            step_limits=g.thr[0, 0, 1:].tolist())
    for i, where in enumerate(("compute", "element") + (() if fmt == "BF16" else ("scale",))):
        _, bit, det, live, _ = g.inject(N_DET, where, 100 + i)
        r[where] = dict(masked=round(1 - live.float().mean().item(), 4),
                        detected={k: round(det[live, a].float().mean().item(), 4) for a, k in enumerate(DET)},
                        step2_by_bit={int(b): round(det[live & (bit == b), 2].float().mean().item(), 3)
                                      for b in bit[live].unique()})
    save(f"detect_{fmt}.json", r)


def harm(fmt):
    from transformers import AutoModelForCausalLM, DynamicCache
    t0 = time.time(); g = Gate(fmt); model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(DEV).eval()
    def run(kv, q):
        c = DynamicCache()
        for l in range(g.L): c.update(kv[:, l, 0], kv[:, l, 1], l)
        return model(q[PROMPT:][None].expand(len(kv), -1), past_key_values=c,
                     position_ids=torch.arange(PROMPT, NEED)[None].expand(len(kv), -1)).logits.log_softmax(-1)
    (s, l, j, h, t), bit, det, live, bad = g.inject(N_HARM, "compute", 7)
    kl = torch.zeros(N_HARM); top = torch.zeros(N_HARM, dtype=torch.bool); ctl_kl, ctl_top = 0.0, 0
    def damage(ref, lp):
        return (torch.nan_to_num((ref.exp() * (ref - lp)).sum(-1), nan=1e3, posinf=1e3).amax(-1),
                (lp.argmax(-1) != ref.argmax(-1)).any(-1))
    with torch.no_grad():
        for q in s[live].unique():
            for p in ((s == q) & live).nonzero()[:, 0].split(BATCH):
                kv = g.val[q][None].repeat(len(p) + 2, 1, 1, 1, 1, 1)       # first and last rows stay clean
                kv[torch.arange(len(p)) + 1, l[p], j[p], h[p], t[p]] = bad[p]
                lp = run(kv, g.seqs[q]); dk, dt = damage(lp[:1], lp[1:])
                kl[p], top[p] = dk[:-1], dt[:-1]
                ctl_kl = max(ctl_kl, dk[-1].item()); ctl_top += int(dt[-1])
    torch.save({k: v.cpu() for k, v in dict(seq=s, layer=l, kv=j, head=h, token=t, bit=bit, det=det, live=live,
                                            kl=kl, top=top).items()}, OUT / f"harm_{fmt}.pt")
    bad_out = live & ((kl > KL_HARM) | top); rate = lambda m, a: round(det[m, a].float().mean().item(), 4) if m.any() else None
    r = dict(trials=N_HARM, live=int(live.sum()), harmful=int(bad_out.sum()), top1_changed=int((top & live).sum()),
             control_max_kl=ctl_kl, control_top1_changed=ctl_top)
    for a, k in enumerate(DET):
        miss = live & ~det[:, a]
        r[k] = dict(detected_harmful=rate(bad_out, a), detected_top1_changed=rate(top & live, a),
                    detected_harmless=rate(live & ~bad_out, a), missed_harmful=int((miss & bad_out).sum()),
                    worst_missed_kl=round(kl[miss].max().item(), 4) if miss.any() else None)
    r["seconds"] = round(time.time() - t0); save(f"harm_{fmt}.json", r)


if __name__ == "__main__":
    capture(sys.argv[2:]) if sys.argv[1] == "capture" else {"detect": detect, "harm": harm}[sys.argv[1]](sys.argv[2])
