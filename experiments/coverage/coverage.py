"""Which stage of the handoff catches which fault?

Faults are injected in the projection output (compute stage) or inside the format converter (convert stage).
One event hits 32 consecutive tokens of one head in one layer, except one_bit, which hits a single value.
Each event is judged by: the sender's BF16 tag check, the sender's comparison of the conversion with the
original, both together (the handoff), the receiver's tag check on the converted data alone, and a range
check on the converted values. A digest taken after conversion, as serving systems do
for transfers today, covers neither stage, because the faulty bytes are the ones it seals.

A fault is harmful if it changes any top-1 token or gives KL > 0.01 over the following tokens, compared with
a fault-free run in the same number format. Limits come from calibration sequences only.

Usage: python coverage.py --model M [--prompt 1024] [--trials 1000] [--format MXFP8]
"""
import argparse, json, sys, time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from kvwitness import FORMATS, TagMaker, conversion_ok, mx_decode, mx_encode, rope_check_vectors, score, tag_vectors  # noqa: E402
from kvwitness.formats import flip_bf16  # noqa: E402
from kvwitness.tag import apply_rope  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-7B")
ap.add_argument("--prompt", type=int, default=1024)
ap.add_argument("--cont", type=int, default=24)
ap.add_argument("--seqs", type=int, default=16, help="sequences for calibration, and again for testing")
ap.add_argument("--trials", type=int, default=1000)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--format", default="MXFP8", choices=list(FORMATS))
ap.add_argument("--limits", type=float, nargs=2, metavar=("BF16", "MX"), help="fixed alarm limits instead of calibrated ones")
ap.add_argument("--seed", type=int, default=0, help="changes the sequence split and every injected fault")
ap.add_argument("--stage", choices=["compute", "convert"], help="inject only this kind of fault")
a = ap.parse_args()
DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_default_device(DEV)
F, P, N, SPAN, KL = FORMATS[a.format], a.prompt, a.trials, 32, 0.01
COMPUTE = ("one_bit", "zero_lane", "zero_block", "stale")
CONVERT = ("scale_off", "scale_stale", "codes_zeroed", "blocks_swapped", "stuck_bit")


def load(dtype):
    return AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype).to(DEV).eval()


def capture():
    tok = AutoTokenizer.from_pretrained(a.model)
    ids = tok((ROOT / "data" / "corpus.txt").read_text(encoding="utf-8", errors="ignore"), return_tensors="pt").input_ids[0]
    need, n = P + a.cont, 2 * a.seqs
    seqs = ids[: need * (len(ids) // need)].view(-1, need)
    if len(seqs) < n: sys.exit(f"need {n} sequences of {need} tokens, have {len(seqs)}")
    torch.manual_seed(a.seed); seqs = seqs.to(DEV)[torch.randperm(len(seqs))[:n]]
    model = load(torch.bfloat16); c = model.config
    L, H = c.num_hidden_layers, c.num_key_value_heads; D = c.hidden_size // c.num_attention_heads
    raw = torch.empty(n, L, 2, H, P, D, dtype=torch.bfloat16); tags = torch.empty(n, L, 2, H, P, 2); cur = [0]
    for l, layer in enumerate(model.model.layers):
        for j, p in enumerate((layer.self_attn.k_proj, layer.self_attn.v_proj)):
            def hook(_m, inp, out, l=l, j=j, make=TagMaker(p.weight, p.bias, H)):
                raw[cur[0], l, j] = out[0].view(P, H, D).transpose(0, 1); tags[cur[0], l, j] = make(inp[0])[0]
            p.register_forward_hook(hook)
    for s in range(n):
        cur[0] = s; model(seqs[s][None, :P], use_cache=False, logits_to_keep=1)
    cos, sin = model.model.rotary_emb(torch.zeros(1, 1), torch.arange(P)[None])
    return seqs, raw, tags, cos[0].float(), sin[0].float()


def compute_fault(raw, other, pat):                                        # [N, SPAN, D] BF16
    n, T, D = raw.shape; lane = torch.arange(D)[None]
    if pat == "stale": return other
    if pat == "zero_lane": return raw * ((lane % 32) != torch.randint(32, (n, 1)))[:, None]
    if pat == "zero_block": return raw * ((lane // 32) != torch.randint(D // 32, (n, 1)))[:, None]
    v, r = raw.clone(), torch.arange(n); t, d = torch.randint(T, (n,)), torch.randint(D, (n,))
    v[r, t, d] = flip_bf16(v[r, t, d], torch.randint(16, (n,))); return v


def convert_fault(codes, scales, pat):                                     # [N, SPAN, D], [N, SPAN, D/32]
    n, T, D = codes.shape; nb = D // 32; b = torch.randint(nb, (n,)); r = torch.arange(n)
    codes, scales = codes.clone(), scales.clone(); block = codes.unflatten(-1, (nb, 32))
    if pat == "scale_off":                                                 # shared exponent wrong by 1 to 3
        d = torch.randint(1, 4, (n,)) * (2 * torch.randint(2, (n,)) - 1)
        scales[r, :, b] = (scales[r, :, b].int() + d[:, None]).clamp(0, 254).to(torch.uint8)
    elif pat == "scale_stale":                                             # exponent of the previous token's block
        scales[r, :, b] = scales[r, :, b].roll(1, 1)
    elif pat == "codes_zeroed": block[r, :, b] = 0
    elif pat == "blocks_swapped":
        o = (b + 1) % nb; x = block[r, :, b].clone(); block[r, :, b] = block[r, :, o]; block[r, :, o] = x
    else:                                                                  # one output bit stuck at 1 in one lane
        lane = torch.randint(32, (n,)); bit = 1 << torch.randint(F.bits, (n,))
        hit = (torch.arange(D)[None] % 32) == lane[:, None]
        codes = torch.where(hit[:, None], codes | bit[:, None, None].to(torch.uint8), codes)
    return codes, scales


@torch.no_grad()
def main():
    t0 = time.time(); seqs, raw, tags, cos, sin = capture(); n, L, _, H, _, D = raw.shape
    if DEV == "cuda": torch.cuda.empty_cache()
    entry = raw.clone(); entry[:, :, 0] = apply_rope(raw[:, :, 0].float(), cos, sin).to(torch.bfloat16)
    w = torch.stack((rope_check_vectors(cos, sin), tag_vectors(D).expand(P, -1, -1)))    # [K/V, T, 2, D]
    conv_bad = 0; clean = torch.empty(entry.shape); sb = torch.empty(entry.shape[:-1]); sm = torch.empty(entry.shape[:-1])
    for s in range(n):
        cs = mx_encode(entry[s], F); v, st = mx_decode(*cs, F); clean[s] = v; conv_bad += int((~conversion_ok(entry[s], *cs, F)).sum())
        for j in (0, 1):
            sb[s, :, j] = score(entry[s, :, j], tags[s, :, j], w[j]); sm[s, :, j] = score(v[:, j], tags[s, :, j], w[j], st[:, j])
    c = a.seqs; lb, lm = sb[:c].max() * 1.1, sm[:c].max() * 1.1; amax = clean.abs().amax(-1)
    if a.limits: lb, lm = torch.tensor(a.limits)
    lr = amax[:c].amax((0, 3, 4)) * 1.1
    commit = ROOT / "COMMIT"
    out = dict(commit=commit.read_text().strip() if commit.exists() else None, model=a.model, format=a.format, device=torch.cuda.get_device_name(0) if DEV == "cuda" else "cpu",
               seed=a.seed, prompt=P, continuation=a.cont, trials=N, limits=dict(BF16=lb.item(), MX=lm.item()), limits_from="fixed" if a.limits else "calibration",
               clean_checks=sb[c:].numel(), false_alarms=dict(tag_bf16=int((sb[c:] > lb).sum()), receiver_tag=int((sm[c:] > lm).sum()), conversion=conv_bad,
                                                             range=int((amax[c:] > lr[None, :, :, None, None]).sum())), faults={})
    print(json.dumps({k: v for k, v in out.items() if k != "faults"}), f"{time.time() - t0:.0f}s", flush=True)
    model = load(torch.float32); X = lambda x: x[:, None]
    def run(kv, q):
        cache = DynamicCache()
        for l in range(L): cache.update(kv[:, l, 0], kv[:, l, 1], l)
        return model(q[P:][None].expand(len(kv), -1), past_key_values=cache,
                     position_ids=torch.arange(P, P + a.cont)[None].expand(len(kv), -1)).logits.log_softmax(-1)
    d = ROOT / "results" / "coverage"; d.mkdir(parents=True, exist_ok=True)
    hw = "cpu" if DEV == "cpu" else "mi300x" if "MI300X" in out["device"] else "cuda"
    path = d / f"{a.model.split('/')[-1]}_{hw}_{a.format}_p{P}{'_fixed' if a.limits else ''}{f'_{a.stage}' if a.stage else ''}{f'_seed{a.seed}' if a.seed else ''}.json"
    for pi, pat in enumerate(COMPUTE + CONVERT):
        if a.stage and (pat in COMPUTE) != (a.stage == "compute"): continue
        t0 = time.time(); torch.manual_seed(100 + pi + 1000 * a.seed); R = lambda k: torch.randint(k, (N,))
        s, l, j, h = c + R(c), R(L), R(2), R(H); t = X(R(P - SPAN + 1)) + torch.arange(SPAN)
        o = c + (s - c + 1 + R(c - 1)) % c; at = (X(s), X(l), X(j), X(h), t); isk = (j == 0)[:, None, None]
        e = entry[at]
        if pat in COMPUTE:
            y = compute_fault(raw[at], raw[(X(o),) + at[1:]], pat)
            e = torch.where(isk, apply_rope(y.float(), cos[t], sin[t]).to(torch.bfloat16), y)
        enc = mx_encode(e, F)
        if pat in CONVERT: enc = convert_fault(*enc, pat)
        bad, st = mx_decode(*enc, F); g = tags[at]; cw = w[X(j), t]          # [N, SPAN, 2, D]
        flat = lambda x: x.flatten(0, 1)
        sc = lambda v, step=None: score(flat(v)[None], flat(g)[None], flat(cw), None if step is None else flat(step)[None])[0].view(N, SPAN)
        peak = sc(e).amax(1)                                               # each trial's highest BF16 score
        det = dict(tag_bf16=peak > lb, conversion=(~conversion_ok(e, *enc, F)).flatten(1).any(1))
        det["handoff"] = det["tag_bf16"] | det["conversion"]; det["receiver_tag"] = (sc(bad, st) > lm).any(1)
        det["range"] = (~(bad.abs().amax(-1) <= lr[l, j][:, None])).any(1)
        live = ~(bad == clean[at]).all(-1).all(-1); kl = torch.zeros(N); top = torch.zeros(N, dtype=torch.bool); ctl = 0.0
        for q in s.unique():
            for p in ((s == q) & live).nonzero()[:, 0].split(a.batch):
                kv = clean[q][None].repeat(len(p) + 2, 1, 1, 1, 1, 1)       # first and last rows stay clean
                kv[X(torch.arange(len(p)) + 1), X(l[p]), X(j[p]), X(h[p]), t[p]] = bad[p]
                lp = run(kv, seqs[q]); ref = lp[:1]; dk = torch.nan_to_num((ref.exp() * (ref - lp)).sum(-1), nan=1e3, posinf=1e3).amax(-1)
                kl[p], top[p] = dk[1:-1], (lp.argmax(-1) != ref.argmax(-1)).any(-1)[1:-1]; ctl = max(ctl, dk[-1].item())
        bad_out = live & ((kl > KL) | top)
        frac = lambda m: {k: round(x[m].float().mean().item(), 4) if m.any() else None for k, x in det.items()}
        r = dict(stage="compute" if pat in COMPUTE else "convert", live=int(live.sum()), harmful=int(bad_out.sum()),
                 harmful_caught=frac(bad_out), harmless_flagged=frac(live & ~bad_out),
                 harmful_missed_by_handoff=int((bad_out & ~det["handoff"]).sum()), control_max_kl=ctl, seconds=round(time.time() - t0))
        out["faults"][pat] = r; print(pat, json.dumps(r), flush=True)
        if pat in COMPUTE:                                                  # for detection at any other limit
            r["harmful_scores"] = [[round(x, 2) if x < 1e6 else 1e6, round(y, 5)] for x, y in zip(peak[bad_out].tolist(), kl[bad_out].tolist())]
        path.write_text(json.dumps(out, indent=1) + "\n", newline="\n")
    print("COVERAGE_DONE")


main()
