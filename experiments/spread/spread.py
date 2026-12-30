"""Projection faults that spread: what happens when the rest of the prefill also runs on the wrong values?

experiments/coverage changes one stored cache entry after a clean prefill. In a real prefill the same fault also feeds the
attention of its own layer and every later layer, so many other entries change as well. Here the fault is injected while the
prefill runs, the whole cache is converted to MXFP8 and handed over, and harm is measured with the same definition as in
experiments/coverage (float32 decoding of a fixed text, 24 tokens, top-1 change or KL above 0.01).

Prefill runs in BF16, where any change, however small, makes later roundings fall differently. Three controls show how much
harm that alone appears to do:
    twin    the clean prompt again, in the same batch           (checks the harness; must be 0)
    batch   the clean prompt again, in a batch of its own       (no fault at all, only another valid order of operations)
    ulp     the lowest bit of one projection output flipped     (a change no larger than one rounding step)
"""
import argparse, json, random, statistics, sys, time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments" / "demo")]
from handoff_demo import VALUES, corrupt_values, draw  # noqa: E402
from kvwitness import FORMATS, TagMaker, mx_decode, mx_encode, rope_check_vectors, score, tag_vectors  # noqa: E402

DEV, F, SPAN, KL, LIMIT = "cuda" if torch.cuda.is_available() else "cpu", FORMATS["MXFP8"], 32, 0.01, 8.0
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-7B"); ap.add_argument("--prompt", type=int, default=1024); ap.add_argument("--cont", type=int, default=24)
ap.add_argument("--groups", type=int, default=250); ap.add_argument("--seqs", type=int, default=50); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args(); P = a.prompt
ROWS = ["ref", "twin", "ulp", "ulp"] + list(VALUES) * 2                      # one batch


@torch.no_grad()
def main():
    ids = AutoTokenizer.from_pretrained(a.model)((ROOT / "data" / "corpus.txt").read_text(encoding="utf-8", errors="ignore"), return_tensors="pt").input_ids[0]
    need = P + a.cont; seqs = ids[: need * (len(ids) // need)].view(-1, need); torch.manual_seed(a.seed); seqs = seqs[torch.randperm(len(seqs))[:a.seqs]].to(DEV)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to(DEV).eval(); c = model.config
    L, H = c.num_hidden_layers, c.num_key_value_heads; D = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    cos, sin = model.model.rotary_emb(torch.zeros(1, 1, device=DEV), torch.arange(P, device=DEV)[None]); check = (rope_check_vectors(cos[0], sin[0]), tag_vectors(D, DEV))
    now = dict(plan={}, tags=None, raw=None)
    for l, layer in enumerate(model.model.layers):
        for j, p in enumerate((layer.self_attn.k_proj, layer.self_attn.v_proj)):
            def hook(_m, inp, out, l=l, j=j, make=TagMaker(p.weight, p.bias, H)):
                if now["raw"] is not None: now["raw"][l, j] = out[0]
                if now["tags"] is not None: now["tags"][l, j] = make(inp[0])
                hits = now["plan"].get((l, j))
                if hits:
                    out = out.clone()
                    for r, h, t, what, donor in hits:
                        s = slice(t, t + SPAN), slice(h * D, (h + 1) * D)
                        if what == "ulp": out[r, t, h * D].view(torch.int16).bitwise_xor_(1)
                        else: out[(r,) + s] = corrupt_values(out[(r,) + s], donor[(l, j) + s] if donor is not None else None, what)
                    return out
            p.register_forward_hook(hook)

    def prefill(x):
        k = model(x, use_cache=True, logits_to_keep=1).past_key_values
        return [torch.stack([getattr(y, n) for y in k.layers]) for n in ("keys", "values")]          # [L, B, H, P, D]

    raws = []
    for s in range(a.seqs):
        now["raw"] = torch.empty(L, 2, P, H * D, dtype=torch.bfloat16, device=DEV); prefill(seqs[s:s + 1, :P]); raws.append(now["raw"])
    now["raw"] = None; exact = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).to(DEV).eval()

    def logp(kv, q):
        k = DynamicCache()
        for l in range(L): k.update(*(mx_decode(*mx_encode(x[l], F), F)[0].float() for x in kv), l)
        n = kv[0].shape[1]
        return exact(q[P:][None].expand(n, -1), past_key_values=k, position_ids=torch.arange(P, need, device=DEV)[None].expand(n, -1)).logits.log_softmax(-1)

    rows, t0 = [], time.time()
    for g in range(a.groups):
        s = g % a.seqs; q = seqs[s]; plan = {}; info = []
        for r, name in enumerate(ROWS):
            rng = random.Random(f"{a.seed}-{g}-{r}"); l, j, h, t = rng.randrange(L), rng.randrange(2), rng.randrange(H), rng.randrange(P - SPAN + 1)
            what = draw(rng, D, 0) | dict(values=name)
            if name not in ("ref", "twin"): plan.setdefault((l, j), []).append((r, h, t, "ulp" if name == "ulp" else what, raws[(s + 1) % a.seqs] if name == "stale" else None))
            info.append(dict(kind=name, layer=l, kv=j, bit=what["bit"]))
        now["plan"], now["tags"] = plan, {}; kv = prefill(q[None, :P].expand(len(ROWS), -1)); now["plan"] = {}; tags, now["tags"] = now["tags"], None
        top = torch.zeros(len(ROWS), device=DEV)
        for l in range(L):
            for j in (0, 1): top = torch.maximum(top, score(kv[j][l], tags[l, j], check[j]).amax((1, 2)))
        lp = logp(kv, q); alone = logp(prefill(q[None, :P]), q); ref = lp[:1]
        same = torch.stack([(kv[j] == kv[j][:, :1]).flatten(2).all(-1).all(0) for j in (0, 1)]).all(0)
        for x, extra in ((lp, None), (alone, "batch")):
            kl = (ref.exp() * (ref - x)).sum(-1).amax(-1).tolist(); t1 = (x.argmax(-1) != ref.argmax(-1)).any(-1).tolist()
            for r in range(len(kl)):
                if extra: rows.append(dict(kind=extra, group=g, max_kl=kl[r], top1_changed=t1[r], score=None))
                elif r: rows.append({**info[r], "group": g, "max_kl": kl[r], "top1_changed": t1[r], "score": min(top[r].item(), 1e30), "cache_changed": not same[r].item()})
        if g % 50 == 0: print(f"group {g}, {time.time() - t0:.0f}s", flush=True)
    out = dict(model=a.model, prompt=P, continuation=a.cont, kl_limit=KL, tag_limit=LIMIT, seed=a.seed, summary={})
    commit = ROOT / "COMMIT"; out["commit"] = commit.read_text().strip() if commit.exists() else None
    for kind in ("twin", "batch", "ulp", *VALUES):
        k = [r for r in rows if r["kind"] == kind]; hurt = [r for r in k if r["top1_changed"] or r["max_kl"] > KL]; kl = sorted(r["max_kl"] for r in k); m = dict(trials=len(k), harmful=len(hurt), kl_median=statistics.median(kl), kl_p95=kl[int(.95 * len(kl))], kl_max=kl[-1])
        if kind not in ("twin", "batch"):
            miss = [r for r in hurt if r["score"] <= LIMIT]; m |= dict(caught=sum(r["score"] > LIMIT for r in k), harmful_caught=len(hurt) - len(miss), missed_kl_max=max((r["max_kl"] for r in miss), default=0))
            m["strong"] = {str(x): [sum(r["max_kl"] > x for r in k), sum(r["max_kl"] > x and r["score"] > LIMIT for r in k)] for x in (.03, .1, .3, 1)}
        out["summary"][kind] = m; print(kind, json.dumps(m), flush=True)
    d = ROOT / "results" / "spread"; d.mkdir(parents=True, exist_ok=True); hw = "mi300x" if DEV == "cuda" else "cpu"
    (d / f"{a.model.split('/')[-1]}_{hw}.json").write_text(json.dumps({**out, "rows": rows}) + "\n", newline="\n"); print("SPREAD_DONE", flush=True)


if __name__ == "__main__": main()
