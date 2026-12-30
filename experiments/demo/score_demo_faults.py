"""How much harm did each fault in the two-process demo do, by the definition used in the fault tests?

The demo compares 64 greedily generated tokens, which can change when two candidates are almost tied, even after a flip of
the lowest bits of one number. The fault tests count a fault as harmful if, over the next 24 tokens of a fixed text, it changes
the most likely token or moves the output distribution by a KL divergence above 0.01 (float32 decoding).

This script rebuilds every compute and receive fault of a finished demo run from its seed, checks the rebuilt cache against
the digest that the demo recorded, and scores it by the second definition.
"""
import argparse, json, random, sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

sys.path.insert(0, str(Path(__file__).resolve().parent))
import handoff_demo as demo  # noqa: E402
from handoff_demo import DEV, F, ROOT, SPAN, corrupt_values, digest, draw, mx_decode, mx_encode  # noqa: E402

KL, CONT = 0.01, 24


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", default="Qwen/Qwen2.5-7B"); a = ap.parse_args()
    a.compile = False; path = ROOT / "results" / "demo" / f"{a.model.split('/')[-1]}_mi300x.json"
    old = json.loads(path.read_text()); R, P, G = old["requests"], old["prompt"], old["group"]; a.prompt = P; n = len(R["none/clean"])
    ids = AutoTokenizer.from_pretrained(a.model)((ROOT / "data" / "corpus.txt").read_text(encoding="utf-8", errors="ignore"), return_tensors="pt").input_ids[0]
    g = torch.Generator().manual_seed(0)
    prompts = torch.stack([ids[i:i + P] for i in torch.randint(len(ids) - P, (n,), generator=g).tolist()])
    model, L, H, D, _ = demo.load(a); state = dict(fault=None, grab=None)
    for l, layer in enumerate(model.model.layers):
        for j, p in enumerate((layer.self_attn.k_proj, layer.self_attn.v_proj)):
            def hook(_m, _i, out, l=l, j=j):
                if state["grab"] == (l, j): state["raw"] = out.clone()
                f = state["fault"]
                if f and f["at"] == (l, j):
                    out = out.clone(); s = (0, slice(f["t"], f["t"] + SPAN), slice(f["h"] * D, (f["h"] + 1) * D))
                    out[s] = corrupt_values(out[s], f["donor"][s], f["what"]); return out
            p.register_forward_hook(hook)

    def prefill(i):
        c = model(prompts[i][None].to(DEV), use_cache=True, logits_to_keep=1).past_key_values
        kv = [torch.stack([getattr(x, k)[0] for x in c.layers]).contiguous() for k in ("keys", "values")]
        return [mx_decode(*mx_encode(x, F), F)[0].to(torch.bfloat16) for x in kv]

    exact = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).to(DEV).eval()

    def logp(kv, i):
        c = DynamicCache()
        for l in range(L): c.update(kv[0][l][None].float(), kv[1][l][None].float(), l)
        text = torch.tensor(R["none/clean"][i]["tokens"][:CONT], device=DEV)[None]
        return exact(text, past_key_values=c, position_ids=torch.arange(P, P + CONT, device=DEV)[None]).logits[0].log_softmax(-1)

    clean = [[x.cpu() for x in prefill(i)] for i in range(n)]; kv_of = lambda i: [x.to(DEV) for x in clean[i]]
    good = sum(str(digest(*kv_of(i))) == R["none/clean"][i]["digest"] for i in range(n)); print(f"clean caches rebuilt exactly: {good}/{n}", flush=True)
    base = [logp(kv_of(i), i).cpu() for i in range(n)]; rows = []
    for kind in ("compute", "receive"):
        for i in range(n):
            rng = random.Random(f"{kind}-{i}"); l, j, h, t = rng.randrange(L), rng.randrange(2), rng.randrange(H), rng.randrange(P - SPAN + 1); what = draw(rng, D, i)
            if kind == "compute":
                state["grab"] = (l, j); model(prompts[(i + 1) % n][None].to(DEV), logits_to_keep=1, use_cache=False); state["grab"] = None
                state["fault"] = dict(at=(l, j), h=h, t=t, donor=state["raw"], what=what); kv = prefill(i); state["fault"] = None
            else:                                                           # the donor is the block held from the request before
                kv = kv_of(i); s = (l, h, slice(t, t + SPAN)); before = i - 1 if i % G else min(i + G, n) - 1
                kv[j][s] = corrupt_values(kv[j][s], clean[before][j][s].to(DEV), what)
            q, p = logp(kv, i), base[i].to(DEV); kl = (p.exp() * (p - q)).sum(-1).max().item(); top = bool((p.argmax(-1) != q.argmax(-1)).any())
            seen = {s: R[f"{s}/{kind}"][i] for s in ("none", "checksum", "kvwitness")}; ref = R["none/clean"][i]
            rows.append(dict(kind=kind, request=i, fault=what["values"], bit=what["bit"], max_kl=round(kl, 6), top1_changed=top, harmful=top or kl > KL,
                             rebuilt_exactly=str(digest(*kv)) == seen["none"]["digest"], text_changed=seen["none"]["tokens"] != ref["tokens"],
                             reached={s: r["digest"] != ref["digest"] for s, r in seen.items()}))
    out = dict(commit=old["commit"], model=a.model, demo=path.name, prompt=P, continuation=CONT, kl_limit=KL, clean_rebuilt_exactly=good, summary={}, rows=rows)
    for kind in ("compute", "receive"):
        k = [r for r in rows if r["kind"] == kind]; slip = [r for r in k if r["reached"]["kvwitness"]]
        out["summary"][kind] = dict(faults=len(k), rebuilt_exactly=sum(r["rebuilt_exactly"] for r in k), harmful=sum(r["harmful"] for r in k), text_changed=sum(r["text_changed"] for r in k),
                                    text_changed_not_harmful=sum(r["text_changed"] and not r["harmful"] for r in k), slipped=len(slip), slipped_harmful=sum(r["harmful"] for r in slip),
                                    slipped_text_changed=sum(r["text_changed"] for r in slip), slipped_max_kl=max((r["max_kl"] for r in slip), default=0))
    path.with_name(path.stem + "_harm.json").write_text(json.dumps(out) + "\n", newline="\n"); print(json.dumps(out["summary"], indent=1), "\nHARM_DONE", flush=True)


if __name__ == "__main__": main()
