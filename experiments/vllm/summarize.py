"""Paired cost of each mode inside vLLM. Usage: python summarize.py results/vllm/<model>_t<tokens> ...

Requests that follow each other form a group of four, one per mode; the difference to the unchecked handoff is taken within a group.
"""
import json, random, statistics as st, sys

MODES = "none", "checksum", "kvwitness", "layers"


def paired(path, warm=8, fourth="layers"):
    MODES = "none", "checksum", "kvwitness", fourth
    d = json.load(open(path)); e = [json.loads(l) for l in open(path + ".steps") if '"event"' in l]; assert all(x["ok"] for x in e), f"clean data refused in {path}"
    e = e[warm:]; ms = d["ms"]; assert len(e) == len(ms), (len(e), len(ms))
    plan = lambda i: random.Random(i // 4 + warm // 4).sample(MODES, 4)[i % 4]          # the order the sender used; a receiver cannot tell "layers" from "kvwitness"
    groups = [[ms[i + [plan(i + j) for j in range(4)].index(m)] for m in MODES] for i in range(0, len(ms) - 3, 4)]; out = {}
    assert all(x["mode"] in (plan(i), {"layers": "kvwitness"}.get(plan(i))) for i, x in enumerate(e))
    for k in range(1, 4):
        x = [g[k] - g[0] for g in groups]; rng = random.Random(0); boot = sorted(st.median(rng.choices(x, k=len(x))) for _ in range(2000))
        out[MODES[k]] = round(st.median(x), 2), round(boot[50], 2), round(boot[1949], 2)
    return dict(none=round(st.median(g[0] for g in groups), 2), **out, groups=len(groups))


def steps(path):
    e = [json.loads(l) for l in open(path + ".steps")]; e = [x for x in e if x.get("event")][8:]
    return {m: {k: round(st.median(x["ms"][k] for x in e if x["mode"] == m), 2) for k in next(x["ms"] for x in e if x["mode"] == m)} for m in dict.fromkeys(x["mode"] for x in e)}


if __name__ == "__main__":
    fourth = "receiver" if "--receiver" in sys.argv else "layers"
    for p in [x for x in sys.argv[1:] if x[0] != "-"]:
        print(p, "\n  vLLM alone", json.load(open(p + "_plain.json"))["median_ms"], "ms")
        for r in ("prefill", "decode"): print(" ", r, paired(f"{p}_{r}.json", fourth=fourth), "\n   steps", steps(f"{p}_{r}_steps.json"))
