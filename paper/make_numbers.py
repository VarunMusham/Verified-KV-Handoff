"""Writes every measured number used in the paper to numbers.tex, straight from results/. Run before compiling."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; R = ROOT / "results"
MODELS = {"Qwen": "Qwen2.5-7B", "Mistral": "Mistral-7B-v0.1", "Falcon": "Falcon3-7B-Base", "QwenBig": "Qwen2.5-14B"}
COMPUTE = {"BitFlip": "one_bit", "Lane": "zero_lane", "Block": "zero_block", "Stale": "stale"}
CONVERT = ("scale_off", "scale_stale", "codes_zeroed", "blocks_swapped", "stuck_bit")
out = {}
load = lambda p: json.loads(p.read_text(encoding="utf-8"))
num = lambda n: f"{n:,}".replace(",", "{,}")


def pct(good, n):
    """One decimal, but never round a miss up to 100."""
    if good == n: return "100"
    return f"{min(100 * good / n, 99.9):.1f}"


runs = {k: [load(p) for p in sorted((R / "coverage").glob(f"{m}_mi300x_MXFP8_p1024_fixed*.json"))] for k, m in MODELS.items()}
runs = {k: [d for d in v if len(d["faults"]) in (4, 9)] for k, v in runs.items()}      # finished runs only


def pool(keys, models=MODELS):
    n = miss = ranged = 0
    for m in models:
        for d in runs[m]:
            for k in keys:
                if k in d["faults"]:
                    r = d["faults"][k]; n += r["harmful"]; miss += r["harmful_missed_by_handoff"]
                    ranged += round((r["harmful_caught"]["range"] or 0) * r["harmful"])
    return n, miss, ranged


for name, keys in {**{k: (v,) for k, v in COMPUTE.items()}, "Compute": tuple(COMPUTE.values()), "Convert": CONVERT, "All": tuple(COMPUTE.values()) + CONVERT}.items():
    n, miss, ranged = pool(keys)
    out.update({f"{name}N": num(n), f"{name}Miss": num(miss), f"{name}Caught": pct(n - miss, n), f"{name}Range": pct(ranged, n)})
for m in MODELS:
    n, miss, _ = pool(COMPUTE.values(), [m]); out.update({f"{m}ComputeN": num(n), f"{m}ComputeMiss": num(miss), f"{m}ComputeCaught": pct(n - miss, n)})
n = sum(pool(COMPUTE.values(), [m])[0] for m in MODELS if m != "Qwen"); out["OthersComputeN"] = num(n); out["OthersComputeMiss"] = num(sum(pool(COMPUTE.values(), [m])[1] for m in MODELS if m != "Qwen"))
low = min((r["harmful_caught"]["receiver_tag"], k) for v in runs.values() for d in v for k, r in d["faults"].items() if r["harmful"] >= 30); out["ReceiverLow"] = f"{100 * low[0]:.0f}"

clean = [load(p) for p in (R / "clean_scores").glob("*_mi300x_p1024.json")]
rows = [r for d in clean for r in d["inputs"].values()]
out["CleanBillions"] = f"{sum(r['checks'] for r in rows) / 1e9:.1f}"; out["CleanAlarms"] = num(sum(r[f]["alarms"] for r in rows for f in ("BF16", "MXFP8", "MXFP4")) + sum(r["conversion_alarms"] for r in rows))
for f, t in (("BF16", "BF"), ("MXFP8", "MX")): out[f"CleanMax{t}"] = f"{max(r[f]['max'] for r in rows):.1f}"

send, recv, layer = [], [], []
for m in MODELS.values():
    at = lambda p: next(r for r in load(p)["runs"] if r["tokens"] == 2048)
    v, o = at(R / "overhead" / "vllm" / f"{m}_mi300x_b1.json")["median_ms"], at(R / "overhead" / f"{m}_mi300x_b1_compiled.json")
    send.append((o["sender_verification_ms"], 100 * o["sender_verification_ms"] / v)); recv.append(100 * o["receiver_verification_ms"] / v)
    p = R / "overhead" / f"{m}_mi300x_b1_compiled_layerwise.json"
    if p.exists(): layer.append(100 * at(p)["sender_verification_ms"] / v)
for k, (_, p) in zip(MODELS, send): out[f"{k}Send"] = f"{p:.1f}"
rng = lambda x, f=".1f": (f"{min(x):{f}}", f"{max(x):{f}}")
out["SendLow"], out["SendHigh"] = rng([p for _, p in send]); out["SendMsLow"], out["SendMsHigh"] = rng([t for t, _ in send]); out["RecvLow"], out["RecvHigh"] = rng(recv); out["LayerLow"], out["LayerHigh"] = rng(layer)

demos = [load(p) for p in sorted((R / "demo").glob("*_mi300x.json"))] if (R / "demo").exists() else []
for s, S in (("none", "None"), ("checksum", "Sum"), ("kvwitness", "Kvw")):
    for k in ("clean", "compute", "convert", "transfer"):
        c = [d["cells"][f"{s}/{k}"] for d in demos]
        for f, F in (("corrupted_reached_decode", "Bad"), ("outputs_changed", "Out"), ("detected", "Det")): out[f"Demo{S}{k.title()}{F}"] = num(sum(x[f] for x in c)) if c else r"\textbf{??}"
out["DemoN"] = num(sum(d["cells"]["none/clean"]["requests"] for d in demos)) if demos else r"\textbf{??}"
times = [load(p) for p in (R / "demo").glob("*_mi300x_timing_p*.json")]                # fault-free, set-ups alternated
out["PathLow"], out["PathHigh"] = rng([d["extra_pct_over_checksum"] for d in times]); out["PathMsLow"], out["PathMsHigh"] = rng([d["extra_ms_over_checksum_quartiles"]["kvwitness"][1] for d in times])
extras = {"SixN": "MXFP6_p1024", "FourN": "MXFP4_p1024", "LongN": "MXFP8_p2048"}
for k, f in extras.items():                                                          # other formats and longer prompts, Qwen2.5-7B
    p = R / "coverage" / f"Qwen2.5-7B_mi300x_{f}_fixed.json"; F = load(p)["faults"].values() if p.exists() else []
    out[k], out[k[:-1] + "Miss"] = num(sum(r["harmful"] for r in F)), num(sum(r["harmful_missed_by_handoff"] for r in F))
contact = ROOT / "paper" / "contact.txt"                                     # local file, not in the repository
out["Contact"] = contact.read_text(encoding="utf-8").strip() if contact.exists() else ""
(ROOT / "paper" / "numbers.tex").write_text("% Generated by make_numbers.py. Do not edit.\n" + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in out.items()), encoding="utf-8", newline="\n")
print({k: len(v) for k, v in runs.items()}, "demos", len(demos)); print("\n".join(f"{k} = {v}" for k, v in out.items() if not k.startswith("Demo")))
