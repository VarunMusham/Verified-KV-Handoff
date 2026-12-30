"""Writes every measured number used in the paper and poster to numbers.tex, straight from results/. Run before compiling."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; R = ROOT / "results"
MODELS = {"Qwen": "Qwen2.5-7B", "Mistral": "Mistral-7B-v0.1", "Falcon": "Falcon3-7B-Base", "QwenBig": "Qwen2.5-14B"}
VALUES = {"BitFlip": "one_bit", "Stuck": "stuck_lane", "Lane": "zero_lane", "Block": "zero_block", "Stale": "stale", "Swap": "swapped"}
CONVERT = ("scale_off", "scale_stale", "codes_zeroed", "blocks_swapped", "stuck_bit")
out = {}
load = lambda p: json.loads(p.read_text(encoding="utf-8"))
num = lambda n: f"{n:,}".replace(",", "{,}")


def pct(good, n):
    """One decimal, but never round a miss up to 100 or a hit down to 0."""
    if good == n: return "100"
    if good == 0: return "0"
    return f"{min(max(100 * good / n, 0.1), 99.9):.1f}"


def rows(models, suffix, faults, fmt="MXFP8", prompt=1024):
    """Every harmful trial of these runs, as dictionaries."""
    r = []
    for m in models:
        p = R / "coverage" / f"{MODELS[m]}_mi300x_{fmt}_p{prompt}_fixed{suffix}.json"
        F = load(p)["faults"]
        for k in faults: r += [dict(zip(F[k]["columns"], t)) for t in F[k]["trials"]]
    return r


def put(name, r, tag):
    """Share of the harmful trials r that each check caught."""
    n = len(r); out[f"{name}N"] = num(n); hit = lambda f: sum(bool(f(x)) for x in r)
    out[f"{name}Miss"] = num(n - hit(lambda x: x[tag])); out[f"{name}Caught"] = pct(hit(lambda x: x[tag]), n)
    for c, f in dict(Range=lambda x: x["range"], Zeros=lambda x: x["zeros"], Norm=lambda x: x["norm"], Simple=lambda x: x["range"] or x["zeros"] or x["norm"]).items(): out[name + c] = pct(hit(f), n)


sender = lambda faults, models=MODELS: rows(models, "", faults) + rows(models, "_compute_seed1", faults)
for name, k in VALUES.items(): put(name, sender([k]), "tag_bf16"); put("Rx" + name, rows(MODELS, "_receive", [k]), "receiver_tag")
compute = sender(VALUES.values()); put("Compute", compute, "tag_bf16"); put("ComputeStrong", [x for x in compute if x["kl"] > 0.1], "tag_bf16")
late = rows(MODELS, "_receive", VALUES.values()); put("Rx", late, "receiver_tag"); put("RxStrong", [x for x in late if x["kl"] > 0.1], "receiver_tag")
for m in MODELS: put(m + "Compute", sender(VALUES.values(), [m]), "tag_bf16"); put(m + "Rx", rows([m], "_receive", VALUES.values()), "receiver_tag")
put("Convert", rows(MODELS, "", CONVERT), "conversion"); put("ConvertTag", rows(MODELS, "", CONVERT), "receiver_tag")
for name, fmt in (("Eight", "MXFP8"), ("Six", "MXFP6"), ("Four", "MXFP4")):                       # Qwen2.5-7B only
    put(name, rows(["Qwen"], "", [*VALUES.values(), *CONVERT], fmt), "handoff"); put(name + "Rx", rows(["Qwen"], "_receive", VALUES.values(), fmt), "receiver_tag"); put(name + "Convert", rows(["Qwen"], "", CONVERT, fmt), "receiver_tag")
put("Long", rows(["Qwen"], "", [*VALUES.values(), *CONVERT], prompt=2048), "handoff")
for s, name in ((1, "SpanOne"), (4, "SpanFour")): put(name, rows(["Qwen"], f"_compute_span{s}", VALUES.values()), "tag_bf16")

clean = [load(p) for p in (R / "clean_scores").glob("*_mi300x_p*.json")]; inputs = [r for d in clean for r in d["inputs"].values()]
at1k = [r for d in clean if d["prompt"] == 1024 for r in d["inputs"].values()]; longer = [r for d in clean if d["prompt"] > 1024 for r in d["inputs"].values()]
out["CleanBillions"] = f"{sum(r['checks'] for r in inputs) / 1e9:.1f}"; out["CleanAlarms"] = num(sum(r[f]["alarms"] for r in inputs for f in ("BF16", "MXFP8", "MXFP4")) + sum(r["conversion_alarms"] for r in inputs))
speed = [r for p in (R / "overhead").glob("*.json") for r in load(p)["runs"]]                      # clean scores were recorded there too
for f, t in (("BF16", "BF"), ("MXFP8", "MX")):
    out[f"CleanMax{t}"] = f"{max(r[f]['max'] for r in at1k):.2f}"; out[f"CleanMaxLong{t}"] = f"{max([r[f]['max'] for r in longer] + [r['max_clean_score'][f] for r in speed]):.2f}"
val = [load(R / "coverage" / f"{m}_mi300x_MXFP8_p1024_fixed.json") for m in MODELS.values()]
out["CheapClean"] = f"{sum(d['clean_checks'] for d in val) / 1e6:.0f}"
for c, n in (("range", "Range"), ("zeros", "Zeros"), ("norm", "Norm")): out[f"CheapAlarms{n}"] = num(sum(d["false_alarms"][c] for d in val))

send, recv, layer, short, layer_recv = [], [], [], [], []
at = lambda p, t: next(r for r in load(p)["runs"] if r["tokens"] == t)
for m in MODELS.values():
    vp, op = R / "overhead" / "vllm" / f"{m}_mi300x_b1.json", R / "overhead" / f"{m}_mi300x_b1_compiled.json"
    v, o = at(vp, 2048)["median_ms"], at(op, 2048)
    send.append((o["sender_verification_ms"], 100 * o["sender_verification_ms"] / v)); recv.append(100 * o["receiver_verification_ms"] / v)
    if any(r["tokens"] == 512 for r in load(vp)["runs"]) and any(r["tokens"] == 512 for r in load(op)["runs"]): short.append(100 * at(op, 512)["sender_verification_ms"] / at(vp, 512)["median_ms"])
    p = R / "overhead" / f"{m}_mi300x_b1_compiled_layerwise.json"
    if p.exists(): layer.append(100 * at(p, 2048)["sender_verification_ms"] / v); layer_recv.append(100 * at(p, 2048)["receiver_verification_ms"] / v)
for k, (_, p) in zip(MODELS, send): out[f"{k}Send"] = f"{p:.1f}"
rng = lambda x, f=".1f": (f"{min(x):{f}}", f"{max(x):{f}}")
out["SendLow"], out["SendHigh"] = rng([p for _, p in send]); out["SendMsLow"], out["SendMsHigh"] = rng([t for t, _ in send]); out["RecvLow"], out["RecvHigh"] = rng(recv); out["LayerLow"], out["LayerHigh"] = rng(layer)
out["ShortLow"], out["ShortHigh"] = rng(short); out["LayerRecvLow"], out["LayerRecvHigh"] = rng(layer_recv)
twice = [load(R / "baselines" / f"{m}_mi300x_recompute_t2048.json")["median_ms"] for m in MODELS.values()]
for k, t in zip(MODELS, twice): out[f"{k}TagMs"], out[f"{k}TwiceMs"] = f"{t['tag']:.1f}", f"{t['recompute']:.1f}"
out["TagMsLow"], out["TagMsHigh"] = rng([t["tag"] for t in twice]); out["TwiceMsLow"], out["TwiceMsHigh"] = rng([t["recompute"] for t in twice]); out["TwiceMoreLow"], out["TwiceMoreHigh"] = rng([100 * (t["recompute"] / t["tag"] - 1) for t in twice], ".0f")

demos = [load(p) for p in sorted((R / "demo").glob("*_mi300x.json"))]
for s, S in (("none", "None"), ("checksum", "Sum"), ("kvwitness", "Kvw")):
    for k in ("clean", "compute", "convert", "transfer", "receive"):
        c = [d["cells"][f"{s}/{k}"] for d in demos]
        for f, F in (("corrupted_reached_decode", "Bad"), ("outputs_changed", "Out"), ("detected", "Det")): out[f"Demo{S}{k.title()}{F}"] = num(sum(x[f] for x in c))
out["DemoN"] = num(sum(d["cells"]["none/clean"]["requests"] for d in demos))
again = [d["cells"]["kvwitness/compute"]["median_ms"] - d["cells"]["kvwitness/clean"]["median_ms"] for d in demos]; out["RedoLow"], out["RedoHigh"] = rng(again, ".0f")
times = [load(p) for p in (R / "demo").glob("*_mi300x_timing_p*.json")]                # fault-free, set-ups alternated
out["PathLow"], out["PathHigh"] = rng([d["extra_pct_over_checksum"] for d in times]); out["PathMsLow"], out["PathMsHigh"] = rng([d["extra_ms_over_checksum_quartiles"]["kvwitness"][1] for d in times])
harm = [r for m in ("Qwen", "Mistral") for r in load(R / "demo" / f"{MODELS[m]}_mi300x_harm.json")["rows"] if r["reached"]["kvwitness"]]   # demo faults that got through
out["SlipN"], out["SlipHarm"] = num(len(harm)), num(sum(r["harmful"] for r in harm))

# Projection faults that spread through later layers. Damaging: output moved further than in every fault-free rerun of that model.
kl = lambda r: float("inf") if r["max_kl"] != r["max_kl"] else r["max_kl"]                       # NaN output counts as unlimited damage
total, hit, free, first = 0, 0, [], []
for k, m in MODELS.items():
    d = load(R / "spread" / f"{m}_mi300x.json"); old = lambda r: r["top1_changed"] or kl(r) > d["kl_limit"]
    rerun = [r for r in d["rows"] if r["kind"] == "batch"]; faults = [r for r in d["rows"] if r["kind"] in VALUES.values()]; top = max(kl(r) for r in rerun)
    hurt = [r for r in faults if kl(r) > top]; seen = lambda x: sum(r["score"] > d["tag_limit"] for r in x)
    total += len(hurt); hit += seen(hurt); free.append(100 * sum(old(r) for r in rerun) / len(rerun)); first.append(100 * seen([r for r in faults if old(r)]) / sum(old(r) for r in faults))
    out[f"{k}SpreadN"], out[f"{k}SpreadCaught"], out[f"{k}SpreadMiss"] = num(len(hurt)), pct(seen(hurt), len(hurt)), num(len(hurt) - seen(hurt))
out["SpreadN"], out["SpreadCaught"], out["SpreadMiss"] = num(total), pct(hit, total), num(total - hit)
(out["FreeLow"], out["FreeHigh"]), (out["SpreadOldLow"], out["SpreadOldHigh"]) = rng(free, ".0f"), rng(first, ".0f")
contact = ROOT / "paper" / "contact.txt"                                     # local file, not in the repository
out["Contact"] = contact.read_text(encoding="utf-8").strip() if contact.exists() else ""
(ROOT / "paper" / "numbers.tex").write_text("% Generated by make_numbers.py. Do not edit.\n" + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in out.items()), encoding="utf-8", newline="\n")
print("\n".join(f"{k} = {v}" for k, v in out.items() if k != "Contact"))
