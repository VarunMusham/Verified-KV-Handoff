"""Collect every measured number of the paper from results/ into paper/numbers.tex, one LaTeX macro each.

Usage: python paper/make_numbers.py     (add --partial while runs are missing: their macros become TBD)
It also prints every number by name, for example ChainEnd: the share of one-time faults that the receiver's tag caught.
"""
import json, random, re, statistics, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; R = ROOT / "results"; sys.path[:0] = [str(ROOT / "experiments" / "chain")]
import importlib.util  # noqa: E402
from summarize import KL, load, seen  # noqa: E402

spec = importlib.util.spec_from_file_location("vllm_summary", ROOT / "experiments" / "vllm" / "summarize.py"); speed = importlib.util.module_from_spec(spec); spec.loader.exec_module(speed)
MODELS = dict(Qwen="Qwen2.5-7B", QwenBig="Qwen2.5-14B", QwenNew="Qwen3-8B", Mistral="Mistral-7B-v0.1", Falcon="Falcon3-7B-Base")
SITES = dict(Project="project", Rope="rope", Store="store", Encode="encode", Decode="decode", Other="upstream")
SERVED = "Qwen2.5-7B", "Qwen3-8B"      # models with further runs inside vLLM
CHAIN = ("project", "rope", "store", "encode", "decode")      # not project_tag: it damaged one of the two tags only, so it says little about a unit that breaks both
FORMAT = "MXINT8"; PARTIAL = "--partial" in sys.argv; out = {}
num = lambda n: f"{n:,}".replace(",", "{,}")


def pct(a, b):
    """One decimal, and never 100 or 0 unless it is exactly that."""
    if not b and PARTIAL: return "TBD"
    p = 100 * a / b; return f"{p:.0f}" if a in (0, b) else f"{min(max(p, 0.1), 99.9):.1f}"


def span(x, f=".1f"): return format(min(x), f), format(max(x), f)
def files(*p):
    x = [q for q in p if Path(q).exists()]
    if len(x) < len(p) and not PARTIAL: sys.exit(f"missing: {[str(q) for q in p if q not in x]}")
    return x


# Faults at every step of a real prefill
every = []
for k, m in MODELS.items():
    for p in files(R / "chain" / f"{m}_mi300x_{FORMAT}_p1024.json"):
        d, rows = load(p); rows = [r | dict(model=k) for r in rows]; every += rows; hurt = [r | seen(r) for r in rows if r["damaging"] and r["site"] in CHAIN]
        out[f"{k}ChainN"], out[f"{k}ChainAbft"], out[f"{k}ChainCaught"] = num(len(hurt)), pct(sum(r["abft"] for r in hurt), len(hurt)), pct(sum(r["kvwitness"] for r in hurt), len(hurt)); out.setdefault("Prompts", 0); out["Prompts"] = max(out["Prompts"], len(d["clean"]))
every = [r | seen(r) for r in every]; hurt = [r for r in every if r["damaging"]]
for k, s in SITES.items():
    x = [r for r in hurt if r["site"] == s]; out[k + "N"] = num(len(x))
    for c, key in dict(Abft="abft", Simple="simple", Kvw="kvwitness", Layers="layers", End="tag_end").items(): out[k + c] = pct(sum(r[key] for r in x), len(x))
# The same checks at the receiver, on the conversion faults (experiments/chain/receiver_simple.py), again with the tightest limits without a false alarm
for k, m in MODELS.items():
    for p in files(R / "chain_receiver" / f"{m}_mi300x_{FORMAT}_p1024.json"):
        d = json.load(open(p)); top = [max(c[i] for c in d["clean"]) for i in range(3)]; own = [r for r in every if r["model"] == k]
        for i, v in d["rows"]: assert own[i]["site"] in CHAIN[3:]; own[i]["simple_late"] = any(x > y for x, y in zip(v, top))
if all("simple_late" in r for r in every if r["site"] in CHAIN[3:]):
    for r in every: r["simple"] |= r.get("simple_late", False); r["cheap"] = r["simple"] or r["abft"]                    # simple checks at both servers, then together with both checksums
    x = [r for r in hurt if r["site"] in CHAIN]; w = [r for r in x if r["kind"] in ("stale", "swapped")]
    out["ChainCheap"], out["CheapMiss"], out["SimpleBoth"] = pct(sum(r["cheap"] for r in x), len(x)), num(sum(not r["cheap"] for r in x)), pct(sum(r["simple"] for r in x), len(x))
    out["WrongN"], out["WrongSimple"], out["WrongKvw"] = num(len(w)), num(sum(r["simple"] for r in w)), num(sum(r["kvwitness"] for r in w))
    assert all(r["kvwitness"] for r in w) and all(r["kvwitness"] for r in x if r["kl"] > 0.1)                                                                               # the paper says that all of these were caught
    for k, site in SITES.items(): y = [r for r in hurt if r["site"] == site]; out[k + "Cheap"] = pct(sum(r["cheap"] for r in y), len(y))
    for k in MODELS: y = [r for r in x if r["model"] == k]; out[k + "ChainCheap"] = pct(sum(r["cheap"] for r in y), len(y))
x = [r for r in hurt if r["site"] in CHAIN]; first = [r for r in every if r["first_rule"] and r["site"] in CHAIN]
out["TrialN"], out["ChainN"], out["ChainMiss"] = num(sum(r["site"] in CHAIN for r in every)), num(len(x)), num(sum(not r["kvwitness"] for r in x))
for c, key in dict(Abft="abft", Simple="simple", Kvw="kvwitness", End="tag_end").items(): out["Chain" + c] = pct(sum(r[key] for r in x), len(x))
loud = [r for r in x if r["kl"] > 0.1]; out["LoudN"], out["LoudCheap"], out["LoudKvw"], out["LoudEnd"] = num(len(loud)), pct(sum(r["cheap"] for r in loud), len(loud)), pct(sum(r["kvwitness"] for r in loud), len(loud)), pct(sum(r["tag_end"] for r in loud), len(loud))
sender = lambda r: r["tag"] > 8 or r["before"] > 8
bare = lambda r: r["compare"] or r["site"] == "decode"                                              # what KVWitness has left without its tag: the comparison and the digest
full = lambda r: r["abft"] or r["site"] == "store" or bare(r) or (r["site"] == "rope" and sender(r))     # every step checked separately: checksums for the product and through the rotation (measured as the tag of the sender), then digest, comparison, digest. The digests find every fault by construction
for k, y in dict({k: [r for r in hurt if r["site"] == site] for k, site in SITES.items()}, Chain=x).items(): out[k + "Full"], out[k + "End"] = pct(sum(map(full, y)), len(y)), pct(sum(r["tag_end"] for r in y), len(y))
for k in MODELS: y = [r for r in x if r["model"] == k]; out[k + "ChainEnd"], out[k + "ChainFull"] = pct(sum(r["tag_end"] for r in y), len(y)), pct(sum(map(full, y)), len(y))
apart = lambda r: r["abft"] or r["site"] in ("rope", "store") or bare(r)                            # each step on its own: product checksum, rotation done twice, digest from the rotation on. The last two find every fault that strikes once, by construction
out["NoTag"], out["ApartN"], out["Apart"] = pct(sum(map(bare, x)), len(x)), num(sum(map(apart, x))), pct(sum(map(apart, x)), len(x)); out["KvwN"] = num(sum(r["kvwitness"] for r in x))
out["OnlyReceiver"] = num(sum(r["kvwitness"] and not (bare(r) or sender(r)) for r in x))
for k, site in SITES.items(): y = [r for r in hurt if r["site"] == site]; out[k + "Apart"] = pct(sum(map(apart, y)), len(y))
known = lambda r: r["cheap"] or r["compare"] or r["site"] in ("store", "decode")                       # known checks without one for the rotation: both checksums, simple checks, comparison after conversion, digests from the cache write on
if all("cheap" in r for r in x):
    for k, y in dict({k: [r for r in hurt if r["site"] == site] for k, site in SITES.items()}, Chain=x).items(): out[k + "Known"] = pct(sum(map(known, y)), len(y))
    for k in MODELS: y = [r for r in x if r["model"] == k]; out[k + "ChainKnown"] = pct(sum(map(known, y)), len(y))
huge = [r for r in x if r["kl"] > 1]; out |= dict(HugeN=num(len(huge)), HugeEndMiss=num(sum(not r["tag_end"] for r in huge)), HugeFullMiss=num(sum(not full(r) for r in huge)))      # severe damage
if all("cheap" in r for r in x): out["HugeKnownMiss"] = num(sum(not known(r) for r in huge))
old = [r for r in load(R / "chain" / "Qwen2.5-7B_mi300x_MXFP8_p1024.json")[1] if r["site"] in CHAIN and r["damaging"]]; out["CoarseN"], out["CoarseEnd"] = num(len(old)), pct(sum(r["receive"] > 12 for r in old), len(old))     # an older run with a coarser format, MXFP8, on one model
early = [r for r in x if r["site"] in ("project", "rope", "store")]; out["EarlyN"], out["EarlyAbft"], out["EarlyCheap"], out["EarlyKvw"] = num(len(early)), *(pct(sum(r[k] for r in early), len(early)) for k in ("abft", "cheap", "kvwitness"))     # without the two conversions
zero = [r for r in x if r["kind"] in ("zero_lane", "zero_block", "codes_zeroed")]; out["ZeroN"], out["ZeroEnd"], out["ZeroShare"] = num(len(zero)), num(sum(r["tag_end"] for r in zero)), pct(sum(r["tag_end"] for r in zero), len(zero))     # the weakest kind for the tag
for k, site in (("ProjectHurt", "project"), ("OtherHurt", "upstream")): y = [r for r in every if r["site"] == site]; out[k] = f"{100 * sum(r['damaging'] for r in y) / len(y):.1f}"     # how often a fault there is damaging, with the same six kinds
# If faults follow the arithmetic: the share of damaging linear-layer faults that strikes the K and V products. Sizes from each model's config.json: hidden, MLP, heads, K/V heads, head width
SIZES = dict(Qwen25_7B=(3584, 18944, 28, 4, 128), Qwen25_14B=(5120, 13824, 40, 8, 128), Qwen3_8B=(4096, 12288, 32, 8, 128), Mistral_7B=(4096, 14336, 32, 8, 128), Falcon3_7B=(3072, 23040, 12, 4, 256))
rate = lambda site, module=None: (lambda y: sum(r["damaging"] for r in y) / max(len(y), 1))([r for r in every if r["site"] == site and module in (None, r["module"])])
rates = dict(kv=rate("project")) | {k: rate("upstream", k) for k in ("q", "o", "gate", "up", "down")}; held = []
for d, f, h, k, w in SIZES.values(): work = dict(kv=2 * d * k * w, q=d * h * w, o=d * h * w, gate=d * f, up=d * f, down=d * f); held.append(100 * work["kv"] * rates["kv"] / sum(work[j] * rates[j] for j in work))
out["HeldLow"], out["HeldHigh"] = f"{min(held):.0f}", f"{max(held):.0f}"
y = x + [r for r in hurt if r["site"] == "project_tag"]; out["BothEnd"] = pct(sum(r["receive"] > 12 for r in y), len(y))      # with the faults that also hit the making of a tag
wrong = [r for r in x if r["kind"] in ("stale", "swapped")]; out["WrongCheap"], out["WrongEnd"] = num(sum(r["cheap"] for r in wrong)), num(sum(r["tag_end"] for r in wrong)); out["EarlyTag"] = pct(sum(r["tag"] > 8 for r in early), len(early))     # the tag on the BF16 entry, for a handoff without MX
out["FirstN"], out["FirstKvw"] = num(len(first)), pct(sum(r["kvwitness"] for r in first), len(first))
slip = [r for r in every if r["site"] in CHAIN and r["changed"] and not r["kvwitness"]]; ctrl = [r for r in every if r["site"] == "ulp" and r["changed"]]      # both count only what changed the output
for k, x in dict(Slip=slip, Control=ctrl).items():
    if not x and PARTIAL: continue
    byp = {}
    for r in x: byp.setdefault((r["model"], r["prompt"]), []).append(r["damaging"])
    g = random.Random(0); parts = list(byp.values()); boot = sorted(100 * sum(map(sum, s)) / sum(map(len, s)) for s in (g.choices(parts, k=len(parts)) for _ in range(1000)))    # resample prompts
    out[k + "N"], out[k + "Rate"], out[k + "Low"], out[k + "High"] = num(len(x)), f"{100 * sum(r['damaging'] for r in x) / len(x):.1f}", f"{boot[25]:.1f}", f"{boot[974]:.1f}"

# Cost inside vLLM
sender, receiver, share, layers, plain = {}, {}, {}, {}, {}
for k, m in MODELS.items():
    b = R / "vllm" / f"{m}_t2048"
    if len(files(f"{b}_plain.json", f"{b}_prefill.json", f"{b}_decode.json")) < 3: continue
    plain[k] = json.load(open(f"{b}_plain.json"))["median_ms"]; s, r = speed.paired(f"{b}_prefill.json"), speed.paired(f"{b}_decode.json")
    sender[k], receiver[k], layers[k] = s["kvwitness"][0], r["kvwitness"][0], s["layers"][0]; share[k] = 100 * sender[k] / plain[k]
    out |= {f"{k}Plain": f"{plain[k]:.0f}", f"{k}Sum": f"{s['checksum'][0]:.1f}", f"{k}Send": f"{sender[k]:.1f}", f"{k}Share": f"{share[k]:.1f}", f"{k}Layers": f"{layers[k]:.0f}", f"{k}Recv": f"{receiver[k]:.1f}"}
if plain:
    (out["SendLow"], out["SendHigh"]), (out["ShareLow"], out["ShareHigh"]), (out["RecvLow"], out["RecvHigh"]) = span(sender.values()), span(share.values()), span(receiver.values())
    out["LayersLow"], out["LayersHigh"] = span([100 * layers[k] / plain[k] for k in plain], ".0f")
for t, name in ((512, "Short"), (8192, "Long")):
    x = []
    for b in (R / "vllm" / f"{m}_t{t}" for m in SERVED):
        if len(files(f"{b}_plain.json", f"{b}_prefill.json")) == 2: x.append(100 * speed.paired(f"{b}_prefill.json")["kvwitness"][0] / json.load(open(f"{b}_plain.json"))["median_ms"])
    y = [100 * speed.paired(f"{R}/vllm/{m}_t{t}_prefill.json")["layers"][0] / json.load(open(f"{R}/vllm/{m}_t{t}_plain.json"))["median_ms"] for m in SERVED] if len(x) == 2 else []
    if y: out[name + "LayersLow"], out[name + "LayersHigh"] = span(y, ".0f")
    if x: out[name + "ShareLow"], out[name + "ShareHigh"] = span(x, ".0f")
twice = [json.load(open(p))["median_ms"] for p in files(*(R / "baselines" / f"{m}_mi300x_recompute_t2048.json" for m in MODELS.values()))]
if twice: (out["TwiceLow"], out["TwiceHigh"]), (out["TagLow"], out["TagHigh"]) = span([t["recompute"] for t in twice]), span([t["tag"] for t in twice])

# Faults inside vLLM
n, text = {}, dict(Format=0, Open=0, OpenProject=0, Kvw=0, N=0, Passed=0, Back=0); ulp = dict(N=0, Changed=0, Refused=0)
for m in SERVED:
    for f in ("project", "encode", "decode", "clean"):
        side = "decode" if f == "decode" else "prefill"
        for p in files(R / "vllm" / f"{m}_faults_kvwitness_{f}_{side}.json.steps"):
            e = [json.loads(l) for l in open(p)]; e = [x for x in e if x.get("event") and not x.get("attempt")][8:]; a, b = n.get(f, (0, 0)); n[f] = a + sum(not x["ok"] for x in e), b + len(e)
    # The text that followed. A handoff that was refused must give what a prefill without any handoff gives, all others what a clean handoff gives.
    b = R / "vllm" / f"{m}_faults"; read = lambda p: json.load(open(f"{b}_{p}.json"))["outputs"]
    if len(files(*(f"{b}_{k}_{f}_decode.json" for k in ("none", "kvwitness") for f in ("clean", "project", "encode", "decode")), f"{b}_none_clean_prefill.json")) < 9: continue
    good = dict(none=read("none_clean_decode"), kvwitness=read("kvwitness_clean_decode"))
    text["Format"] += sum(x != y for x, y in zip(good["none"], read("none_clean_prefill")))          # what the MX payload does to the text without any fault
    for f in ("project", "encode", "decode"):
        sent = [x for x in map(json.loads, open(f"{b}_kvwitness_{f}_prefill.json.steps")) if x.get("event") == "send"][8:]; a, c = read(f"none_{f}_decode"), read(f"kvwitness_{f}_decode"); first = read("none_clean_prefill"); assert len(sent) == len(a) == len(c)
        text["N"] += len(a); text["Open"] += sum(x != y for x, y in zip(a, good["none"])); text["OpenProject"] += (f == "project") * sum(x != y for x, y in zip(a, good["none"]))
        wrong = [x != (y if s["ok"] else z) for x, y, z, s in zip(c, good["kvwitness"], first, sent)]; text["Kvw"] += sum(wrong)
        if f == "project": text["Passed"] += sum(s["ok"] for s in sent); text["Back"] += sum(w for w, s in zip(wrong, sent) if s["ok"])
    if len(files(*(f"{b}_{k}_ulp_decode.json" for k in ("none", "kvwitness")), f"{b}_kvwitness_ulp_prefill.json.steps")) == 3:      # the control: one rounding step in one value
        x = read("none_ulp_decode"); sent = [x for x in map(json.loads, open(f"{b}_kvwitness_ulp_prefill.json.steps")) if x.get("event") == "send"][8:]
        ulp["N"] += len(x); ulp["Changed"] += sum(p != q for p, q in zip(x, good["none"])); ulp["Refused"] += sum(not s["ok"] for s in sent)
if text["N"]: out |= {f"Text{k}": num(v) for k, v in text.items()}
if text["Passed"]: assert text["Kvw"] == text["Back"], "a changed text did not come from an undetected computation fault"; out["PassedShare"] = f"{100 * text['Back'] / text['Passed']:.0f}"
if ulp["N"]: out |= {f"Ulp{k}": num(v) for k, v in ulp.items()} | dict(UlpShare=f"{100 * ulp['Changed'] / ulp['N']:.0f}")
for f, (a, b) in n.items(): out[f"Serve{f.title()}Caught"], out[f"Serve{f.title()}N"] = num(a), num(b)

# What the payload format does to fault-free output: share of prompts whose next distribution moves by more than 0.01
shift = {p.name[:-len("_mi300x.json")]: 100 * json.load(open(p))["formats"][FORMAT]["above_001"] for p in files(*(R / "format" / f"{m}_mi300x.json" for m in MODELS.values()))}
other = [100 * json.load(open(p))["formats"]["MXFP8"]["above_001"] for p in files(*(R / "format" / f"{m}_mi300x.json" for m in MODELS.values()))]
if other: out["FormatOther"] = f"{max(other):.0f}"
if len(shift) == 5: out["FormatWorst"] = f"{shift.pop(MODELS['Qwen']):.0f}"; out["FormatRest"] = f"{max(shift.values()):.1f}"

# Clean runs
clean = [json.load(open(p)) for p in files(*(R / "clean" / f"{m}_mi300x{text}.json" for m in MODELS.values() for text in ("", "_fresh")))]    # the default text, and text that no earlier run had touched
if len(clean) == 2 * len(MODELS):
    limit = lambda k: 8 if k.startswith(("BF16", "layer")) else 12
    used = lambda k: k.startswith(("BF16", FORMAT))                          # what the default record checks: keys and values, in BF16 and in the payload format
    out["CleanBillions"] = f"{sum(v for d in clean for k, v in d['checks'].items() if used(k)) / 1e9:.1f}"; out["CleanPrefills"] = num(sum(sum(d["prompts"].values()) for d in clean)); out["CleanFresh"] = f"{100 * sum(sum(d['prompts'].values()) for d in clean[1::2]) / sum(sum(d['prompts'].values()) for d in clean):.0f}"; out["CleanAlarms"] = num(sum(sum(h[limit(k) * 10:]) for d in clean for k, h in d["histogram"].items()))
    for name, start in dict(BF="BF16", MX=FORMAT, Layer="layer").items():
        top = [v["score"] for d in clean for k, v in d["highest"].items() if k.startswith(start)]
        if top or not PARTIAL: out["CleanMax" + name] = f"{max(top):.1f}"

if not PARTIAL: assert out["CleanAlarms"] == "0"
# Defects that repeat (experiments/repeat/repeat.py): a first run, and a second one on new prompts and defects that also judges all tokens of a head together
KEYS = dict(Table=("table_bit", "table_row", "table_shift"), Unit=("rope_lane",), Mult=("project_lane",)); KEYS["Last"] = sum(KEYS.values(), ())
def lasting_rows(end):
    x = []
    for m in MODELS.values():
        for p in files(R / "repeat" / f"{m}_mi300x_p1024{end}.json"):
            for r in json.load(open(p))["rows"]:
                r["snd"] = r["tag"] > 8 or r["compare"] or ("Qwen3" in m and r["product"] > 8); r["one"] = r["snd"] or r["receive"] > 12
                r["snd"] |= r.get("tag_all", 0) > 2; r["kvw"] = r["one"] or r["snd"] or r.get("receive_all", 0) > 2; r["sums"] = r["product"] > 8; r["apart"] = r["product"] > 8 or r["twice"] or r["compare"]; r["end"] = r["receive"] > 12 or r.get("receive_all", 0) > 2; r["full"] = r["apart"] or r["tag"] > 8 or r["kind"].startswith("table"); x.append(r)     # full: also a checksum through the rotation, and a check of the position table that is assumed to miss nothing
    if not PARTIAL: assert not any(r["kvw"] for r in x if r["kind"] == "none")          # no alarm without a defect
    return [r for r in x if r["kind"] != "none"]
for name, end in dict(Early="", New="_seed1").items():
    rows = lasting_rows(end); bad = [r for r in rows if r["damaging"]]; out[name + "Trials"] = num(len(rows)) if rows else "TBD"
    for k, kinds in KEYS.items():
        y = [r for r in bad if r["kind"] in kinds]
        for c, key in dict(Abft="sums", Apart="apart", Kvw="kvw", One="one", Full="full", End="end").items(): out[name + k + c] = pct(sum(r[key] for r in y), len(y)) if y else "TBD"
        out[name + k + "N"] = num(len(y)) if y else "TBD"
        out[name + k + "Only"] = pct(sum(r["kvw"] and not r["snd"] for r in y), len(y)) if y else "TBD"      # seen by nobody but the receiver
    y = [r["apart"] or r["kind"] in KEYS["Table"] for r in bad]; out[name + "LastTabled"] = pct(sum(y), len(y)) if y else "TBD"       # the separate checks plus a check of the position table that misses nothing
    out[name + "LastMiss"] = num(sum(not r["kvw"] for r in bad)) if bad else "TBD"
    out[name + "LoudMiss"] = num(sum(r["kl"] > 0.1 and not r["kvw"] for r in bad)) if bad else "TBD"; out[name + "LoudN"] = num(sum(r["kl"] > 0.1 for r in bad)) if bad else "TBD"
all_tokens = [json.load(open(p)) for p in files(*(R / "clean_all_tokens" / f"{m}_mi300x{e}.json" for m in MODELS.values() for e in ("", "_fresh")))]
if all_tokens: out["AllMax"] = f"{max(v['score'] for d in all_tokens for k, v in d['highest'].items() if 'all tokens' in k):.1f}"; assert num(sum(sum(d["prompts"].values()) for d in all_tokens)) == out["CleanPrefills"]
cost = [json.load(open(p))["median_ms"] for p in files(*(R / "baselines" / f"{m}_mi300x_chain_t2048.json" for m in MODELS.values()))]
for k, key in dict(CostTag="tag", CostAll="tag_all", CostApart="separate").items(): out[k + "Low"], out[k + "High"] = span([c[key] for c in cost]) if cost else ("TBD", "TBD")
far = [r for m in MODELS.values() for p in files(R / "other_hardware" / f"{m}_mi300x_p1024_seed2.json") for r in json.load(open(p))["rows"]]      # the receiver on the CPU (repeat.py --other-hardware)
if far:
    late = lambda r, a, b: r[a] > 12 or r[b] > 2
    assert not any(late(r, "far", "far_all") for r in far if r["kind"] == "none") and all(r["far_digest"] or r["receive"] >= 1e9 for r in far)      # the digests of both receivers agree, except on NaN, whose bits differ between a GPU and a CPU. Such an entry is refused by the tag
   
    y = [r for r in far if r["kind"] != "none"]; z = [r for r in y if r["damaging"]]
    out |= dict(FarTrials=num(len(y)), FarN=num(len(z)), FarEnd=pct(sum(late(r, "far", "far_all") for r in z), len(z)), FarNear=pct(sum(late(r, "receive", "receive_all") for r in z), len(z)), FarDiffer=num(sum(late(r, "far", "far_all") != late(r, "receive", "receive_all") for r in y)))
if not PARTIAL: assert float(out["ChainFull"]) - float(out["ChainEnd"]) < 1 and max(float(out[k + "Full"]) - float(out[k + "End"]) for k in SITES if k + "Full" in out and SITES[k] in CHAIN) < 1.35     # as the paper says
if far and not PARTIAL: assert out["FarDiffer"] == "0" and len(far) == 12000
# Simple checks on the second lasting-defect run (repeat.py --simple repeats it), at both servers, with the tightest limits without a false alarm
low, both = {k: [] for k in KEYS}, {k: [] for k in KEYS}
for m in MODELS.values():
    for p, q in zip(files(R / "repeat_simple" / f"{m}_mi300x_p1024_seed1.json"), files(R / "repeat" / f"{m}_mi300x_p1024_seed1.json")):
        x, old = json.load(open(p))["rows"], json.load(open(q))["rows"]; assert len(x) == len(old)
        for r, o in zip(x, old): assert all(r[k] == o[k] for k in ("kind", "lane", "bit", "damaging", "compare")), "not the same defects"
        top = [[max(r[k][i] for r in x if r["kind"] == "none") for i in range(3)] for k in ("simple", "simple_late")]
        for r in x:
            r["cheap"] = r["product"] > 8 or any(v > t for k, u in zip(("simple", "simple_late"), top) for v, t in zip(r[k], u))
            r["known"] = r["cheap"] or r["compare"] or r["kind"].startswith("table")            # and a digest of the position table, assumed to miss nothing
            for k, kinds in KEYS.items(): both[k] += [r["known"]] * (r["damaging"] and r["kind"] in kinds); low[k] += [r["cheap"]] * (r["damaging"] and r["kind"] in kinds)
for k, x in low.items():
    if x: out[f"New{k}Cheap"], out[f"New{k}Known"] = pct(sum(x), len(x)), pct(sum(both[k]), len(x)); assert PARTIAL or num(len(x)) == out[f"New{k}N"]
# Faults inside vLLM when only the receiver checks (scripts/droplet/receiver_faults.sh)
got = {}
for m in SERVED:
    b = R / "vllm" / f"{m}_faults"; read = lambda p: json.load(open(f"{b}_{p}.json"))["outputs"]; steps = lambda p, e: [x for x in map(json.loads, open(f"{b}_{p}.json.steps")) if x.get("event") == e and not x.get("attempt")][8:]
    for f in ("clean", "project", "ulp", "encode", "decode", "table"):
        if len(files(f"{b}_receiver_{f}_decode.json", f"{b}_receiver_clean_decode.json", f"{b}_none_clean_prefill.json")) < 3: continue
        seen_ok, text_, good, again = [x["ok"] for x in steps(f"receiver_{f}_decode", "receive")], read(f"receiver_{f}_decode"), read("receiver_clean_decode"), read("none_clean_prefill"); assert len(seen_ok) == len(text_) == len(good)
        want = again if f != "decode" else good                                  # refused for good: computed again; a fault in its own conversion: converted again
        g = got.setdefault(f, dict(N=0, Caught=0, Wrong=0, PassedChanged=0)); g["N"] += len(text_); g["Caught"] += seen_ok.count(False); g["Wrong"] += sum(x != y for x, y, ok in zip(text_, want, seen_ok) if not ok); g["PassedChanged"] += sum(x != y for x, y, ok in zip(text_, good, seen_ok) if ok)
    if len(files(f"{b}_kvwitness_table_prefill.json.steps", f"{b}_none_table_decode.json")) == 2:
        g = got["table"]; g["Sender"] = g.get("Sender", 0) + sum(not x["ok"] for x in steps("kvwitness_table_prefill", "send")); g["Open"] = g.get("Open", 0) + sum(x != y for x, y in zip(read("none_table_decode"), read("none_clean_decode")))
for f, g in got.items(): out |= {f"Rcv{f.title()}{k}": num(v) for k, v in (g | dict(Passed=g["N"] - g["Caught"])).items()}
if got: out["RcvAgain"] = num(sum(g["Caught"] for f, g in got.items() if f != "decode")); out["RcvAgainWrong"] = num(sum(g["Wrong"] for g in got.values())); assert out["RcvAgainWrong"] == "0" and all(got[f]["Caught"] == 0 for f in ("clean", "ulp") if f in got)      # the paper says that every refused prompt gave the right text
val = lambda t: int(t.replace("{,}", ""))
bad = [out[f"Rcv{f}{k}"] for k in ("Passed", "PassedChanged") for f in ("Project", "Encode", "Decode", "Table") if f"Rcv{f}{k}" in out]
if len(bad) == 8: out["RcvAllPassed"], out["RcvAllChanged"] = num(sum(map(val, bad[:4]))), num(sum(map(val, bad[4:]))); out["RcvAllShare"] = f"{100 * sum(map(val, bad[4:])) / sum(map(val, bad[:4])):.0f}"      # the four kinds of fault together
# Only the receiver checks (serve.py with KVW_FOURTH=receiver)
bare_s, bare_r, bare_p, bare_all = [], [], [], []
for k, m in MODELS.items():
    b = R / "vllm_receiver" / f"{m}_t2048"
    if len(files(f"{b}_plain.json", f"{b}_prefill.json", f"{b}_decode.json")) < 3: continue
    s, r = speed.paired(f"{b}_prefill.json", fourth="receiver"), speed.paired(f"{b}_decode.json", fourth="receiver"); q = json.load(open(f"{b}_plain.json"))["median_ms"]; bare_s.append(s["receiver"][0]); bare_r.append(r["receiver"][0]); bare_p.append(100 * s["receiver"][0] / q); bare_all.append(100 * s["kvwitness"][0] / q); out[k + "Bare"], out[k + "All"] = f"{bare_p[-1]:.1f}", f"{bare_all[-1]:.1f}"
if bare_s: (out["BareSendLow"], out["BareSendHigh"]), (out["BareRecvLow"], out["BareRecvHigh"]), (out["BareLow"], out["BareHigh"]), (out["AllLow"], out["AllHigh"]) = span(bare_s), span(bare_r), span(bare_p), span(bare_all)      # both kinds of sender, timed in the same run
# Severe damage, above a KL divergence of 1: what the tag of the receiver and the other sets of checks miss
stay = [r for r in lasting_rows("_seed1") if r["damaging"] and r["kl"] > 1]
out |= dict(NewHugeN=num(len(stay)), NewHugeEndMiss=num(sum(not r["end"] for r in stay)), NewHugeFullMiss=num(sum(not r["full"] for r in stay)))
assert PARTIAL or out["HugeFullMiss"] == out["NewHugeFullMiss"] == "0"           # as the paper says
other = [r for r in hurt if r["site"] == SITES["Other"]]; out["OtherEndN"] = num(sum(r["tag_end"] for r in other)); assert PARTIAL or all(r["receive"] >= 1e9 for r in other if r["tag_end"])      # seen only as an overflow or NaN
one = [speed.steps(str(p))["checksum"]["digest"] for p in files(*(R / "vllm" / f"{m}_t2048_prefill_steps.json" for m in MODELS.values()))]
if one: out["DigestLow"], out["DigestHigh"] = span(one)                          # one digest at the sender, the transfer checksum alone
contact = ROOT / "paper" / "contact.txt"                                     # local file, not in the repository
out["Contact"] = contact.read_text(encoding="utf-8").strip() if contact.exists() else ""
if not PARTIAL: assert out["ChainFull"] == out["NewLastFull"]                 # the abstract gives one number for both
if PARTIAL and (ROOT / "paper" / "main.tex").exists():
    for k in set(re.findall(r"\\((?!IEEE)[A-Z][A-Za-z]+)\b", (ROOT / "paper" / "main.tex").read_text(encoding="utf-8"))) - set(out) - {"ClassError", "Contact"}: out[k] = "TBD"
(ROOT / "paper" / "numbers.tex").write_text("% written by paper/make_numbers.py\n" + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in out.items()), encoding="utf-8", newline="\n")
if __name__ == "__main__": print(json.dumps(out, indent=1))
