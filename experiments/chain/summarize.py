"""Judge complete chains of protection on the rows of chain.py.

    checksum    digest of the payload, as in serving systems today: blind to everything here, since all faults strike before or after it
    abft        a checksum on the K and V projections, then the digest of the payload
    twice       everything between projection and payload, and the receiver's conversion, is done twice and compared, then the digest.
                By construction it finds every change by a fault that does not repeat, and nothing that does
    simple      range, norm and zero checks on the cached entry
    kvwitness   tag on the cached entry, comparison after encoding, digest of the decoded values, tag again at the receiver
    +layers     the same, and the tag check on every other linear layer
    tag_end     only one check of the tag, at the receiver, after everything

Usage: python summarize.py results/chain/*.json
"""
import json, sys
from collections import defaultdict

BF16, MX, KL = 8.0, 12.0, 0.01


def load(path):
    d = json.load(open(path)); rows = [dict(zip(d["columns"], r)) for r in d["rows"]]
    floor = {c["prompt"]: max([KL] + [k for k, _ in c["reruns"]]) for c in d["clean"]}
    for r in rows:
        r["damaging"] = r["kl"] > floor[r["prompt"]]; r["first_rule"] = r["kl"] > KL or r["top1"]; r["changed"] = r["kl"] > 0
    return d, rows


def seen(r):
    tag, late = r["tag"] > BF16, r["site"] == "decode"
    k = tag or r["compare"] or (late and r["changed"]) or r["receive"] > MX
    return dict(abft=r["abft"] > BF16, simple=r["simple"], kvwitness=k, layers=k or r["upstream"] > BF16, tag_end=r["receive"] > MX)


def table(rows, by, rule="damaging"):
    t = defaultdict(lambda: defaultdict(int))
    for r in rows:
        if r[rule]:
            c = t[by(r)]; c["n"] += 1
            for k, v in seen(r).items(): c[k] += v
    return t


if __name__ == "__main__":
    every = []
    for p in sys.argv[1:]:
        d, rows = load(p); every += rows; c = d["clean"]
        print(f"\n{p}: {len(rows)} faults, {len(c)} prompts; reruns above KL 0.01: {sum(k > KL for x in c for k, _ in x['reruns'])}, meeting the first rule: {sum(k > KL or t for x in c for k, t in x['reruns'])} of {sum(len(x['reruns']) for x in c)}; simple checks alarm on {sum(x['simple'] for x in c)} clean prompts")
    names = ("abft", "simple", "kvwitness", "layers", "tag_end")
    for title, by, rule in (("site, damaging", lambda r: r["site"], "damaging"), ("site, first rule", lambda r: r["site"], "first_rule"), ("site and kind, damaging", lambda r: (r["site"], r["kind"]), "damaging"), ("span, damaging, sender sites", lambda r: (r["site"], r["span"]), "damaging")):
        print(f"\n{title:42s}{'n':>7s}" + "".join(f"{n:>11s}" for n in names))
        for k, c in sorted(table(every, by, rule).items()): print(f"{str(k):42s}{c['n']:7d}" + "".join(f"{100 * c[n] / c['n']:11.1f}" for n in names))
