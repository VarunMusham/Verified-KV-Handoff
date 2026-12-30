"""Prefill and decode in two processes, joined by a TCP socket, with and without verification.

The same requests and the same transient faults go through three set-ups:
    none       convert and send
    checksum   convert, digest the bytes, send, compare digests (what transfer checksums do today)
    kvwitness  the library's seal() and unseal(), unchanged
Requests take turns through six faults in the projection output, five in the converter and, on the receiving side,
the same six in the values it has just decoded, after the digest was checked. A transfer fault is one flipped bit.
A detected fault triggers recovery: recompute the prefill (compute), convert again (convert) or resend (transfer; also
receive, followed by a full recompute if it fails again).
Faults hit the first attempt only. Both processes share one GPU and the loopback interface, so this shows behaviour and
recovery; it does not measure a real network.
"""
import argparse, json, random, socket, statistics, struct, sys, time
from pathlib import Path

import torch
import torch.multiprocessing as mp
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from kvwitness import FORMATS, IntegrityError, Record, TagMaker, conversion_ok, digest, handoff, mx_decode, mx_encode, rope_check_vectors, score, seal, tag_vectors, unseal  # noqa: E402

FMT, F, LIMITS, SPAN = "MXFP8", FORMATS["MXFP8"], {"BF16": 8.0, "MXFP8": 12.0}, 32
SETUPS, FAULTS = ("none", "checksum", "kvwitness"), ("clean", "compute", "convert", "transfer", "receive")
VALUES = ("one_bit", "zero_lane", "zero_block", "stale", "stuck_lane", "swapped")
CONVERT = ("scale_off", "scale_stale", "codes_zeroed", "blocks_swapped", "stuck_bit")
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def draw(rng, D, i):
    """Everything that defines one fault, as plain numbers, so that it can be sent to the other process."""
    b = rng.randrange(D // 32)
    return dict(values=VALUES[i % len(VALUES)], convert=CONVERT[i % len(CONVERT)], block=b, other=(b + 1) % (D // 32), lane=rng.randrange(32),
                bit=rng.randrange(15), code_bit=rng.randrange(8), row=rng.randrange(SPAN), col=rng.randrange(D), off=rng.choice((-3, -2, -1, 1, 2, 3)))


def corrupt_values(x, donor, f):
    """x, donor [SPAN, D] in BF16."""
    if f["values"] == "stale": return donor.clone()
    x = x.clone(); raw = x.view(torch.int16); cut = lambda b: slice(32 * b, 32 * b + 32)
    if f["values"] == "one_bit": raw[f["row"], f["col"]] ^= 1 << f["bit"]
    elif f["values"] == "zero_lane": x[:, f["lane"]::32] = 0
    elif f["values"] == "zero_block": x[:, cut(f["block"])] = 0
    elif f["values"] == "stuck_lane": raw[:, f["lane"]::32] |= 1 << f["bit"]
    else: a, b = x[:, cut(f["block"])].clone(), x[:, cut(f["other"])].clone(); x[:, cut(f["block"])], x[:, cut(f["other"])] = b, a
    return x


def corrupt_conversion(codes, scales, f):
    """codes [SPAN, D], scales [SPAN, D / 32], changed in place."""
    b, cut = f["block"], lambda b: slice(32 * b, 32 * b + 32)
    if f["convert"] == "scale_off": scales[:, b] = (scales[:, b].int() + f["off"]).clamp(0, 254).to(torch.uint8)
    elif f["convert"] == "scale_stale": scales[:, b] = scales[:, b].roll(1)
    elif f["convert"] == "codes_zeroed": codes[:, cut(b)] = 0
    elif f["convert"] == "blocks_swapped": x = codes[:, cut(b)].clone(); codes[:, cut(b)] = codes[:, cut(f["other"])]; codes[:, cut(f["other"])] = x
    else: codes[:, f["lane"]::32] |= 1 << f["code_bit"]


def sync():
    if DEV == "cuda": torch.cuda.synchronize()


def send(sock, head, blobs=()):
    b = json.dumps({**head, "sizes": [len(x) for x in blobs]}).encode()
    sock.sendall(struct.pack("<I", len(b)) + b)
    for x in blobs: sock.sendall(x)


def recv_exact(sock, n):
    buf = bytearray(n); view = memoryview(buf)
    while view:
        k = sock.recv_into(view)
        if not k: raise ConnectionError("peer closed the connection")
        view = view[k:]
    return buf


def recv(sock):
    head = json.loads(recv_exact(sock, struct.unpack("<I", recv_exact(sock, 4))[0]))
    return head, [recv_exact(sock, n) for n in head["sizes"]]


def load(a):
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to(DEV).eval()
    cos, sin = model.model.rotary_emb(torch.zeros(1, 1, device=DEV), torch.arange(a.prompt, device=DEV)[None])
    c = model.config; D = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    if a.compile:                                                           # the library calls these through its module
        enc, dec, ok = torch.compile(lambda x: mx_encode(x, F)), torch.compile(lambda c, s: mx_decode(c, s, F)), torch.compile(lambda x, c, s: conversion_ok(x, c, s, F))
        handoff.score = torch.compile(score); handoff.mx_encode = lambda x, f: enc(x)
        handoff.mx_decode = lambda c, s, f: dec(c, s); handoff.conversion_ok = lambda x, c, s, f: ok(x, c, s)
    return model, c.num_hidden_layers, c.num_key_value_heads, D, (rope_check_vectors(cos[0], sin[0]), tag_vectors(D, DEV))


@torch.no_grad()
def prefill_worker(a, port, prompts):
    model, L, H, D, check = load(a); P = a.prompt; state = dict(tag=False, fault=None, grab=None)
    tags, plain_encode = {}, handoff.mx_encode
    for l, layer in enumerate(model.model.layers):
        for j, p in enumerate((layer.self_attn.k_proj, layer.self_attn.v_proj)):
            def hook(_m, inp, out, l=l, j=j, make=TagMaker(p.weight, p.bias, H)):
                if state["tag"]: tags[l, j] = make(inp[0])[0]
                if state["grab"] == (l, j): state["raw"] = out.clone()
                f = state["fault"]
                if f and f["at"] == (l, j):
                    out = out.clone(); s = slice(f["t"], f["t"] + SPAN), slice(f["h"] * D, (f["h"] + 1) * D)
                    out[(0,) + s] = corrupt_values(out[(0,) + s], f["donor"][(0,) + s], f["what"]); return out
            p.register_forward_hook(hook)

    def prefill(i, tag):
        state["tag"] = tag; r = model(prompts[i][None].to(DEV), use_cache=True, logits_to_keep=1); state["tag"] = False
        kv = [torch.stack([getattr(x, n)[0] for x in r.past_key_values.layers]).contiguous() for n in ("keys", "values")]
        return kv, [torch.stack([tags[l, j] for l in range(L)]) for j in (0, 1)] if tag else None, int(r.logits[0, -1].argmax())

    def serve(sock, setup, kind, i):
        rng = random.Random(f"{kind}-{i}"); l, j, h, t = rng.randrange(L), rng.randrange(2), rng.randrange(H), rng.randrange(P - SPAN + 1)
        what, spot, bit = draw(rng, D, i), rng.random(), 1 << rng.randrange(8)
        pending = {kind} - {"clean"}; caught = []; donor = None
        if kind == "compute":
            state["grab"] = (l, j); prefill((i + 1) % len(prompts), False); state["grab"] = None; donor = state["raw"]

        def encode(x, f):
            codes, scales = plain_encode(x, F); encode.calls += 1
            if "convert" in pending and encode.calls == j + 1:
                pending.discard("convert"); codes, scales = codes.clone(), scales.clone(); corrupt_conversion(codes[l, h, t:t + SPAN], scales[l, h, t:t + SPAN], what)
            return codes, scales
        encode.calls = 0; handoff.mx_encode = encode; sync(); start = time.perf_counter(); need = "prefill"
        while True:
            if len(caught) > 3: raise RuntimeError(f"{setup}/{kind} request {i} keeps failing: {caught}")
            if need == "prefill":
                if "compute" in pending: state["fault"] = dict(at=(l, j), h=h, t=t, donor=donor, what=what); pending.discard("compute")
                kv, tg, first = prefill(i, setup == "kvwitness"); state["fault"] = None
            if need in ("prefill", "encode"):
                try:
                    if setup == "kvwitness":
                        sealed = [seal(x, g, c, LIMITS, FMT) for x, g, c in zip(kv, tg, check)]
                        parts = [t for p, r in sealed for t in (*p, r.tags)]; recs = [dict(version=r.version, fmt=r.fmt, shape=r.shape, digest=str(r.digest)) for _, r in sealed]
                    else:
                        enc = [encode(x, F) for x in kv]; parts = [t for p in enc for t in p]
                        recs = [dict(shape=x.shape, digest=str(digest(*p)) if setup == "checksum" else None) for x, p in zip(kv, enc)]
                except IntegrityError as e:
                    caught.append(e.stage); need = "prefill" if e.stage == "compute" else "encode"; continue
                blobs = [t.cpu().numpy().tobytes() for t in parts]
            wire = blobs
            if "transfer" in pending:                                       # one bit flipped after the digest was taken
                pending.discard("transfer"); wire = list(blobs); n = j * (len(blobs) // 2); b = bytearray(wire[n]); b[int(spot * len(b))] ^= bit; wire[n] = bytes(b)
            late = dict(n=j, l=l, h=h, t=t, what=what) if "receive" in pending else None; pending.discard("receive")
            send(sock, dict(op="kv", setup=setup, start=start, first=first, records=recs, fault=late), wire)
            ack, _ = recv(sock)
            if ack["ok"]: return dict(fault=dict(compute=what["values"], receive=what["values"], convert=what["convert"]).get(kind, kind), caught=caught, ms=ack["ms"], digest=ack["digest"])
            caught.append(ack["stage"]); need = "send" if ack["stage"] == "transfer" or caught.count("receive") == 1 else "prefill"

    with socket.create_connection(("127.0.0.1", port), timeout=600) as sock:
        for s in SETUPS:                                                    # warm up, including compilation
            for k in FAULTS: r = serve(sock, s, k, 0); print("warm-up", s, k, r["caught"], f"{r['ms']:.0f} ms", flush=True)
        send(sock, dict(op="drop")); recv(sock); ids = list(range(a.requests)); out = {}
        if a.timing:                                                        # fault-free, alternating set-ups so that drift hits all of them
            ms = {s: [] for s in SETUPS}
            for i in ids:
                for k in range(3): s = SETUPS[(i + k) % 3]; ms[s].append(serve(sock, s, "clean", i)["ms"])
                send(sock, dict(op="drop")); recv(sock)
            send(sock, dict(op="stop")); return save_timing(a, ms)
        for g in range(0, len(ids), a.group):
            for setup in SETUPS:
                for kind in FAULTS:
                    rows = [serve(sock, setup, kind, i) for i in ids[g:g + a.group]]
                    send(sock, dict(op="decode")); texts = recv(sock)[0]["tokens"]
                    out.setdefault(f"{setup}/{kind}", []).extend({**r, "tokens": t} for r, t in zip(rows, texts))
            print(f"requests {g + len(rows)}/{len(ids)}", flush=True)
        send(sock, dict(op="stop")); report(a, out)


def save_timing(a, ms):
    base = ms["checksum"]; extra = {s: [x - y for x, y in zip(v, base)] for s, v in ms.items()}
    q = lambda v: [round(x, 2) for x in statistics.quantiles(v, n=4)]
    out = dict(model=a.model, prompt=a.prompt, requests=a.requests, compiled=a.compile, format=FMT, ms_quartiles={s: q(v) for s, v in ms.items()},
               extra_ms_over_checksum_quartiles={s: q(v) for s, v in extra.items() if s != "checksum"},
               extra_pct_over_checksum=round(100 * statistics.median(extra["kvwitness"]) / statistics.median(base), 2), ms=ms)
    commit = ROOT / "COMMIT"; out["commit"] = commit.read_text().strip() if commit.exists() else None
    d = ROOT / "results" / "demo"; d.mkdir(parents=True, exist_ok=True); hw = torch.cuda.get_device_name(0) if DEV == "cuda" else "cpu"
    (d / f"{a.model.split('/')[-1]}_{'mi300x' if 'MI300X' in hw else DEV}_timing_p{a.prompt}.json").write_text(json.dumps(out) + "\n", newline="\n")
    print(json.dumps({k: v for k, v in out.items() if k != "ms"}), "\nTIMING_DONE", flush=True)


def report(a, out):
    ref = out["none/clean"]; cells = {}
    for name, rows in out.items():
        cells[name] = dict(requests=len(rows), detected=sum(bool(r["caught"]) for r in rows), stages=sorted({s for r in rows for s in r["caught"]}),
                           reached_by_fault={k: sum(r["digest"] != q["digest"] for r, q in zip(rows, ref) if r["fault"] == k) for k in sorted({r["fault"] for r in rows})},
                           corrupted_reached_decode=sum(r["digest"] != q["digest"] for r, q in zip(rows, ref)),
                           outputs_changed=sum(r["tokens"] != q["tokens"] for r, q in zip(rows, ref)),
                           median_ms=round(statistics.median(r["ms"] for r in rows), 1), max_ms=round(max(r["ms"] for r in rows), 1))
        print(name, json.dumps(cells[name]), flush=True)
    commit = ROOT / "COMMIT"; hw = torch.cuda.get_device_name(0) if DEV == "cuda" else "cpu"
    d = ROOT / "results" / "demo"; d.mkdir(parents=True, exist_ok=True)
    (d / f"{a.model.split('/')[-1]}_{'mi300x' if 'MI300X' in hw else DEV}.json").write_text(json.dumps(dict(
        commit=commit.read_text().strip() if commit.exists() else None, model=a.model, hardware=hw, format=FMT, limits=LIMITS, prompt=a.prompt,
        new_tokens=a.new, group=a.group, compiled=a.compile, ms="prefill start to verified cache on the decoder, including recovery", cells=cells, requests=out)) + "\n", newline="\n")
    print("DEMO_DONE", flush=True)


@torch.no_grad()
def decode_worker(a, port_queue):
    model, L, H, D, check = load(a); held = []; plain_decode = handoff.mx_decode; now = dict(fault=None, n=0); last = {}

    def decode(codes, scales, f):
        """The converter, with a fault in its output when one is due."""
        v, step = plain_decode(codes, scales, f); n, e = now["n"], now["fault"]
        if e and e["n"] == n:
            v = v.clone(); s = (e["l"], e["h"], slice(e["t"], e["t"] + SPAN)); x = v[s].to(torch.bfloat16)
            v[s] = corrupt_values(x, last[n][s] if n in last else x.roll(1, 0), e["what"]).to(v.dtype)
        return v, step
    handoff.mx_decode = decode
    with socket.create_server(("127.0.0.1", 0)) as srv:
        port_queue.put(srv.getsockname()[1]); sock, _ = srv.accept()
    with sock:
        while True:
            m, blobs = recv(sock)
            if m["op"] == "stop": return
            if m["op"] == "drop": held.clear(); send(sock, dict(ok=True)); continue
            if m["op"] == "decode": send(sock, dict(tokens=generate(a, model, held, L))); held.clear(); continue
            step = 3 if m["setup"] == "kvwitness" else 2; kv = []; now["fault"] = m["fault"]
            try:
                for n, r in enumerate(m["records"]):
                    now["n"] = n; shape = tuple(r["shape"]); b = blobs[n * step:(n + 1) * step]
                    codes, scales = (torch.frombuffer(x, dtype=torch.uint8).to(DEV) for x in b[:2]); codes, scales = codes.view(shape), scales.view(*shape[:-1], D // 32)
                    if step == 3:
                        tags = torch.frombuffer(b[2], dtype=torch.float32).to(DEV).view(*shape[:-1], 2)
                        kv.append(unseal((codes, scales), Record(r["version"], r["fmt"], shape, tags, int(r["digest"])), check[n], LIMITS))
                    else:
                        if r["digest"] and digest(codes, scales) != int(r["digest"]): raise IntegrityError("transfer", 1)
                        kv.append(handoff.mx_decode(codes, scales, F)[0].to(torch.bfloat16))
            except IntegrityError as e:
                send(sock, dict(ok=False, stage=e.stage)); continue
            sync(); ms = (time.perf_counter() - m["start"]) * 1e3           # one clock: both processes are on one machine
            held.append((kv, m["first"])); last.update(enumerate(kv)); send(sock, dict(ok=True, ms=ms, digest=str(digest(*kv))))


def generate(a, model, held, L):
    keys, vals = (torch.stack([kv[n] for kv, _ in held], 1) for n in (0, 1))    # [L, B, H, T, D]
    cache = DynamicCache()
    for l in range(L): cache.update(keys[l], vals[l], l)
    tok = torch.tensor([[f] for _, f in held], device=DEV); out = [tok]
    for i in range(a.new - 1):
        tok = model(tok, past_key_values=cache, position_ids=torch.full_like(tok, a.prompt + i)).logits[:, -1:].argmax(-1); out.append(tok)
    return torch.cat(out, 1).tolist()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B"); ap.add_argument("--prompt", type=int, default=1024); ap.add_argument("--new", type=int, default=64)
    ap.add_argument("--requests", type=int, default=200); ap.add_argument("--group", type=int, default=25); ap.add_argument("--compile", action="store_true")
    ap.add_argument("--timing", action="store_true", help="fault-free timing only, alternating the set-ups")
    a = ap.parse_args()
    ids = AutoTokenizer.from_pretrained(a.model)((ROOT / "data" / "corpus.txt").read_text(encoding="utf-8", errors="ignore"), return_tensors="pt").input_ids[0]
    g = torch.Generator().manual_seed(0)
    prompts = torch.stack([ids[i:i + a.prompt] for i in torch.randint(len(ids) - a.prompt, (a.requests,), generator=g).tolist()])
    ctx = mp.get_context("spawn"); q = ctx.Queue(); dec = ctx.Process(target=decode_worker, args=(a, q), daemon=True); dec.start()
    pre = ctx.Process(target=prefill_worker, args=(a, q.get(timeout=300), prompts), daemon=True); pre.start(); pre.join(); dec.join(30)
    sys.exit(pre.exitcode or 0)
