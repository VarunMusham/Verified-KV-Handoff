"""KVWitness inside vLLM: a KV connector that hands the cache of a prefill server to a decode server through shared memory.

It extends vLLM's own ExampleConnector, which decides what to store and load, and replaces how. The bytes go through one pool of
shared memory that both servers register with the GPU, so that they are copied by its DMA engines, as a network card would. Modes, set by
kv_connector_extra_config["mode"], send the same MXINT8 payload:
    none        no check
    checksum    a digest of the payload, as serving systems do today
    kvwitness   tag check, comparison after conversion and record at the sender; value digest and tag check at the receiver
Tags are made while each K and V projection runs. At the end of the forward pass those of all layers move together into a buffer with
the same slots as vLLM's paged KV memory, so they follow batching. A sender whose check fails publishes nothing, so the decode server finds no entry and prefills the prompt itself. A
receiver reads and converts again, up to three times, and then reports the blocks to vLLM as failed. Where a norm follows the key projection
(Qwen3), the key is also checked before the norm, since the norm can hide an error by shrinking the key and its tag alike.
    layers      the same, and every other linear layer of the prefill is checked
    cycle       these four, one per request and in a new order for every four requests, so that they can be compared within one server
Eager execution is needed, because the tags are made by a wrapper around the projections.
"""
import ctypes, json, math, mmap, os, random, sys, time
from pathlib import Path

import torch
from vllm.distributed.kv_transfer.kv_connector.v1.example_connector import ExampleConnector
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.layers import linear as vllm_linear
from vllm.model_executor.layers import rotary_embedding

ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments" / "demo")]
from handoff_demo import CONVERT, VALUES, corrupt_conversion, corrupt_values, draw  # noqa: E402
from kvwitness import FORMATS, TagMaker, conversion_ok, mx_decode, mx_encode, noise_code, score, tag_vectors  # noqa: E402
from kvwitness import handoff  # noqa: E402
from kvwitness.tag import LASTING, apply_rope, lasting  # noqa: E402

F, LIMIT, LIMIT_MX, GROUP = FORMATS["MXINT8"], 8.0, 12.0, 512
MODES = "none", "checksum", "kvwitness", os.environ.get("KVW_FOURTH", "layers")     # "receiver": the sender only makes the record, the receiver only checks the tag, in each token and over all tokens
STATE = dict(on=False, bare=False, layers=False, buffer=None, worst=None, plan=None, pending=[], slots=None, eps=None, before=None)
kernel = torch.compile(handoff.sum_words, dynamic=True)
digest_tensor = lambda *x: handoff.digest_tensor(*x, kernel=kernel)
f_check = torch.compile(lambda x, t, w, r=2: score(x, t, w, roundings=r).amax())
f_encode = torch.compile(lambda x: mx_encode(x, F))
f_decode = torch.compile(lambda c, s: mx_decode(c, s, F)[0].to(torch.bfloat16))


@torch.compile
def f_send(x, c, s, w, roundings):
    """Compare the payload with the original; also give the values the receiver must obtain and the expected noise."""
    v, step = mx_decode(c, s, F)
    return conversion_ok(x, c, s, F).all(), v.to(torch.bfloat16), noise_code(x, w, step, roundings)


@torch.compile
def f_receive(c, s, t, w, noise):
    v = mx_decode(c, s, F)[0].to(torch.bfloat16)
    return v, score(v, t, w, noise=noise).amax()


@torch.compile
def f_noise(x, c, s, w, roundings): return noise_code(x, w, mx_decode(c, s, F)[1], roundings)


@torch.compile
def f_receive_all(c, s, t, w, noise):
    v = mx_decode(c, s, F)[0].to(torch.bfloat16); z = score(v, t, w, noise=noise)
    return v, z.amax(), lasting(z).amax()


@torch.compile
def f_scores(v, t, w, noise): z = score(v, t, w, noise=noise); return z.amax(), lasting(z).amax()


@torch.compile
def f_scale(raw, eps): return torch.rsqrt(raw.float().square().mean(-1, keepdim=True) + eps)


@torch.compile
def f_before(raw, tags, u, eps):
    """Keys before their norm, [L, T, H, D]: the highest score of each token, and the factor by which the norm scales each key."""
    return score(raw, tags, u).amax((0, 2)), torch.rsqrt(raw.float().square().mean(-1, keepdim=True) + eps)


def _wrap_linear(cls):
    plain = cls.forward
    def forward(self, input_):
        result = plain(self, input_)
        if not (STATE["on"] or STATE["plan"]) or not is_forward_context_available(): return result
        out = result[0] if isinstance(result, tuple) else result; plan = STATE["plan"]
        if plan and isinstance(self, vllm_linear.QKVParallelLinear) and f"layers.{plan['layer']}." in self.prefix and out.shape[0] >= plan["token"] + 96:   # a prompt, not a generated token
            n = 2 * self.num_kv_heads * self.v_head_size; col = out.shape[-1] - n + (plan["kv"] * self.num_kv_heads + plan["head"]) * self.v_head_size
            s = slice(plan["token"], plan["token"] + 32), slice(col, col + self.v_head_size)
            if plan["values"] == "ulp": out[plan["token"] + plan["row"] % 32, col + plan["col"] % self.v_head_size].view(torch.int16).bitwise_xor_(1)   # a control: one rounding step in one value
            else: out[s] = corrupt_values(out[s], out[plan["token"] + 64:][:32, s[1]], plan)
        if not STATE["on"]: return result
        if isinstance(self, vllm_linear.QKVParallelLinear):
            H, D = self.num_kv_heads, self.v_head_size; q = out.shape[-1] - 2 * H * D
            norm = self.__dict__.get("key_norm")
            if not hasattr(self, "kvw"):
                w, bias, gain = self.weight[q:], getattr(self, "bias", None), None; b = None if bias is None else bias[q:]
                if norm is not None:                                        # keys with the gain of their norm, values, and keys once more without it
                    w = torch.cat((w, w[:H * D])); b = None if b is None else torch.cat((b, b[:H * D])); gain = torch.cat((norm.weight.float().expand(H, D), torch.ones(2 * H, D, device=out.device)))
                self.kvw = TagMaker(w, b, w.shape[0] // D, gain); self.kvw_index = int(self.prefix.split("layers.")[1].split(".")[0])
            if self.kvw_index == 0:
                context = get_forward_context().attn_metadata; STATE.update(pending=[], slots=next(iter(context.values())).slot_mapping[: out.shape[0]], eps=None if norm is None else norm.variance_epsilon)
            if STATE["buffer"] is not None: STATE["pending"].append((self.kvw(input_), None if norm is None else out[:, q:q + H * D].unflatten(-1, (H, D)).clone()))
        if STATE["layers"] and out.shape[-1] % GROUP == 0:
            if not hasattr(self, "kvw_all"): bias = getattr(self, "bias", None); self.kvw_all = TagMaker(self.weight, bias, out.shape[-1] // GROUP)
            z = f_check(out.unflatten(-1, (-1, GROUP)), self.kvw_all(input_).transpose(0, 1), tag_vectors(GROUP, out.device))
            STATE["worst"] = z if STATE["worst"] is None else torch.maximum(STATE["worst"], z)
        return result
    cls.forward = forward


def finish_tags(pending, eps, u):
    """Tags of all layers, [L, T, 2H, 2], from what each projection left behind. Keys that are normalised are checked and scaled here, once
    for all layers; the second result is then the highest score of each token before the norm."""
    tags = torch.stack([t for t, _ in pending]).transpose(1, 2)
    if eps is None: return tags, None
    raw = torch.stack([k for _, k in pending]); H = raw.shape[2]; before, scale = (None, f_scale(raw, eps)) if STATE["bare"] else f_before(raw, tags[:, :, 2 * H:], u, eps)
    tags = tags[:, :, :2 * H]; tags[:, :, :H] *= scale
    return tags, before


def _wrap_attention(cls):
    """Tell the projection about the norm that follows it, which changes the tag of a key."""
    plain = cls.forward
    def forward(self, *args, **kwargs):
        self.qkv_proj.__dict__["key_norm"] = self.k_norm; return plain(self, *args, **kwargs)
    cls.forward = forward


def open_pool(path, size=None):
    """Shared memory that the GPU can reach directly, as a tensor of bytes."""
    if size and not os.path.exists(path):
        with open(path, "wb") as f: os.posix_fallocate(f.fileno(), 0, size)
    with open(path, "r+b") as f: m = mmap.mmap(f.fileno(), 0)
    x = torch.frombuffer(m, dtype=torch.uint8); torch.cuda.init()
    hip = ctypes.CDLL(next(l.split()[-1] for l in open("/proc/self/maps") if "libamdhip64" in l)); hip.hipHostRegister.argtypes = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint
    code = hip.hipHostRegister(x.data_ptr(), x.numel(), 0); assert code == 0, f"hipHostRegister returned {code}"
    return x


class KVWitnessConnector(ExampleConnector):
    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config=vllm_config, role=role, kv_cache_config=kv_cache_config)
        get = self._kv_transfer_config.get_from_extra_config
        self.mode, self.log, self.bad, self.fault = get("mode", "kvwitness"), get("log", ""), set(), get("fault", ""); self.count = 0
        self.timing, self.tables = get("timing", False), {}
        self.producer = role.name == "WORKER" and self._kv_transfer_config.is_kv_producer; self.sent = 0
        if self.producer:
            from vllm.model_executor.models.qwen3 import Qwen3Attention
            for cls in (vllm_linear.ColumnParallelLinear, vllm_linear.RowParallelLinear): _wrap_linear(cls)
            _wrap_attention(Qwen3Attention)
            self.prepare()

    def prepare(self):
        """Settle the mode and the fault of the next request, before its forward pass."""
        self.now = random.Random(self.sent // 4).sample(MODES, 4)[self.sent % 4] if self.mode == "cycle" else self.mode; self.sent += 1
        STATE.update(on=self.now in ("kvwitness", "layers", "receiver"), bare=self.now == "receiver", layers=self.now == "layers", worst=None)
        if self.fault in ("project", "ulp") and hasattr(self, "kv"): STATE["plan"] = self.draw()
        if self.fault == "table" and hasattr(self, "kv"): self.break_table()

    def draw(self):
        """The next fault, the same in every mode: one event in 32 tokens of one head."""
        rng = random.Random(f"vllm-{self.count}"); self.count += 1; H, D = self.layout()
        f = draw(rng, D, rng.randrange(len(VALUES))); f["convert"] = rng.choice(CONVERT)
        if self.fault == "ulp": f["values"] = "ulp"
        return f | dict(layer=rng.randrange(len(self.kv)), kv=rng.randrange(2), head=rng.randrange(H), token=rng.randrange(800))

    def break_table(self):
        """A defect that this server cannot see itself: its position table is wrong for the model and for its own checks alike.
        One bit of one column, one row or an offset from some position on, as in experiments/repeat/repeat.py."""
        rope = next(iter(rotary_embedding._ROPE_DICT.values())); rng = random.Random(f"table-{self.count}"); self.count += 1
        if not hasattr(self, "clean"): self.clean = rope.cos_sin_cache.clone(); assert self.clean.dtype == torch.bfloat16
        f = dict(values=rng.choice(("table_bit", "table_row", "table_shift")), bit=rng.randrange(15), col=rng.randrange(self.clean.shape[-1]), token=rng.randrange(16, 800), by=rng.choice((1, 2, 8, 32))); x, t, by = self.clean.clone(), f["token"], f["by"]
        if f["values"] == "table_bit": x.view(torch.int16)[:, f["col"]] ^= 1 << f["bit"]
        if f["values"] == "table_row": x[t] = self.clean[t + by]
        if f["values"] == "table_shift": x[t + by:] = self.clean[t:-by]
        rope.cos_sin_cache = x; self.tables.clear(); self.defect = f

    # worker side ------------------------------------------------------------------------------------------------------
    def register_kv_caches(self, kv_caches):
        self.kv = [kv_caches[n] for n in sorted(kv_caches, key=lambda n: int(n.split("layers.")[1].split(".")[0]))]
        H, D = self.layout(); get = self._kv_transfer_config.get_from_extra_config; pool = get("shared_storage_path", "") + "/pool"
        self.room = (len(self.kv) * 2 * H * (D + D // 32 * 4 + 9) * get("tokens", 0) // 4096 + 2) * 4096; self.roundings = 4 if "Qwen3" in str(self._vllm_config.model_config.architectures) else 2, 2
        if self.producer: os.makedirs(os.path.dirname(pool), exist_ok=True)
        self.pool = open_pool(pool, self.room * get("slots", 0) if self.producer else None)
        if self.producer: n = self.kv[0].shape[0] * self._block_size; STATE["buffer"], STATE["before"] = torch.zeros(len(self.kv), n, 2 * H, 2, device=self.kv[0].device), torch.zeros(n, device=self.kv[0].device)

        if self.producer and self.fault in ("project", "ulp"): STATE["plan"] = self.draw()
        if self.producer and self.fault == "table": self.break_table()

    def note(self, **x):
        if self.log:
            with open(self.log, "a") as f: f.write(json.dumps(x) + "\n")

    def split(self, request):
        s = request.slot_mapping.to(self.kv[0].device); return s // self._block_size, s % self._block_size, s

    def checks(self, n, D, device):
        """Tag vectors for keys at positions 0 .. n - 1, from the server's own table of cosines, and for values."""
        if n in self.tables: return self.tables[n]
        table = next(iter(rotary_embedding._ROPE_DICT.values())).cos_sin_cache[:n].squeeze(1).to(device).float(); c, s = table.chunk(2, -1)
        c, s = (torch.cat((x, x), -1) if x.shape[-1] == D // 2 else x for x in (c, s))
        u = tag_vectors(D, device); self.tables[n] = apply_rope(u.expand(n, -1, -1), c[:, None], s[:, None]) / (c * c + s * s)[:, None], u
        return self.tables[n]

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs): return

    def wait_for_save(self):
        if STATE["pending"]:
            D = self.layout()[1]; STATE["buffer"][:, STATE["slots"]], before = finish_tags(STATE["pending"], STATE["eps"], tag_vectors(D, self.kv[0].device)); STATE["pending"] = []
            if before is not None: STATE["before"][STATE["slots"]] = before
        meta = self._get_connector_metadata(); jobs = [r for r in meta.requests if r.is_store]
        for r in jobs if self.producer else (): self.send(r)

    def path(self, r): return self._generate_foldername_debug(r.token_ids, mm_hashes=r.mm_hashes, create_folder=True) + "/entry.pt"

    def clock(self, times, name):
        if self.timing: torch.cuda.synchronize(); times[name] = time.perf_counter()

    def send(self, r):
        t = {}; self.clock(t, "start"); b, o, slots = self.split(r)
        kv = self.gather(b, o); self.clock(t, "gather"); f = self.draw() if self.fault == "encode" else self.defect if self.fault == "table" else STATE["plan"]
        ok, tags, noise, value, checked = True, None, None, None, STATE["on"]
        if checked:
            tags = STATE["buffer"][:, slots].permute(0, 2, 1, 3); tags = torch.stack(tags.chunk(2, 1))     # [K/V, L, H, T, 2]
            w = self.checks(kv.shape[3], kv.shape[4], kv.device)
        if checked and not STATE["bare"]: z = torch.stack([f_check(kv[j], tags[j], w[j], self.roundings[j]) for j in (0, 1)]); self.clock(t, "tag_check")
        codes, scales = f_encode(kv); self.clock(t, "encode")
        if self.fault == "encode": at = f["kv"], f["layer"], f["head"], slice(f["token"], f["token"] + 32); codes, scales = codes.clone(), scales.clone(); corrupt_conversion(codes[at], scales[at], f)
        if STATE["bare"]: noise = torch.stack([f_noise(kv[j], codes[j], scales[j], w[j], self.roundings[j]) for j in (0, 1)]); self.last = None; self.clock(t, "noise")
        elif checked:
            x = [f_send(kv[j], codes[j], scales[j], w[j], self.roundings[j]) for j in (0, 1)]; self.clock(t, "compare")
            noise = torch.stack([y[2] for y in x]); value = digest_tensor(x[0][1], x[1][1], tags, noise)
            flags = torch.stack([z.amax(), x[0][0].float(), x[1][0].float(), STATE["before"][slots].amax(), *([STATE["worst"]] if STATE["worst"] is not None else [])]).tolist()
            ok = flags[0] <= LIMIT and flags[1] == flags[2] == 1 and max(flags[3:]) <= LIMIT; self.last = flags
        digest = digest_tensor(codes, scales) if self.now not in ("none", "receiver") else None; self.clock(t, "digest")
        parts = {k: v.contiguous() for k, v in dict(codes=codes, scales=scales, tags=tags, noise=noise, value=value, digest=digest).items() if v is not None}
        item = [(k, v.dtype, tuple(v.shape)) for k, v in parts.items()], (self.sent - 1) * self.room, torch.cat([v.reshape(-1).view(torch.uint8) for v in parts.values()])
        if ok:
            _, at, data = item; assert data.numel() <= self.room and at + self.room <= self.pool.numel(); self.pool[at:at + data.numel()].copy_(data)
            torch.save((item[0], at, data.numel()), self.path(r) + ".part"); os.replace(self.path(r) + ".part", self.path(r))
        self.clock(t, "write"); self.note(event="send", mode=self.now, fault=f, tokens=len(r.token_ids), ok=ok, scores=self.last if checked else None, ms=self.steps(t)); STATE["plan"] = None; self.prepare()

    def break_values(self, kv):
        f = self.draw(); at = f["layer"], f["head"], slice(f["token"], f["token"] + 32); x = kv[f["kv"]] = kv[f["kv"]].clone()
        x[at] = corrupt_values(x[at], x[f["layer"], f["head"], f["token"] + 64:][:32], f)

    def steps(self, t):
        k = list(t); return {b: round(1e3 * (t[b] - t[a]), 3) for a, b in zip(k, k[1:])}

    def start_load_kv(self, forward_context, **kwargs):
        for r in self._get_connector_metadata().requests:
            if not r.is_store: self.receive(r)

    def receive(self, r):
        for attempt in range(3):
            if self.attempt(r, attempt): return
        self.bad |= set(self.split(r)[0].tolist())

    def attempt(self, r, attempt):
        t = {}; self.clock(t, "start"); b, o, slots = self.split(r); p = self.path(r)
        parts, start, size = torch.load(p); data = self.pool[start:start + size].to(self.kv[0].device); x, at = dict.fromkeys(("tags", "digest")), 0
        for k, dtype, shape in parts: n = math.prod(shape) * dtype.itemsize; x[k] = data[at:at + n].clone().view(dtype).reshape(shape); at += n
        self.clock(t, "read")
        good, why, mode = True, None, ("none" if x["tags"] is None else "receiver") if x["digest"] is None else "checksum" if x["tags"] is None else "kvwitness"
        if mode == "checksum": good = bool(digest_tensor(x["codes"], x["scales"]) == x["digest"]); why = None if good else "transfer"; self.clock(t, "digest")
        if mode == "receiver":
            w = self.checks(x["codes"].shape[3], x["codes"].shape[4], x["codes"].device)
            if self.fault == "decode" and not attempt: kv = [f_decode(x["codes"][j], x["scales"][j]) for j in (0, 1)]; self.break_values(kv); y = [(kv[j], *f_scores(kv[j], x["tags"][j], w[j], x["noise"][j])) for j in (0, 1)]
            else: y = [f_receive_all(x["codes"][j], x["scales"][j], x["tags"][j], w[j], x["noise"][j]) for j in (0, 1)]
            kv = [z[0] for z in y]
            self.last = torch.stack([torch.maximum(y[0][i], y[1][i]) for i in (1, 2)]).tolist(); good = self.last[0] <= LIMIT_MX and self.last[1] <= LASTING; why = None if good else "tag"; self.clock(t, "decode_and_tag")
        elif mode == "kvwitness":
            w = self.checks(x["codes"].shape[3], x["codes"].shape[4], x["codes"].device)
            y = [f_receive(x["codes"][j], x["scales"][j], x["tags"][j], w[j], x["noise"][j]) for j in (0, 1)]; kv = [v for v, _ in y]
            if self.fault == "decode" and not attempt: self.break_values(kv)
            self.clock(t, "decode_and_tag"); same = digest_tensor(*kv, x["tags"], x["noise"]) == x["value"]; flags = torch.stack([same.float(), torch.maximum(y[0][1], y[1][1])]).tolist(); self.last = flags
            good = flags[0] == 1 and flags[1] <= LIMIT_MX
            if not good: why = "tag" if flags[0] == 1 else "decode" if bool(digest_tensor(x["codes"], x["scales"]) == x["digest"]) else "transfer"
            self.clock(t, "digest")
        else: kv = [f_decode(x["codes"][j], x["scales"][j]) for j in (0, 1)]; self.fault == "decode" and not attempt and self.break_values(kv); self.clock(t, "decode")
        if good: self.scatter(kv, b, o)
        self.clock(t, "scatter"); self.note(event="receive", mode=mode, tokens=len(r.token_ids), ok=good, why=why, attempt=attempt, scores=getattr(self, "last", None), ms=self.steps(t)); return good

    def get_block_ids_with_load_errors(self): bad, self.bad = self.bad, set(); return bad

    # layout of vLLM's KV memory ---------------------------------------------------------------------------------------
    def layout(self):
        c = self._vllm_config.model_config; H = c.get_num_kv_heads(self._vllm_config.parallel_config); return H, c.get_head_size()

    def gather(self, b, o):
        """vLLM keeps one layer as [blocks, H, tokens per block, K and V side by side] -> [K/V, L, H, T, D]."""
        x = torch.stack([y[b, :, o] for y in self.kv]).transpose(1, 2); return torch.stack(x.chunk(2, -1))

    def scatter(self, kv, b, o):
        x = torch.cat(tuple(kv), -1).transpose(1, 2)                          # [L, T, H, 2D]
        for y, z in zip(self.kv, x): y[b, :, o] = z
