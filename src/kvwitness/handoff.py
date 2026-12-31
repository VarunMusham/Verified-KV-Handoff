"""Verified handoff of KV cache entries: check, convert, compare, seal, and check again on arrival.

The record that travels with an entry holds the tags, one byte of expected noise per head and token, and two digests:
    digest        over the payload bytes, for the network step
    value_digest  over the BF16 values that the payload must decode to, for the receiver's own conversion
The receiver checks the value digest first, because it covers both steps. Only after a mismatch does it look at the payload
digest, to name the step to repeat. Digests belong to one encoding. The tags belong to the values, so they stay valid when an
entry is stored in yet another format, where no digest of the sender can follow.
"""
import hashlib
from dataclasses import dataclass

import torch

from .formats import FORMATS, conversion_ok, mx_decode, mx_encode
from .tag import LASTING, lasting, noise_code, score

VERSION = 2


class IntegrityError(Exception):
    """A check failed. stage names the step to repeat, count the number of bad entries or blocks."""

    def __init__(self, stage, count):
        super().__init__(f"{stage}: {count} failed")
        self.stage, self.count = stage, count


@dataclass
class Record:
    """Metadata that travels with one KV tensor. shape is that of the BF16 entry tensor [..., T, D]."""
    version: int
    fmt: str
    shape: tuple
    tags: torch.Tensor
    noise: torch.Tensor                                                     # uint8 [..., T], see tag.noise_code
    digest: int
    value_digest: int
    identity: str = ""                                                      # what the entry is: model, request, layer, token range


def _s64(x):
    return x - 2**64 if x >= 2**63 else x


GOLDEN, C1, C2 = _s64(0x9E3779B97F4A7C15), _s64(0xBF58476D1CE4E5B9), _s64(0x94D049BB133111EB)


def _mix(w):
    """The splitmix64 finaliser: a bijection in which every input bit affects every output bit."""
    w = (w ^ ((w >> 30) & 0x3FFFFFFFF)) * C1
    w = (w ^ ((w >> 27) & 0x1FFFFFFFFF)) * C2
    return w ^ ((w >> 31) & 0x1FFFFFFFF)


def sum_words(w, start, golden):
    """Kernel of the digest. start and golden are tensors, so that torch.compile does not fold them into constants."""
    return _mix(w + (torch.arange(w.shape[0], device=w.device) + start) * golden).sum()     # wraps modulo 2**64


def digest_tensor(*tensors, kernel=sum_words):
    """64-bit digest as an int64 scalar tensor, without waiting for the GPU.

    Every 8-byte word is mixed together with its position, then all are added modulo 2**64. A change of one word is always
    detected. Changes of several words cancel with a chance of about 2**-64. Not cryptographic. kernel: a compiled sum_words.
    """
    total, start = 0, 0
    for t in tensors:
        b = t.contiguous().view(torch.uint8).flatten()
        pad = -b.numel() % 8
        if pad:
            b = torch.nn.functional.pad(b, (0, pad))
        w = b.view(torch.int64)
        total = total + kernel(w, torch.tensor(start + 1, device=w.device), torch.tensor(GOLDEN, device=w.device))
        start += w.numel()
    return total


def digest(*tensors):
    return int(digest_tensor(*tensors)) % 2**64


def _seal_digest(version, fmt, shape, identity, *tensors):
    """Digest of the bytes plus a hash of the header, so that no header field can change unnoticed."""
    header = hashlib.blake2b(repr((version, fmt, tuple(shape), identity)).encode(), digest_size=8).digest()
    return (digest(*tensors) + int.from_bytes(header, "little")) % 2**64


def _require(stage, scores, limit):
    bad = int((scores > limit).sum())
    if not bad and scores.shape[-1] >= 64:                                  # small errors in every token of a head, see tag.lasting
        bad = int((lasting(scores) > LASTING).sum())
    if bad:
        raise IntegrityError(stage, bad)


def seal(entry, tags, check, limits, fmt="MXFP8", identity="", roundings=2):
    """BF16 entry [..., T, D] -> (payload tensors, Record). limits maps format name to the largest allowed score.

    roundings: 4 for keys that pass a norm, see tag._variance.
    """
    _require("compute", score(entry, tags, check, roundings=roundings), limits["BF16"])
    if fmt == "BF16":
        payload, values, step = (entry,), entry, None
    else:
        payload = mx_encode(entry, FORMATS[fmt])
        bad = int((~conversion_ok(entry, *payload, FORMATS[fmt])).any(-1).sum())
        if bad:
            raise IntegrityError("convert", bad)
        values, step = mx_decode(*payload, FORMATS[fmt])
        values = values.to(torch.bfloat16)
    noise = noise_code(entry, check, step, roundings)
    head = VERSION, fmt, tuple(entry.shape), identity
    return payload, Record(VERSION, fmt, tuple(entry.shape), tags, noise, _seal_digest(*head, *payload, tags, noise), _seal_digest(*head, values, tags, noise), identity)


def unseal(payload, record, check, limits, identity=None):
    """Verify a received payload and return the entry in BF16. identity: what the receiver asked for, if it wants that checked."""
    if record.version != VERSION:
        raise ValueError(f"unsupported record version {record.version}")
    head = record.version, record.fmt, record.shape, record.identity
    if record.fmt == "BF16":
        entry = payload[0]
    elif record.fmt in FORMATS:
        entry = mx_decode(*payload, FORMATS[record.fmt])[0].to(torch.bfloat16)
    else:
        raise ValueError(f"unknown format {record.fmt}")
    if _seal_digest(*head, entry, record.tags, record.noise) != record.value_digest:
        intact = _seal_digest(*head, *payload, record.tags, record.noise) == record.digest
        raise IntegrityError("decode" if intact else "transfer", 1)
    if identity is not None and identity != record.identity:
        raise IntegrityError("identity", 1)
    if tuple(entry.shape) != record.shape:
        raise IntegrityError("layout", 1)
    _require("receive", score(entry, record.tags, check, noise=record.noise), limits[record.fmt])
    return entry
