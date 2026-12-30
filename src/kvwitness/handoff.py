"""Verified KV handoff: check in BF16, convert, check the conversion, then seal the exact bytes.

    sender    BF16 entry --tag check--> convert to MX --compare with original--> digest of the bytes --> record
    receiver  digest of the bytes --> convert for local use --tag check--> cache

The sender still holds the original, so it can check its own conversion exactly. The receiver does not, so
it relies on the tag. The digest covers storage and transfer, where no byte may change.
"""
import hashlib
from dataclasses import dataclass

import torch

from .formats import FORMATS, conversion_ok, mx_decode, mx_encode
from .tag import score

VERSION = 1


class IntegrityError(RuntimeError):
    def __init__(self, stage, count):
        super().__init__(f"KV integrity check failed at {stage}: {count} bad entries")
        self.stage, self.count = stage, count


@dataclass
class Record:
    """Metadata that travels with one KV tensor. shape is that of the BF16 entry tensor [..., T, D]."""
    version: int
    fmt: str
    shape: tuple
    tags: torch.Tensor
    digest: int
    identity: str = ""                                                      # what the entry is: model, request, layer, token range


def digest_tensor(*tensors):
    """Position-weighted 64-bit sum as an int64 scalar tensor, without waiting for the GPU.

    Odd weights guarantee that any single changed 8-byte word is detected.
    """
    total, start = 0, 0
    for t in tensors:
        b = t.contiguous().view(torch.uint8).flatten()
        pad = -b.numel() % 8
        if pad:
            b = torch.nn.functional.pad(b, (0, pad))
        w = b.view(torch.int64)
        i = torch.arange(start, start + w.numel(), device=w.device)
        total = total + (w * (2 * i + 1)).sum()                             # wraps modulo 2**64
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
    if bad:
        raise IntegrityError(stage, bad)


def seal(entry, tags, check, limits, fmt="MXFP8", identity=""):
    """BF16 entry [..., T, D] -> (payload tensors, Record). limits maps format name to the largest allowed score."""
    _require("compute", score(entry, tags, check), limits["BF16"])
    if fmt == "BF16":
        payload = (entry,)
    else:
        payload = mx_encode(entry, FORMATS[fmt])
        bad = int((~conversion_ok(entry, *payload, FORMATS[fmt])).any(-1).sum())
        if bad:
            raise IntegrityError("convert", bad)
    return payload, Record(VERSION, fmt, tuple(entry.shape), tags, _seal_digest(VERSION, fmt, entry.shape, identity, *payload, tags), identity)


def unseal(payload, record, check, limits, identity=None):
    """Verify a received payload and return the entry in BF16. identity: what the receiver asked for, if it wants that checked."""
    if record.version != VERSION:
        raise ValueError(f"unsupported record version {record.version}")
    if _seal_digest(record.version, record.fmt, record.shape, record.identity, *payload, record.tags) != record.digest:
        raise IntegrityError("transfer", 1)
    if identity is not None and identity != record.identity:
        raise IntegrityError("identity", 1)
    if record.fmt == "BF16":
        entry, step = payload[0], None
    else:
        entry, step = mx_decode(*payload, FORMATS[record.fmt])
        entry = entry.to(torch.bfloat16)
    if tuple(entry.shape) != record.shape:
        raise IntegrityError("layout", 1)
    _require("receive", score(entry, record.tags, check, step), limits[record.fmt])
    return entry
