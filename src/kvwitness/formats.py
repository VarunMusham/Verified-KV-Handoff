"""BF16 and OCP Microscaling (MX) formats, written with plain tensor operations so they run on any device.

MX blocks hold 32 elements that share one power-of-two scale, stored as a biased 8-bit exponent (E8M0).
Rounding is to nearest, ties to even. A block containing NaN or Inf gets the NaN scale (0xFF).
Exponents are read and built with integer operations on the float32 bits, which torch.compile can fuse.
"""
import math
from dataclasses import dataclass

import torch

BLOCK = 32


@dataclass(frozen=True)
class MiniFloat:
    name: str
    exp: int
    man: int
    max: float
    twos: bool = False      # two's complement integer

    @property
    def bits(self):
        return self.exp + self.man + (not self.twos)

    @property
    def emin(self):
        return 2 - 2 ** (self.exp - 1)

    @property
    def emax(self):
        """Exponent of the largest finite value."""
        return math.frexp(self.max)[1] - 1


MXFP8 = MiniFloat("MXFP8", 4, 3, 448.0)
MXFP6 = MiniFloat("MXFP6", 3, 2, 28.0)
MXFP4 = MiniFloat("MXFP4", 2, 1, 6.0)
MXINT8 = MiniFloat("MXINT8", 2, 6, 127 / 64, twos=True)    # integers -127 .. 127 in steps of 1/64; the two top binades of a float with 6 mantissa bits
FORMATS = {f.name: f for f in (MXINT8, MXFP8, MXFP6, MXFP4)}


def _exponent(x):
    """floor(log2|x|) as int32 for normal float32 values; -127 for zero and subnormals."""
    return ((x.view(torch.int32) >> 23) & 0xFF) - 127


def _pow2(e):
    """2**e as float32, for e in [-126, 127]; other values are clamped."""
    return ((e.clamp(-126, 127) + 127) << 23).view(torch.float32)


def _scale_by(x, e):
    """x * 2**e for |e| up to 252, in two steps so that neither factor overflows."""
    h = e >> 1
    return x * _pow2(h) * _pow2(e - h)


def bf16_step(x):
    """Rounding step (one unit in the last place) of each BF16 value, as float32."""
    return _pow2(_exponent(torch.nan_to_num(x.float())) - 7)


def mx_encode(x, fmt):
    """x[..., D] with D a multiple of 32 -> (codes uint8 [..., D], scales uint8 [..., D/32])."""
    b = x.float().unflatten(-1, (-1, BLOCK))
    top = b.abs().amax(-1, keepdim=True)
    ok = top.isfinite()
    scale = (_exponent(torch.where(ok, top, 1.0)) - fmt.emax).clamp(-127, 127)
    y = _scale_by(torch.nan_to_num(b.abs()), -scale).clamp(max=fmt.max)
    e = _exponent(y).clamp_min(fmt.emin)
    q = torch.round(y * _pow2(fmt.man - e)).int()                           # 0 .. 2**(man+1)
    # Adding the integer significand to the exponent field handles subnormals and round-up carries.
    code = ((e - fmt.emin) << fmt.man) + q
    neg = torch.signbit(b)
    code = torch.where(neg, -code, code) if fmt.twos else code | (neg.int() << (fmt.bits - 1))
    scale = torch.where(ok, scale + 127, 255).to(torch.uint8)
    return (code & 0xFF).to(torch.uint8).flatten(-2), scale.squeeze(-1)


def mx_decode(codes, scales, fmt):
    """-> (values, rounding step of each value), both float32."""
    c = codes.int().unflatten(-1, (-1, BLOCK))
    s = scales.int().unsqueeze(-1)
    neg = (c >> (fmt.bits - 1)) & 1 == 1
    mag = torch.where(neg, 256 - c, c) if fmt.twos else c & ((1 << (fmt.bits - 1)) - 1)
    field, frac = mag >> fmt.man, mag & ((1 << fmt.man) - 1)
    normal = field > 0
    sig = frac + (normal.int() << fmt.man)
    step = _scale_by(_pow2(torch.where(normal, field - 1, 0) + fmt.emin - fmt.man), s - 127)
    v = sig * step
    if fmt is MXFP8:
        v = torch.where(mag == 0x7F, torch.nan, v)
    v = torch.where(neg, -v, v)
    v = torch.where(s == 255, torch.nan, v)
    return v.flatten(-2), step.flatten(-2)


def conversion_ok(x, codes, scales, fmt):
    """Is every converted value within rounding error of its original? One bool per block, [..., D/32].

    The allowed error is worked out from the original alone, so a wrong scale cannot excuse itself.
    """
    b = x.float().unflatten(-1, (-1, BLOCK))
    v = mx_decode(codes, scales, fmt)[0].unflatten(-1, (-1, BLOCK))
    scale = (_exponent(b.abs().amax(-1, keepdim=True)) - fmt.emax).clamp(-127, 127)
    e = torch.maximum(_exponent(b), scale + fmt.emin)
    half_step = _pow2(e - fmt.man - 1)
    clipped = b.abs() - _scale_by(torch.full_like(b, fmt.max), scale)       # above the largest value
    return ((v - b).abs() <= torch.maximum(half_step, clipped)).all(-1)     # NaN compares false


def flip_bf16(x, bit):
    """Flip one bit of each BF16 value (fault injection)."""
    i = (x.to(torch.bfloat16).view(torch.int16).int() & 0xFFFF) ^ (1 << bit)
    return torch.where(i > 32767, i - 65536, i).to(torch.int16).view(torch.bfloat16)
