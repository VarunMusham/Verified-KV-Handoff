"""BF16 and OCP Microscaling (MX) formats, written with plain tensor operations so they run on any device.

MX blocks hold 32 elements that share one power-of-two scale, stored as a biased 8-bit exponent (E8M0).
Rounding is to nearest, ties to even. A block containing NaN or Inf gets the NaN scale (0xFF).
"""
from dataclasses import dataclass

import torch

BLOCK = 32


@dataclass(frozen=True)
class MiniFloat:
    name: str
    exp: int
    man: int
    max: float

    @property
    def bits(self):
        return 1 + self.exp + self.man

    @property
    def emin(self):
        return 2 - 2 ** (self.exp - 1)

    @property
    def emax(self):
        """Exponent of the largest finite value."""
        return int(torch.frexp(torch.tensor(self.max, device="cpu"))[1]) - 1


MXFP8 = MiniFloat("MXFP8", 4, 3, 448.0)
MXFP6 = MiniFloat("MXFP6", 3, 2, 28.0)
MXFP4 = MiniFloat("MXFP4", 2, 1, 6.0)
FORMATS = {f.name: f for f in (MXFP8, MXFP6, MXFP4)}


def _exponent(x):
    """floor(log2|x|) as int32, for finite x; tiny values are clamped."""
    return torch.frexp(x.abs().clamp_min(1e-37))[1] - 1


def bf16_step(x):
    """Rounding step (one unit in the last place) of each BF16 value, as float32."""
    x = torch.nan_to_num(x.float())
    return torch.ldexp(torch.ones_like(x), _exponent(x) - 7)


def mx_encode(x, fmt):
    """x[..., D] with D a multiple of 32 -> (codes uint8 [..., D], scales uint8 [..., D/32])."""
    b = x.float().unflatten(-1, (-1, BLOCK))
    top = b.abs().amax(-1, keepdim=True)
    ok = top.isfinite()
    scale = (_exponent(torch.where(ok, top, 1.0)) - fmt.emax).clamp(-127, 127)
    # two steps, so that 2**-scale cannot overflow for very small blocks
    half = torch.div(-scale, 2, rounding_mode="floor")
    y = torch.ldexp(torch.ldexp(torch.nan_to_num(b.abs()), half), -scale - half).clamp(max=fmt.max)
    e = _exponent(y).clamp_min(fmt.emin)
    q = torch.round(torch.ldexp(y, fmt.man - e)).int()                      # 0 .. 2**(man+1)
    # Adding the integer significand to the exponent field handles subnormals and round-up carries.
    code = ((e - fmt.emin) << fmt.man) + q
    code = code | (torch.signbit(b).int() << (fmt.bits - 1))
    scale = torch.where(ok, scale + 127, 255).to(torch.uint8)
    return code.to(torch.uint8).flatten(-2), scale.squeeze(-1)


def mx_decode(codes, scales, fmt):
    """-> (values, rounding step of each value), both float32."""
    c = codes.int().unflatten(-1, (-1, BLOCK))
    s = scales.int().unsqueeze(-1)
    mag = c & ((1 << (fmt.bits - 1)) - 1)
    field, frac = mag >> fmt.man, mag & ((1 << fmt.man) - 1)
    normal = field > 0
    sig = frac + (normal.int() << fmt.man)
    e = torch.where(normal, field - 1, 0) + fmt.emin - fmt.man + s - 127    # exponent of one step
    step = torch.ldexp(torch.ones_like(sig, dtype=torch.float32), e)
    v = sig * step
    if fmt is MXFP8:
        v = torch.where(mag == 0x7F, torch.nan, v)
    v = torch.where((c >> (fmt.bits - 1)) & 1 == 1, -v, v)
    v = torch.where(s == 255, torch.nan, v)
    return v.flatten(-2), step.flatten(-2)


def flip_bf16(x, bit):
    """Flip one bit of each BF16 value (fault injection)."""
    i = (x.to(torch.bfloat16).view(torch.int16).int() & 0xFFFF) ^ (1 << bit)
    return torch.where(i > 32767, i - 65536, i).to(torch.int16).view(torch.bfloat16)
