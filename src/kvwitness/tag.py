"""Arithmetic tags that bind a cached K or V entry to the projection input it was computed from.

For one head, y = W x + b. With fixed vectors u, the tag t = u . y can be computed without y:
    t = (u W) . x + u . b
RoPE at position p is an orthogonal map R_p, so u . k = (R_p u) . (R_p k). The tag of a key therefore
stays the same after RoPE, and the checker rotates u instead. Two vectors are used, (s, s) and (s, -s) in
every RoPE pair, so that no coordinate loses its weight at any position. The sign s = +1 or -1 of each pair is
pseudo-random but fixed: with equal signs, blocks of values could change places without changing the sum.

Tags are linear checksums. They are not cryptographic and do not protect against a deliberate attacker.
"""
import hashlib
from functools import lru_cache

import torch

from .formats import bf16_step

N_TAGS = 2
NOISE_FLOOR = 1e-20     # variance; keeps near-zero entries from dividing by an underflowed estimate


@lru_cache
def _signs(dim, device):
    half = dim // 2
    bits = hashlib.shake_128(b"KVWitness").digest((half + 7) // 8)
    s = torch.tensor([1.0 - 2 * (bits[i // 8] >> (i % 8) & 1) for i in range(half)], device=device)
    return torch.stack((torch.cat((s, s)), torch.cat((s, -s))))


def tag_vectors(dim, device=None):
    """Two sign vectors [2, dim]. The signs are the bits of SHAKE-128("KVWitness"), so any implementation can derive them."""
    return _signs(dim, torch.device(device) if device is not None else torch.get_default_device())


def apply_rope(x, cos, sin):
    """Same layout as Hugging Face: pair i is (x[i], x[i + dim/2])."""
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat((-b, a), -1) * sin


def rope_check_vectors(cos, sin):
    """cos, sin [T, D] -> rotated tag vectors [T, 2, D] for checking keys."""
    u = tag_vectors(cos.shape[-1], cos.device)
    return apply_rope(u.expand(cos.shape[0], -1, -1), cos.float().unsqueeze(1), sin.float().unsqueeze(1))


class TagMaker:
    """Computes tags for one K or V projection from the projection's input.

    gain: the weight of an RMSNorm that follows the projection on each head (Qwen3 normalises keys this way), [D] or
    [n_heads, D]. The norm is y -> gain * y / rms(y), so the tag is made with u * gain and must be divided by rms(y), see
    normalise.
    """

    def __init__(self, weight, bias, n_heads, gain=None):
        dim = weight.shape[0] // n_heads
        u = tag_vectors(dim, weight.device).expand(n_heads, -1, -1)
        if gain is not None:
            u = u * gain.detach().float().expand(n_heads, dim).unsqueeze(1)
        w = weight.detach().float().view(n_heads, dim, -1)
        self.n_heads = n_heads
        self.uw = torch.einsum("hud,hdi->hui", u, w).flatten(0, 1)            # [H*2, hidden]
        self.ub = None if bias is None else torch.einsum("hud,hd->hu", u, bias.detach().float().view(n_heads, dim)).flatten()

    def __call__(self, x):
        """x [..., T, hidden] -> tags [..., H, T, 2] in float32."""
        t = torch.nn.functional.linear(x.float(), self.uw, self.ub)
        return t.unflatten(-1, (self.n_heads, N_TAGS)).transpose(-3, -2)


def normalise(tags, raw, eps):
    """Tags [..., H, T, 2] of a projection that is followed by RMSNorm; raw [..., H, T, D] is the projection output.

    The scale is computed here a second time, so a fault in the norm itself also breaks the match. A fault before the norm
    can escape: an error in a value that the norm's gain ignores, or one so large that its square overflows, shrinks the
    whole key and its tag alike. The sender must therefore also check raw with plain tags, score(raw, tags, tag_vectors(D)).
    """
    return tags * torch.rsqrt(raw.float().square().mean(-1, keepdim=True) + eps)


def _variance(values, check, step, roundings):
    """12 times the variance that rounding is expected to add to u . values.

    roundings: how often the entry was rounded to BF16 on its way. The projection and RoPE make 2, a key norm adds 2 more
    (the norm and its gain). An entry checked in BF16 is allowed one rounding extra.

    RoPE computes both values of a pair from the same two inputs. If these nearly cancel, one result is close to zero, but
    its error still has the size of the inputs. Both values of a pair of keys therefore count with the larger of their two steps.
    """
    base = bf16_step(values); r = roundings + (step is None)
    if check.dim() == 2:                                                    # not rotated; check values are +1 or -1
        return (r * base.square() if step is None else r * base.square() + step.square()).sum(-1, keepdim=True)
    var = 2 * r * torch.maximum(*base.chunk(2, -1)).square().sum(-1)        # the squares of the two check values of a pair add up to 2
    return torch.stack([var if step is None else var + (step.square() * check[:, i].square()).sum(-1) for i in range(N_TAGS)], -1)


def noise_code(values, check, step=None, roundings=2):
    """Expected rounding noise as one byte per head and token: standard deviation in quarter powers of two, rounded up.

    The sender takes it from verified data and seals it into the record. A receiver that estimated the noise from the data
    it is checking could be fooled, since a wrong MX scale makes both the error and the expected noise larger.
    """
    var = _variance(values.float(), check, step, roundings).amax(-1).clamp_min(NOISE_FLOOR) / 12
    return (torch.ceil(2 * torch.log2(var)) + 128).clamp(0, 255).to(torch.uint8)


def score(values, tags, check, step=None, noise=None, roundings=2):
    """Residual of each entry in units of its expected rounding noise; the larger of the two tags.

    values [..., T, D]; tags [..., T, 2]; check [T, 2, D] for keys or [2, D] for values.
    noise: the bytes from noise_code, for a receiver. Without it the noise is estimated from the values; step is then the
    rounding step of each stored value, and is left out for BF16 entries. roundings: see _variance.
    Entries that contain NaN, Inf or values too large to square score infinity.
    """
    v = values.float()
    if check.dim() == 2:                                                    # check is (s, s) and (s, -s): one pass over the values gives both sums
        half = (v.unflatten(-1, (2, -1)) * check[0, : v.shape[-1] // 2]).sum(-1)
        got = torch.stack((half[..., 0] + half[..., 1], half[..., 0] - half[..., 1]), -1)
    else:
        got = torch.stack([(v * check[:, i]).sum(-1) for i in range(N_TAGS)], -1)
    if noise is None:
        var = _variance(v, check, step, roundings)
        z = (got - tags).abs() / (var.clamp_min(NOISE_FLOOR) / 12).sqrt()
        # A corrupted value above about 1e21 overflows the noise estimate. No real entry is that large, so fail it.
        z = torch.where(var.isfinite(), z, torch.inf)
    else:
        z = (got - tags).abs() * torch.exp2((128 - noise.float()) / 4).unsqueeze(-1)
    return torch.nan_to_num(z.amax(-1), nan=torch.inf, posinf=torch.inf)


LASTING = 2.0


def lasting(scores):
    """Root mean square of the scores of one head over its tokens, scores [..., T] -> [...]; alarm above LASTING.

    A defect that stays can add an error of a few rounding steps to every token, too small for the limit of any one token. Rounding
    alone gives each tag a mean square of at most 1, since the expected noise is an upper estimate, so the larger of two tags stays below
    the square root of 2 on average. The limit of 2 was set from this bound before any score was looked at. Use it from about 64 tokens on.
    """
    return torch.nan_to_num(scores.double().square().mean(-1).sqrt(), nan=torch.inf, posinf=torch.inf).float()
