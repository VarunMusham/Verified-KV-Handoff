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

import torch

from .formats import bf16_step

N_TAGS = 2
NOISE_FLOOR = 1e-20     # variance; keeps near-zero entries from dividing by an underflowed estimate


def tag_vectors(dim, device=None):
    """Two sign vectors [2, dim]. The signs are the bits of SHAKE-128("KVWitness"), so any implementation can derive them."""
    half = dim // 2
    bits = hashlib.shake_128(b"KVWitness").digest((half + 7) // 8)
    s = torch.tensor([1.0 - 2 * (bits[i // 8] >> (i % 8) & 1) for i in range(half)], device=device)
    return torch.stack((torch.cat((s, s)), torch.cat((s, -s))))


def apply_rope(x, cos, sin):
    """Same layout as Hugging Face: pair i is (x[i], x[i + dim/2])."""
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat((-b, a), -1) * sin


def rope_check_vectors(cos, sin):
    """cos, sin [T, D] -> rotated tag vectors [T, 2, D] for checking keys."""
    u = tag_vectors(cos.shape[-1], cos.device)
    return apply_rope(u.expand(cos.shape[0], -1, -1), cos.float().unsqueeze(1), sin.float().unsqueeze(1))


class TagMaker:
    """Computes tags for one K or V projection from the projection's input."""

    def __init__(self, weight, bias, n_heads):
        dim = weight.shape[0] // n_heads
        u = tag_vectors(dim, weight.device)
        w = weight.detach().float().view(n_heads, dim, -1)
        self.n_heads = n_heads
        self.uw = torch.einsum("ud,hdi->hui", u, w).flatten(0, 1)            # [H*2, hidden]
        self.ub = None if bias is None else (bias.detach().float().view(n_heads, dim) @ u.T).flatten()

    def __call__(self, x):
        """x [..., T, hidden] -> tags [..., H, T, 2] in float32."""
        t = torch.nn.functional.linear(x.float(), self.uw, self.ub)
        return t.unflatten(-1, (self.n_heads, N_TAGS)).transpose(-3, -2)


def score(values, tags, check, step=None):
    """Residual of each entry in units of its expected rounding noise; the larger of the two tags.

    values [..., T, D]; tags [..., T, 2]; check [T, 2, D] for keys or [2, D] for values.
    step: rounding step of each stored value. Leave it out for BF16 entries.
    Entries that contain NaN, Inf or values too large to square score infinity.
    """
    v = values.float()
    base = bf16_step(v)                                                     # projection and RoPE rounding
    var = 2 * base.square() if step is None else 2 * base.square() + step.square()
    if step is None:
        var = var + base.square()
    if check.dim() == 2:
        got = v @ check.T
        noise = var.sum(-1, keepdim=True)                                   # check values are +1 or -1
    else:
        got = torch.stack([(v * check[:, i]).sum(-1) for i in range(N_TAGS)], -1)
        noise = torch.stack([(var * check[:, i].square()).sum(-1) for i in range(N_TAGS)], -1)
    z = (got - tags).abs() / (noise.clamp_min(NOISE_FLOOR) / 12).sqrt()
    # A corrupted value above about 1e21 overflows the noise estimate. No real entry is that large, so fail it.
    z = torch.where(noise.isfinite(), z, torch.inf)
    return torch.nan_to_num(z.amax(-1), nan=torch.inf, posinf=torch.inf)
