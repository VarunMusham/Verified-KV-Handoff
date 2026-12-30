import os

import pytest
import torch

from kvhandoff import TagMaker, rope_check_vectors, tag_vectors
from kvhandoff.tag import apply_rope

torch.set_default_device(os.environ.get("KVH_TEST_DEVICE", "cpu"))     # set to cuda to test on a GPU

T, H, D, HIDDEN = 64, 4, 128, 256


@pytest.fixture
def kv():
    """Synthetic K and V entries with their tags, following the real pipeline: BF16 projection, then RoPE."""
    torch.manual_seed(0)
    freq = 1e4 ** (-torch.arange(0, D, 2).float() / D)
    ang = torch.arange(T).float()[:, None] * freq
    cos, sin = torch.cat((ang, ang), -1).cos(), torch.cat((ang, ang), -1).sin()
    out = {}
    for name in "KV":
        w = (torch.randn(H * D, HIDDEN) / HIDDEN**0.5).to(torch.bfloat16)
        b = (torch.randn(H * D) / 4).to(torch.bfloat16)
        x = torch.randn(T, HIDDEN).to(torch.bfloat16)
        raw = (x.float() @ w.float().T + b.float()).to(torch.bfloat16).view(T, H, D).transpose(0, 1)
        entry = apply_rope(raw.float(), cos, sin).to(torch.bfloat16) if name == "K" else raw
        check = rope_check_vectors(cos, sin) if name == "K" else tag_vectors(D)
        out[name] = dict(raw=raw, entry=entry, tags=TagMaker(w, b, H)(x), check=check)
    return out
