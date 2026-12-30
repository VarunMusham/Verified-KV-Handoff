import pytest
import torch

from kvwitness import rope_check_vectors, score, tag_vectors
from kvwitness.formats import FORMATS, flip_bf16, mx_decode, mx_encode


@pytest.mark.parametrize("name", "KV")
def test_clean_entries_stay_near_rounding_noise(kv, name):
    d = kv[name]
    assert score(d["entry"], d["tags"], d["check"]).max() < 6
    for fmt in FORMATS.values():
        v, step = mx_decode(*mx_encode(d["entry"], fmt), fmt)
        assert score(v, d["tags"], d["check"], step).max() < 12


def test_rope_leaves_the_tag_unchanged(kv):
    d = kv["K"]
    raw = d["raw"].float()
    exact = raw @ tag_vectors(raw.shape[-1]).T
    assert torch.allclose(exact, d["tags"], atol=0.1)


def test_no_position_hides_a_coordinate():
    ang = torch.linspace(0, 6.3, 1000)[:, None].expand(-1, 8)
    w = rope_check_vectors(ang.cos(), ang.sin())
    assert (w.abs().amax(1) > 0.99).all()


def test_signs_are_fixed():
    """These bits are part of the record format: changing them breaks every stored tag."""
    u = tag_vectors(16)
    assert u.abs().eq(1).all() and torch.equal(u[0, :8], u[0, 8:]) and torch.equal(u[1, :8], -u[1, 8:])
    assert torch.equal(tag_vectors(128)[0, :8], u[0, :8])


@pytest.mark.parametrize("name", "KV")
@pytest.mark.parametrize("a, b", [(0, 1), (1, 2), (0, 3)])
def test_swapped_blocks_are_caught(kv, name, a, b):
    d = kv[name]
    e = d["entry"]
    limit = score(e, d["tags"], d["check"]).max() * 1.1
    order = [0, 1, 2, 3]; order[a], order[b] = b, a
    bad = e.unflatten(-1, (4, 32))[..., order, :].flatten(-2)
    assert (score(bad, d["tags"], d["check"]) > limit).float().mean() > 0.95


@pytest.mark.parametrize("name", "KV")
def test_wrong_but_plausible_data_is_caught(kv, name):
    d = kv[name]
    e = d["entry"]
    limit = score(e, d["tags"], d["check"]).max() * 1.1
    zeroed = e.clone(); zeroed[..., :32] = 0
    for bad in (zeroed, e.roll(1, dims=1), e.roll(1, dims=0)):              # zeroed block, wrong token, wrong head
        assert (score(bad, d["tags"], d["check"]) > limit).float().mean() > 0.95


@pytest.mark.parametrize("name", "KV")
def test_sign_flips_of_large_values_and_non_finite_values_are_caught(kv, name):
    d = kv[name]
    e = d["entry"]
    limit = score(e, d["tags"], d["check"]).max() * 1.1
    i = e.float().abs().argmax(-1, keepdim=True)
    bad = e.scatter(-1, i, flip_bf16(e.gather(-1, i), torch.tensor(15)))
    assert (score(bad, d["tags"], d["check"]) > limit).all()
    bad = e.scatter(-1, i, torch.full_like(e.gather(-1, i), torch.nan))
    assert score(bad, d["tags"], d["check"]).isinf().all()


@pytest.mark.parametrize("name", "KV")
@pytest.mark.parametrize("size", [1e6, 1e15, 1e20, 1e30, 3e38])
def test_huge_values_do_not_hide_themselves(kv, name, size):
    """The noise estimate grows with the corrupted value and must not overflow into a passing score."""
    d = kv[name]
    bad = d["entry"].clone(); bad[..., 9] = size
    assert (score(bad, d["tags"], d["check"]) > 20).all()
    for fmt in FORMATS.values():
        v, step = mx_decode(*mx_encode(bad, fmt), fmt)
        assert (score(v, d["tags"], d["check"], step) > 6).all()


@pytest.mark.parametrize("name", "KV")
@pytest.mark.parametrize("size", [1e-10, 1e-21, 1e-30, 0.0])
def test_tiny_clean_entries_do_not_raise_alarms(kv, name, size):
    """Unused tokens can have entries near 1e-21, where squared rounding steps underflow to zero."""
    d = kv[name]
    tiny = (d["raw"].float() * size).to(torch.bfloat16)
    u = tag_vectors(tiny.shape[-1])
    exact = tiny.double() @ u.double().T
    assert score(tiny, (exact * (1 + 1e-6)).float(), u).max() < 6
