import pytest
import torch

from kvwitness.formats import FORMATS, bf16_step, conversion_ok, flip_bf16, mx_decode, mx_encode


def table(fmt):
    """All non-negative finite values of a format, built independently of the encoder."""
    out = []
    for c in range(1 << (fmt.bits - 1)):
        e, m = c >> fmt.man, c & ((1 << fmt.man) - 1)
        v = (m / 2**fmt.man) * 2.0**fmt.emin if e == 0 else (1 + m / 2**fmt.man) * 2.0 ** (e - 1 + fmt.emin)
        out.append(v)
    return torch.tensor(out[:-1] if fmt.name == "MXFP8" else out)           # E4M3 reserves the last code for NaN


@pytest.mark.parametrize("fmt", FORMATS.values(), ids=lambda f: f.name)
def test_encoder_picks_a_nearest_value(fmt):
    torch.manual_seed(1)
    x = torch.randn(4000, 64) * torch.exp2(torch.randint(-20, 20, (4000, 1)).float())
    codes, scales = mx_encode(x, fmt)
    v, _ = mx_decode(codes, scales, fmt)
    tab = table(fmt)
    assert tab.max() == fmt.max
    unit = torch.exp2(scales.float() - 127).repeat_interleave(32, -1)
    best = ((x.abs() / unit)[..., None] - tab).abs().amin(-1)
    assert torch.equal((x.abs() / unit - v.abs() / unit).abs(), best)
    assert ((v == 0) | (v.sign() == x.sign())).all()
    assert int(codes.max()) < 1 << fmt.bits


@pytest.mark.parametrize("fmt", FORMATS.values(), ids=lambda f: f.name)
def test_ties_round_to_even(fmt):
    x = torch.zeros(1, 32)
    x[0, 0] = fmt.max
    step = 2.0 ** (fmt.emax - 1 - fmt.man)
    lo = 2.0 ** (fmt.emax - 1) + step                                       # odd significand, so ties go up
    x[0, 1] = lo + step / 2
    v, _ = mx_decode(*mx_encode(x, fmt), fmt)
    assert v[0, 1] == lo + step


@pytest.mark.parametrize("fmt", FORMATS.values(), ids=lambda f: f.name)
@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_non_finite_block_becomes_nan(fmt, bad):
    x = torch.ones(1, 64)
    x[0, 3] = bad
    v, _ = mx_decode(*mx_encode(x, fmt), fmt)
    assert v[0, :32].isnan().all() and v[0, 32:].isfinite().all()


def test_zero_block():
    v, _ = mx_decode(*mx_encode(torch.zeros(2, 32), FORMATS["MXFP8"]), FORMATS["MXFP8"])
    assert (v == 0).all()


def test_bf16_step_matches_next_value():
    x = torch.tensor([1.0, 1.5, 3.0, 0.1], dtype=torch.bfloat16)
    assert torch.equal(flip_bf16(x, 0).float().sub(x.float()).abs(), bf16_step(x))


@pytest.mark.parametrize("fmt", FORMATS.values(), ids=lambda f: f.name)
def test_conversion_check(fmt):
    torch.manual_seed(2)
    x = (torch.randn(500, 64) * torch.exp2(torch.randint(-20, 20, (500, 1)).float())).to(torch.bfloat16)
    x[0], x[1, 5] = 0, torch.nan
    codes, scales = mx_encode(x, fmt)
    ok = conversion_ok(x, codes, scales, fmt)
    assert ok[2:].all() and ok[0].all() and ok[1].tolist() == [False, True]
    x, codes, scales = x[2:], codes[2:], scales[2:]
    for d in (-3, -1, 1, 3):                                                # wrong shared scale
        assert not conversion_ok(x, codes, (scales.int() + d).to(torch.uint8), fmt).any()
    for bad in (torch.zeros_like(codes), codes.roll(32, -1), codes.roll(1, 0)):
        assert (~conversion_ok(x, bad, scales, fmt)).float().mean() > 0.99
    for bit in range(fmt.bits):                                             # any flipped bit of the largest value
        i = x.float().abs().argmax(-1, keepdim=True)
        bad = codes.scatter(-1, i, codes.gather(-1, i) ^ (1 << bit))
        passed = conversion_ok(x, bad, scales, fmt).all(-1)
        error = [(mx_decode(c, scales, fmt)[0] - x.float()).abs().gather(-1, i)[:, 0] for c in (codes, bad)]
        assert (error[1] == error[0])[passed].all()                         # passes only if the value was a tie, so that both are correct
        assert bit == 0 or passed.float().mean() < 0.05
