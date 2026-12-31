import pytest
import torch

from kvwitness import FORMATS, IntegrityError, TagMaker, digest, handoff, mx_decode, mx_encode, normalise, rope_check_vectors, seal, tag_vectors, unseal
from kvwitness.tag import LASTING, apply_rope, lasting, noise_code, score

LIMITS = {"BF16": 6.0, "MXFP8": 12.0}


@pytest.mark.parametrize("name", "KV")
@pytest.mark.parametrize("fmt", ["BF16", "MXFP8"])
def test_clean_round_trip(kv, name, fmt):
    d = kv[name]
    payload, rec = seal(d["entry"], d["tags"], d["check"], LIMITS, fmt)
    got = unseal(payload, rec, d["check"], LIMITS)
    assert got.shape == d["entry"].shape and got.dtype == torch.bfloat16
    assert (got.float() - d["entry"].float()).abs().max() < 0.5
    if fmt == "BF16":
        assert torch.equal(got, d["entry"])


def test_compute_fault_is_stopped_before_conversion(kv):
    d = kv["V"]
    bad = d["entry"].clone(); bad[1, 5, :32] = 0
    with pytest.raises(IntegrityError) as e:
        seal(bad, d["tags"], d["check"], LIMITS)
    assert e.value.stage == "compute" and e.value.count == 1


def test_conversion_fault_is_stopped(kv, monkeypatch):
    d, real = kv["K"], handoff.mx_encode
    def broken(x, fmt):
        codes, scales = real(x, fmt)
        scales[2, 7, 1] += 3
        return codes, scales
    monkeypatch.setattr(handoff, "mx_encode", broken)
    with pytest.raises(IntegrityError) as e:
        seal(d["entry"], d["tags"], d["check"], LIMITS)
    assert e.value.stage == "convert"


@pytest.mark.parametrize("bit", range(8))
def test_every_transfer_bit_flip_is_caught(kv, bit):
    d = kv["K"]
    payload, rec = seal(d["entry"], d["tags"], d["check"], LIMITS)
    payload[0][2, 10, 5] ^= 1 << bit
    with pytest.raises(IntegrityError) as e:
        unseal(payload, rec, d["check"], LIMITS)
    assert e.value.stage == "transfer"


def test_corrupted_tag_is_caught(kv):
    d = kv["V"]
    payload, rec = seal(d["entry"], d["tags"].clone(), d["check"], LIMITS)
    rec.tags[0, 0, 0] += 1
    with pytest.raises(IntegrityError):
        unseal(payload, rec, d["check"], LIMITS)


def test_digest_depends_on_position_and_odd_lengths():
    a = torch.arange(37, dtype=torch.uint8)
    assert digest(a) != digest(a.flip(0)) and digest(a) == digest(a.clone())
    assert digest(a[:16], a[16:32]) == digest(a[:32])


def test_a_valid_record_of_another_request_is_refused(kv):
    d = kv["K"]
    payload, rec = seal(d["entry"], d["tags"], d["check"], LIMITS, identity="request-1/layer-0/K")
    unseal(payload, rec, d["check"], LIMITS, identity="request-1/layer-0/K")
    with pytest.raises(IntegrityError) as e:
        unseal(payload, rec, d["check"], LIMITS, identity="request-2/layer-0/K")
    assert e.value.stage == "identity"


@pytest.mark.parametrize("field, value", [("identity", "request-2"), ("fmt", "MXFP6"), ("shape", (1,))])
def test_header_is_covered_by_the_digest(kv, field, value):
    d = kv["K"]
    payload, rec = seal(d["entry"], d["tags"], d["check"], LIMITS, identity="request-1")
    setattr(rec, field, value)
    with pytest.raises(IntegrityError) as e:
        unseal(payload, rec, d["check"], LIMITS)
    assert e.value.stage == "transfer"


@pytest.mark.parametrize("bit", [0, 31, 48, 62, 63])
def test_digest_sees_the_same_bit_flipped_in_two_words(bit):
    torch.manual_seed(bit)
    flip = torch.tensor(-2**63 if bit == 63 else 1 << bit)
    for _ in range(200):
        w = torch.randint(-2**62, 2**62, (512,)); x = w.clone(); i, j = torch.randperm(512)[:2]
        x[i] ^= flip; x[j] ^= flip
        assert digest(x) != digest(w)


@pytest.mark.parametrize("bit", range(8))
@pytest.mark.parametrize("fmt", ["MXFP8", "MXFP4"])
def test_receiver_conversion_fault_is_named(kv, monkeypatch, fmt, bit):
    d, real = kv["K"], handoff.mx_decode
    limits = LIMITS | {"MXFP4": 12.0}
    payload, rec = seal(d["entry"], d["tags"], d["check"], limits, fmt)
    def broken(codes, scales, f):
        s = scales.clone(); s[1, 3, 0] ^= 1 << bit
        return real(codes, s, f)
    monkeypatch.setattr(handoff, "mx_decode", broken)
    with pytest.raises(IntegrityError) as e:
        unseal(payload, rec, d["check"], limits)
    assert e.value.stage == "decode"


@pytest.mark.parametrize("fmt", ["MXFP8", "MXFP6", "MXFP4"])
def test_sealed_noise_exposes_wrong_scales(kv, fmt):
    """A receiver that estimates the noise from the data under test is fooled, because a wrong scale inflates the estimate too."""
    d = kv["V"]; f = FORMATS[fmt]; codes, scales = mx_encode(d["entry"], f); step = mx_decode(codes, scales, f)[1]
    noise = noise_code(d["entry"], d["check"], step)
    assert score(mx_decode(codes, scales, f)[0], d["tags"], d["check"], noise=noise).max() < 12
    s = scales.clone(); s[..., 0] += 5                                      # one block 32 times too large
    v, wrong_step = mx_decode(codes, s, f)
    sealed = (score(v, d["tags"], d["check"], noise=noise) > 12).float().mean(); own = (score(v, d["tags"], d["check"], wrong_step) > 12).float().mean()
    assert sealed > 0.9 and sealed > own + 0.2


@pytest.mark.parametrize("fmt", ["BF16", "MXFP8", "MXFP6", "MXFP4"])
def test_noise_byte_never_raises_the_score(kv, fmt):
    d = kv["K"]; step = None; v = d["entry"].float()
    if fmt != "BF16": v, step = mx_decode(*mx_encode(d["entry"], FORMATS[fmt]), FORMATS[fmt])
    own, sealed = score(v, d["tags"], d["check"], step), score(v, d["tags"], d["check"], noise=noise_code(d["entry"], d["check"], step))
    assert (sealed <= own * 1.02).all() and (sealed >= own * 0.6).all()


def test_keys_and_values_can_share_one_tag_maker():
    """One product for both, with a gain for each head, gives the tags of two separate makers."""
    torch.manual_seed(2); H, D, hidden = 4, 128, 256; w, b = torch.randn(2 * H * D, hidden), torch.randn(2 * H * D); x = torch.randn(16, hidden); gain = 1 + torch.rand(D)
    both = TagMaker(w, b, 2 * H, torch.cat((gain.expand(H, D), torch.ones(H, D))))(x)
    apart = torch.cat((TagMaker(w[:H * D], b[:H * D], H, gain)(x), TagMaker(w[H * D:], b[H * D:], H)(x)))
    assert torch.allclose(both, apart, rtol=1e-4, atol=1e-3)


@pytest.mark.parametrize("value", [500.0, 1.7e38])
def test_check_before_a_key_norm_finds_what_the_norm_hides(value):
    """A large error where the gain is zero, or one whose square overflows, shrinks key and tag alike: only the check before the norm sees it."""
    torch.manual_seed(1); H, D, hidden, T = 4, 128, 256, 64; u = tag_vectors(D)
    w = (torch.randn(H * D, hidden) / hidden**0.5).to(torch.bfloat16); x = torch.randn(T, hidden).to(torch.bfloat16); gain = 1 + torch.rand(D); gain[7] = 0; gain = gain.to(torch.bfloat16)
    raw = (x.float() @ w.float().T).to(torch.bfloat16).view(T, H, D).transpose(0, 1); plain = TagMaker(w, None, H)(x)
    def norm(y): return (gain.float() * y.float() * torch.rsqrt(y.float().square().mean(-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
    bad = raw.clone(); bad[1, 5, 7] = value
    assert norm(bad)[1, 5].abs().max() < 0.2 * norm(raw)[1, 5].abs().max()                                                       # the cached key is badly wrong
    assert score(norm(bad), normalise(TagMaker(w, None, H, gain)(x), bad, 1e-6), u, roundings=4)[1, 5] < 8                     # and its tag agrees with it
    before = score(bad, plain, u); assert before[1, 5] > 8 and score(raw, plain, u).max() < 8

def test_pairs_that_cancel_in_rope_raise_no_alarm():
    """Two large values that rotate into one large and one near zero: the error of the small one has the size of the large ones."""
    torch.manual_seed(4); T, D = 20000, 128; angle = 0.25 * torch.pi + 0.02 * torch.randn(T, 1); cos, sin = (f(angle).expand(T, D).to(torch.bfloat16).float() for f in (torch.cos, torch.sin))
    raw = 0.01 * torch.randn(T, D); raw[:, 57] = -3 - torch.rand(T); raw[:, 57 + 64] = raw[:, 57] * (1 + 0.02 * torch.randn(T)); raw = raw.to(torch.bfloat16)
    tags = (raw.float().unsqueeze(1) * tag_vectors(D)).sum(-1); a, b = raw.chunk(2, -1); c, s_ = cos[:, :64].to(torch.bfloat16), sin[:, :64].to(torch.bfloat16)
    k = torch.cat((a * c - b * s_, b * c + a * s_), -1); u = rope_check_vectors(torch.cos(angle).expand(T, D), torch.sin(angle).expand(T, D))
    assert k.dtype == torch.bfloat16 and k[:, [57, 121]].abs().amin(-1).median() < 0.1 and score(k, tags, u).max() < 8

def test_tag_follows_a_key_norm(kv):
    """Qwen3 applies RMSNorm to each head's keys between the projection and RoPE."""
    torch.manual_seed(1); H, D, hidden, T = 4, 128, 256, 64
    w = (torch.randn(H * D, hidden) / hidden**0.5).to(torch.bfloat16); x = torch.randn(T, hidden).to(torch.bfloat16); gain = (1 + torch.rand(D)).to(torch.bfloat16)
    raw = (x.float() @ w.float().T).to(torch.bfloat16).view(T, H, D).transpose(0, 1)
    def norm(y): return (gain.float() * y.float() * torch.rsqrt(y.float().square().mean(-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
    tags = normalise(TagMaker(w, None, H, gain)(x), raw, 1e-6); u = tag_vectors(D)
    assert score(norm(raw), tags, u, roundings=4).max() < 8
    bad = raw.clone(); bad[1, 5, :32] = 0
    assert score(norm(bad), normalise(TagMaker(w, None, H, gain)(x), bad, 1e-6), u, roundings=4)[1, 5] > 8


@pytest.mark.parametrize("fault", ["shifted", "sign", "scaled"])
def test_only_the_receiver_can_see_a_wrong_rotation(fault):
    """The sender rotates the key and the check vector with the same table, so its own tag still matches. The receiver has a table of its own."""
    torch.manual_seed(0); D, T = 128, 64; k = (torch.randn(T, D) * 3).to(torch.bfloat16); tags = k.float() @ tag_vectors(D, "cpu").T
    angle = torch.outer(torch.arange(T).float(), 10000.0 ** (-torch.arange(D // 2) / (D // 2))); angle = torch.cat((angle, angle), -1); good = angle.cos(), angle.sin()
    cos, sin = (x.roll(1, 0) for x in good) if fault == "shifted" else (good[0].clone(), good[1])
    if fault == "sign": cos[:, [3, 3 + D // 2]] *= -1
    if fault == "scaled": cos[:, [3, 3 + D // 2]] *= 16; sin = sin.clone(); sin[:, [3, 3 + D // 2]] *= 16
    wrong = apply_rope(k.float(), cos, sin).to(torch.bfloat16); own = rope_check_vectors(cos, sin) / (cos * cos + sin * sin)[:, None]
    assert score(wrong, tags, own).max() < 8                                # the sender's own check passes
    assert score(wrong, tags, rope_check_vectors(*good)).max() > 12         # the receiver's does not
    assert score(apply_rope(k.float(), *good).to(torch.bfloat16), tags, rope_check_vectors(*good)).max() < 8


def test_a_small_error_in_every_token_shows_when_all_tokens_are_judged_together():
    """One large column that is always 3% off: a few rounding steps, which no single token gives away."""
    torch.manual_seed(0); D, T = 128, 1024; u = tag_vectors(D, "cpu"); y = torch.randn(T, D); y[:, 5] *= 0.05; y[:, 5] += 50; tags = y @ u.T
    clean = score(y.to(torch.bfloat16), tags, u); y[:, 5] *= 1.02; wrong = score(y.to(torch.bfloat16), tags, u)
    assert wrong.max() < 12 and lasting(clean) < 1.5 and lasting(wrong) > LASTING


def test_small_error_in_every_token_is_stopped_on_both_sides(kv, monkeypatch):
    d = kv["V"]
    sigma = torch.exp2((noise_code(d["entry"], d["check"]).float() - 128) / 4)
    tags = d["tags"] + 3 * sigma[..., None]                                 # about 3 in every token, below the limit of 6
    assert score(d["entry"], tags, d["check"]).max() < LIMITS["BF16"]
    with pytest.raises(IntegrityError) as e:
        seal(d["entry"], tags, d["check"], LIMITS, "BF16")
    assert e.value.stage == "compute"
    with monkeypatch.context() as m:                                        # a sender without this test
        m.setattr(handoff, "LASTING", float("inf"))
        payload, rec = seal(d["entry"], tags, d["check"], LIMITS, "BF16")
    with pytest.raises(IntegrityError) as e:
        unseal(payload, rec, d["check"], LIMITS)
    assert e.value.stage == "receive"
