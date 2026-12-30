import pytest
import torch

from kvwitness import IntegrityError, digest, handoff, seal, unseal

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
