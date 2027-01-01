"""Step 6b, first half: Viterbi and Reed-Solomon."""
import numpy as np
import pytest

from meteor.fec import conv_encode, rs_decode, rs_encode, viterbi_decode


def noisy_soft_bits(bits, es_n0_db, seed=0):
    """Encode, send as QPSK with noise, return the soft bits."""
    clean = 1 - 2.0 * conv_encode(bits).reshape(-1, 2)
    sigma = np.sqrt(1 / 10 ** (es_n0_db / 10))       # per axis, symbol energy 2
    noise = np.random.default_rng(seed).normal(size=clean.shape)
    return (clean + sigma * noise).astype(np.float32)


def test_encoder_first_bits():
    """A single 1 makes the code show its two generators, 171 and 133 octal."""
    out = conv_encode([1, 0, 0, 0, 0, 0, 0])
    assert "".join(map(str, out[0::2])) == format(0o171, "07b")
    assert "".join(map(str, out[1::2])) == format(0o133, "07b")


def test_viterbi_without_noise():
    bits = np.random.default_rng(0).integers(0, 2, 10_000)   # longer than 2 blocks
    assert np.array_equal(viterbi_decode(noisy_soft_bits(bits, 60)), bits)


def test_viterbi_repairs_noise():
    """At 3 dB about 8 % of the coded bits are wrong, after Viterbi < 0.05 %."""
    bits = np.random.default_rng(0).integers(0, 2, 50_000)
    soft = noisy_soft_bits(bits, 3)
    before = np.mean((soft < 0).ravel() != conv_encode(bits))
    after = np.mean(viterbi_decode(soft) != bits)
    assert 0.06 < before < 0.10
    assert after < 0.0005


@pytest.mark.parametrize("n_errors", [0, 1, 8, 16])
def test_reed_solomon_repairs_up_to_16_bytes(n_errors):
    rng = np.random.default_rng(n_errors)
    good = rs_encode([int(x) for x in rng.integers(0, 256, 223)])
    bad = good.copy()
    where = rng.choice(255, n_errors, replace=False)
    bad[where] ^= rng.integers(1, 256, n_errors).astype(np.uint8)
    assert rs_decode(bad) == n_errors
    assert np.array_equal(bad, good)


def test_reed_solomon_refuses_too_many_errors():
    rng = np.random.default_rng(5)
    for _ in range(20):
        bad = rs_encode([int(x) for x in rng.integers(0, 256, 223)])
        bad[rng.choice(255, 40, replace=False)] ^= 0x55
        assert rs_decode(bad) == -1
