"""The compiled loops must do exactly what the readable ones do."""
import numpy as np
import pytest

from meteor import compiled, fec, timing, tracking
from meteor.resample import matched_filter, resample_to_sps
from transmitter import FS, SYMBOL_RATE, symbols_to_iq

pytest.importorskip("numba")


@pytest.fixture(scope="module")
def samples():
    """20 000 noisy QPSK symbols at 2 samples per symbol."""
    bits = np.random.default_rng(1).choice([-1.0, 1.0], (20_000, 2))
    iq = symbols_to_iq(bits @ [1, 1j], offset_hz=5, es_n0_db=8)
    iq, _ = resample_to_sps(iq, FS, SYMBOL_RATE, 4)
    return timing.to_2sps(matched_filter(iq, 4), 4)


def test_loops_give_the_same_symbols(samples):
    readable = timing.gardner_timing(samples)
    fast = compiled.gardner_timing(samples)
    assert np.allclose(readable, fast, atol=1e-9)
    assert np.allclose(tracking.dd_carrier_tracking(readable),
                       compiled.dd_carrier_tracking(readable), atol=1e-9)


@pytest.mark.parametrize("length", [10, 4096, 100_000])
def test_viterbi_gives_the_same_bits(length):
    bits = np.random.default_rng(0).integers(0, 2, length)
    soft = 1 - 2.0 * fec.conv_encode(bits).reshape(-1, 2)
    soft += np.random.default_rng(1).normal(0, 0.7, soft.shape)      # 3 dB
    soft = soft.astype(np.float32)
    assert np.array_equal(compiled.viterbi_decode(soft), fec.viterbi_decode(soft))


def test_receiver_also_works_without_numba(samples, monkeypatch):
    with_numba = compiled.gardner_timing(samples)
    monkeypatch.setattr(compiled, "njit", None)
    assert np.allclose(compiled.gardner_timing(samples), with_numba, atol=1e-9)
