"""Everything together: a picture goes up to the fake satellite, comes down
as a .wav, and decode_file must give the same picture back."""
import os

import numpy as np
import pytest
from PIL import Image

from meteor.pipeline import decode_file
from transmitter import (bits_to_symbols, frames_to_bits, packets_to_frames,
                         picture_to_packets, sample_picture, save_wav, symbols_to_iq)


@pytest.mark.parametrize("modulation", ["qpsk", "oqpsk"])
def test_picture_to_picture(tmp_path, modulation):
    oqpsk = modulation == "oqpsk"
    picture = sample_picture(40)
    frames = packets_to_frames(picture_to_packets(picture))
    symbols = bits_to_symbols(frames_to_bits(frames), oqpsk)
    save_wav(tmp_path / "pass.wav",
             symbols_to_iq(symbols, oqpsk, es_n0_db=10, quiet_s=2))

    sat = dict(name="TEST", symbol_rate=72000, modulation=modulation)
    summary = decode_file(str(tmp_path / "pass.wav"), sat=sat,
                          out_folder=str(tmp_path / "out"))

    assert summary["frames_ok"] >= len(frames) - 3           # the edges may go
    assert os.path.exists(tmp_path / "out" / "log.txt")
    got = np.array(Image.open(tmp_path / "out" / "channel_64.png").convert("L")).astype(int)
    # the first line can be missing: find which line of the picture is on top
    lines = len(got) // 8
    errors = [np.median(np.abs(got - picture[8 * k:8 * k + len(got)]))
              for k in range(40 - lines + 1)]
    assert lines >= 36
    assert min(errors) <= 2
