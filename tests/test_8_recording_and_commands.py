"""The recorder (with a pretend dongle), wav formats, and the commands."""
import os
import stat
import sys
import wave

import numpy as np
import pytest
from scipy.io import wavfile

from meteor import capture, config, pipeline
from meteor.__main__ import main
from meteor.io import load_iq, load_iq_segment, wav_info
from transmitter import (bits_to_symbols, frames_to_bits, random_frames,
                         save_wav, symbols_to_iq)


@pytest.fixture
def pretend_dongle(tmp_path, monkeypatch):
    """A program called rtl_sdr that sends a 20 kHz tone, as many samples as
    asked with -n (or forever, with FOREVER=1)."""
    program = tmp_path / "rtl_sdr"
    program.write_text(f"""#!{sys.executable}
import os, sys
import numpy as np
left = int(sys.argv[sys.argv.index("-n") + 1])
n = np.arange(150_000)                       # 0.1 s, a whole number of turns
x = 0.5 * np.exp(2j * np.pi * 20_000 * n / 1_500_000)
raw = np.stack([x.real, x.imag], 1) * 127.5 + 127.5
raw = raw.round().astype(np.uint8).tobytes()
while left > 0 or os.environ.get("FOREVER"):
    sys.stdout.buffer.write(raw)
    left -= 150_000
""")
    program.chmod(program.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])


def test_recording_keeps_the_signal(tmp_path, pretend_dongle):
    path = str(tmp_path / "rec.wav")
    capture.record_wav(path, 137_900_000, 2, gain=40)
    fs, length = wav_info(path)
    assert fs == 187_500 and length == 2
    fs, iq = load_iq_segment(path, 0.5, 1)
    spectrum = np.abs(np.fft.fft(iq))
    assert np.argmax(spectrum) == 20_000                     # 1 s -> 1 Hz per bin
    assert np.sort(spectrum)[-2] < spectrum.max() / 100      # and nothing else


def test_recorder_stops_when_the_disk_is_full(tmp_path, pretend_dongle, monkeypatch):
    """It used to hang: rtl_sdr kept waiting for somebody to read its samples."""
    monkeypatch.setenv("FOREVER", "1")

    def disk_full(self, data):
        raise OSError("No space left on device")
    monkeypatch.setattr(wave.Wave_write, "writeframes", disk_full)
    with pytest.raises(OSError, match="No space"):
        capture.record_wav(str(tmp_path / "rec.wav"), 137_900_000, 2, gain=40)


def test_8_bit_wav(tmp_path):
    """Some SDR programs save 8-bit wavs, where silence is 128, not 0."""
    tone = np.exp(2j * np.pi * 1000 * np.arange(18_750) / 187_500)
    pair = np.stack([tone.real, tone.imag], 1)
    wavfile.write(tmp_path / "8.wav", 187_500, (pair * 100 + 128).astype(np.uint8))
    _, iq = load_iq(tmp_path / "8.wav")
    assert abs(iq.mean()) < 0.01


def test_mono_wav_gives_a_clear_message(tmp_path):
    wavfile.write(tmp_path / "mono.wav", 48_000, np.zeros(1000, np.int16))
    with pytest.raises(ValueError, match="2 channels"):
        load_iq(tmp_path / "mono.wav")


@pytest.mark.parametrize("length", [4, 50, 63, 65.5, 125.9, 300])
def test_chunks_cover_the_whole_recording(tmp_path, monkeypatch, length):
    """The pieces must reach the last second and overlap by 3 s."""
    chunks = []
    monkeypatch.setattr(pipeline, "wav_info", lambda path: (187_500, length))
    monkeypatch.setattr(pipeline, "load_iq_segment",
                        lambda path, t, n: chunks.append((t, t + n)) or (187_500, None))
    monkeypatch.setattr(pipeline, "decode_chunk", lambda *a, **k: (
        [], dict(ok=0, expected=0, evm=0.0)))
    pipeline.decode_file("x.wav", out_folder=str(tmp_path))
    assert chunks[0][0] == 0 and chunks[-1][1] == length
    assert all(end - start == 3 for (_, end), (start, _) in zip(chunks, chunks[1:]))
    assert all(b - a <= config.CHUNK_S + 9 for a, b in chunks)


def test_command_line(tmp_path, monkeypatch):
    """`decode x.wav --modulation oqpsk` ignored the modulation without --sat."""
    monkeypatch.setattr(config, "OUTPUT_DIR", str(tmp_path / "output"))
    symbols = bits_to_symbols(frames_to_bits(random_frames(45)), oqpsk=True)
    save_wav(tmp_path / "x.wav", symbols_to_iq(symbols, oqpsk=True))
    monkeypatch.setattr(sys, "argv", ["meteor", "decode", str(tmp_path / "x.wav"),
                                      "--modulation", "oqpsk"])
    main()
    log = next((tmp_path / "output").glob("*/log.txt")).read_text()
    frames_ok = int(log.split("frames        : ")[1].split()[0])
    assert frames_ok >= 43


def test_recipe_typo_is_caught_before_decoding(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["meteor", "decode", "x.wav", "--rgb", "compsite"])
    with pytest.raises(SystemExit, match="Known: composite"):
        main()
