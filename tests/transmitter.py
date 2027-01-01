"""A tiny Meteor satellite in software: the receiver chain, run backwards.

    picture -> JPEG blocks -> packets -> frames -> Reed-Solomon -> randomize
            -> sync word -> convolutional code -> QPSK / OQPSK -> noise -> IQ

Why: the tests need signals where the right answer is KNOWN. With a real
recording we can only see that "something decodes"; here we can compare every
bit, packet and pixel with what was sent. It also means the tests need no
recording (those are too big for GitHub).
"""
import numpy as np
from scipy.signal import fftconvolve, resample_poly

from meteor.fec import conv_encode, rs_encode
from meteor.frames import PN
from meteor.image import (AC_BITS, AC_VALS, C, DC_BITS, DC_VALS, ZIGZAG,
                          quant_table)
from meteor.resample import rrc_taps

FS = 187_500                # sample rate of the recordings
SYMBOL_RATE = 72_000
ASM_BYTES = bytes([0x1A, 0xCF, 0xFC, 0x1D])
ZONE_BYTES = 882            # packet bytes in one frame


# ---------------------------------------------------------------------------
# picture -> packets
# ---------------------------------------------------------------------------

def _huffman_codes(bits_per_len, vals):
    """{symbol: code as a text of 0s and 1s}, from the JPEG table format."""
    codes, code, k = {}, 0, 0
    for length in range(1, 17):
        for _ in range(bits_per_len[length - 1]):
            codes[vals[k]] = format(code, f"0{length}b")
            code += 1
            k += 1
        code <<= 1
    return codes


DC_CODE = _huffman_codes(DC_BITS, DC_VALS)
AC_CODE = _huffman_codes(AC_BITS, AC_VALS)


def _number(v):
    """JPEG number: (how many bits, the bits). Negative = bits flipped."""
    size = int(abs(v)).bit_length()
    if size == 0:
        return 0, ""
    return size, format(v if v > 0 else v + (1 << size) - 1, f"0{size}b")


def encode_mcus(pixels, q):
    """(8, 112) pixels -> JPEG data of one packet. Inverse of decode_mcus."""
    text, last_dc = "", 0
    for m in range(14):
        block = pixels[:, 8 * m:8 * m + 8].astype(float) - 128
        F = (C @ block @ C.T / 4).ravel()                    # DCT
        levels = np.rint(F / quant_table(q)).astype(int)
        zz = np.zeros(64, int)
        zz[ZIGZAG] = levels
        size, raw = _number(zz[0] - last_dc)
        last_dc = zz[0]
        text += DC_CODE[size] + raw
        zeros = 0
        last = np.max(np.flatnonzero(zz[1:]), initial=-1) + 1   # last non-zero
        for v in zz[1:last + 1]:
            if v == 0:
                zeros += 1
                continue
            while zeros > 15:
                text += AC_CODE[0xF0]                        # "16 zeros"
                zeros -= 16
            size, raw = _number(v)
            text += AC_CODE[(zeros << 4) | size] + raw
            zeros = 0
        if last < 63:
            text += AC_CODE[0]                               # "rest is zero"
    text += "0" * (-len(text) % 8)
    return bytes(int(text[i:i + 8], 2) for i in range(0, len(text), 8))


def make_packet(apid, seq, ms, mcu_id, pixels, q=80):
    """One CCSDS packet: 6 bytes header, 8 bytes time, 6 bytes, JPEG data."""
    body = bytes(2) + int(ms).to_bytes(4, "big") + bytes(2)
    body += bytes([mcu_id, 0, 0, 0, 0, q]) + encode_mcus(pixels, q)
    length = len(body) - 1
    return bytes([0x08 | apid >> 8, apid & 255, 0xC0 | seq >> 8, seq & 255,
                  length >> 8, length & 255]) + body


def picture_to_packets(picture, apid=64, first_ms=40_000_000, line_ms=8000 / 6.5):
    """(8 * lines, 1568) uint8 picture -> list of packets (bytes)."""
    packets = []
    for line in range(len(picture) // 8):
        for k in range(14):
            piece = picture[8 * line:8 * line + 8, 112 * k:112 * k + 112]
            packets.append(make_packet(apid, len(packets) % 16384,
                                       first_ms + line * line_ms, 14 * k, piece))
    return packets


# ---------------------------------------------------------------------------
# packets -> frames -> bits -> symbols -> IQ
# ---------------------------------------------------------------------------

def packets_to_frames(packets):
    """Packets back to back in frames of 1020 bytes (with Reed-Solomon).
    An idle packet (APID 2047, ignored by the receiver) fills the last one."""
    rest = -sum(len(p) for p in packets) % ZONE_BYTES
    if rest < 20:
        rest += ZONE_BYTES
    idle = bytes([0x0F, 0xFF, 0xC0, 0]) + (rest - 7).to_bytes(2, "big")
    packets = packets + [idle.ljust(rest, b"\0")]
    starts = np.cumsum([0] + [len(p) for p in packets]).tolist()
    stream = b"".join(packets)
    frames = []
    for n in range(len(stream) // ZONE_BYTES):
        a = n * ZONE_BYTES
        here = [s - a for s in starts if a <= s < a + ZONE_BYTES]
        pointer = here[0] if here else 2047                  # first packet start
        zone = stream[a:a + ZONE_BYTES]
        head = bytes([0x40, 5]) + n.to_bytes(3, "big") + bytes(3)
        frames.append(protect(head + pointer.to_bytes(2, "big") + zone))
    return frames


def protect(data):
    """892 bytes -> 1020 bytes: 4 interleaved Reed-Solomon codewords."""
    frame = np.zeros(1020, np.uint8)
    data = np.frombuffer(data, np.uint8)
    for k in range(4):
        frame[k::4] = rs_encode([int(x) for x in data[k::4]])
    return frame


def random_frames(n, seed=0):
    """n valid frames with random contents (the frame number in bytes 2-4)."""
    rng = np.random.default_rng(seed)
    return [protect(bytes([0x40, 5]) + i.to_bytes(3, "big") + rng.bytes(887))
            for i in range(n)]


def frames_to_bits(frames):
    """Add the randomizer and the sync word."""
    pn = np.resize(PN, 1020)
    sync = np.frombuffer(ASM_BYTES, np.uint8)
    return np.unpackbits(np.concatenate([np.r_[sync, f ^ pn] for f in frames]))


def bits_to_symbols(bits, oqpsk=False):
    """Bits -> one complex symbol per bit (rate 1/2 code, 2 bits per symbol).
    M2 3 and M2 4 (oqpsk) also send a 1 as "change", a 0 as "no change"."""
    if oqpsk:
        bits = np.cumsum(bits) % 2
    coded = 1 - 2.0 * conv_encode(bits).reshape(-1, 2)       # bit 0 -> +1
    return coded[:, 0] + 1j * coded[:, 1]


def symbols_to_iq(symbols, oqpsk=False, offset_hz=1100, drift_hz_s=-20,
                  es_n0_db=12, seed=0, quiet_s=0):
    """Shape the pulses, add Doppler and noise. es_n0_db = signal to noise
    ratio per symbol. quiet_s = seconds of only noise before and after."""
    sps = 8
    i, q = np.zeros(len(symbols) * sps), np.zeros(len(symbols) * sps)
    i[::sps] = symbols.real
    q[sps // 2 if oqpsk else 0::sps] = symbols.imag          # Q half a symbol late
    beta = 0.5 if oqpsk else 0.6
    iq = fftconvolve(i + 1j * q, rrc_taps(sps, 16, beta), "same")
    iq = resample_poly(iq, 125, 384)                         # 576 kHz -> 187.5 kHz
    t = np.arange(len(iq)) / FS
    iq *= np.exp(1j * (2 * np.pi * (offset_hz * t + drift_hz_s * t ** 2 / 2) + 0.7))
    iq /= np.sqrt(np.mean(np.abs(iq) ** 2))
    noise_power = FS / SYMBOL_RATE / 10 ** (es_n0_db / 10)
    iq = np.pad(iq, int(quiet_s * FS))
    return iq + np.sqrt(noise_power) * white_noise(len(iq), seed)


def white_noise(n, seed=0):
    """Complex noise with average power 1."""
    rng = np.random.default_rng(seed)
    return (rng.normal(size=n) + 1j * rng.normal(size=n)) / np.sqrt(2)


def save_wav(path, iq, fs=FS):
    """Stereo 16-bit wav, left = I, right = Q, like the real recordings."""
    from scipy.io import wavfile
    iq = iq / np.abs(iq).max() * 20000
    wavfile.write(path, fs, np.stack([iq.real, iq.imag], 1).astype(np.int16))


def sample_picture(lines):
    """A smooth picture with a few hard edges, (8 * lines, 1568) uint8."""
    y, x = np.mgrid[0:8 * lines, 0:1568]
    picture = 128 + 60 * np.sin(x / 90) * np.cos(y / 25) + 40 * ((x // 200) % 2)
    return picture.clip(0, 255).astype(np.uint8)


