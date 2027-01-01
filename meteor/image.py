"""Meteor MSU-MR image decoding (the JPEG-like part).

Each image packet holds 14 'MCUs' = 14 blocks of 8x8 pixels, side by side.
A full image line is 196 MCUs = 1568 pixels wide and 8 pixels tall,
so every channel needs 14 packets per line.

Inside a packet the blocks are coded like a baseline JPEG:
  Huffman codes (standard JPEG luminance tables) -> DCT coefficients
  -> multiply by a quantization table (scaled by the packet's quality Q)
  -> inverse DCT -> +128 -> 8x8 pixels.
Reference: medet (artlav) met_jpg.pas / huffman.pas, and JPEG Annex K.
"""
import numpy as np

MCU_PER_PACKET = 14
MCU_PER_LINE = 196
WIDTH = MCU_PER_LINE * 8                     # 1568 pixels

# Standard JPEG luminance quantization table (row by row)
STD_QT = np.array([
    16, 11, 10, 16, 24, 40, 51, 61,
    12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77,
    24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103, 99])

# ZIGZAG[i] = position in the coded (zig-zag) order of pixel-grid entry i
ZIGZAG = np.array([
    0, 1, 5, 6, 14, 15, 27, 28,
    2, 4, 7, 13, 16, 26, 29, 42,
    3, 8, 12, 17, 25, 30, 41, 43,
    9, 11, 18, 24, 31, 40, 44, 53,
    10, 19, 23, 32, 39, 45, 52, 54,
    20, 22, 33, 38, 46, 51, 55, 60,
    21, 34, 37, 47, 50, 56, 59, 61,
    35, 36, 48, 49, 57, 58, 62, 63])

# Standard JPEG luminance AC Huffman table: how many codes of each length
# (1..16 bits), then the symbols in order. Symbol = (run << 4) | size.
AC_BITS = [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 125]
AC_VALS = [
    1, 2, 3, 0, 4, 17, 5, 18, 33, 49, 65, 6, 19, 81, 97, 7, 34, 113, 20, 50, 129,
    145, 161, 8, 35, 66, 177, 193, 21, 82, 209, 240, 36, 51, 98, 114, 130, 9, 10,
    22, 23, 24, 25, 26, 37, 38, 39, 40, 41, 42, 52, 53, 54, 55, 56, 57, 58, 67,
    68, 69, 70, 71, 72, 73, 74, 83, 84, 85, 86, 87, 88, 89, 90, 99, 100, 101, 102,
    103, 104, 105, 106, 115, 116, 117, 118, 119, 120, 121, 122, 131, 132, 133,
    134, 135, 136, 137, 138, 146, 147, 148, 149, 150, 151, 152, 153, 154, 162,
    163, 164, 165, 166, 167, 168, 169, 170, 178, 179, 180, 181, 182, 183, 184,
    185, 186, 194, 195, 196, 197, 198, 199, 200, 201, 202, 210, 211, 212, 213,
    214, 215, 216, 217, 218, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234,
    241, 242, 243, 244, 245, 246, 247, 248, 249, 250]
# Standard DC table: category c -> (code length). Codes are canonical.
DC_BITS = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0]
DC_VALS = list(range(12))


def _lookup_table(bits_per_len, vals):
    """Build a 65536-entry table: look at the next 16 bits as a number,
    and the table tells you (symbol, code length). -1 = invalid code."""
    sym = np.full(65536, -1, np.int32)
    length = np.zeros(65536, np.int32)
    code, k = 0, 0
    for n in range(1, 17):                       # canonical Huffman codes
        for _ in range(bits_per_len[n - 1]):
            lo = code << (16 - n)
            hi = (code + 1) << (16 - n)
            sym[lo:hi] = vals[k]
            length[lo:hi] = n
            code += 1
            k += 1
        code <<= 1
    return sym, length


DC_SYM, DC_LEN = _lookup_table(DC_BITS, DC_VALS)
AC_SYM, AC_LEN = _lookup_table(AC_BITS, AC_VALS)

# Inverse DCT as a matrix: block = C.T @ F @ C / 4
_u = np.arange(8)
C = np.cos(np.pi / 16 * (2 * _u[None, :] + 1) * _u[:, None])
C[0] *= 1 / np.sqrt(2)


def quant_table(q):
    """Quantization table for quality q (same formula as medet)."""
    f = 5000 / q if 20 < q < 50 else 200 - 2 * q
    return np.maximum(np.round(f / 100 * STD_QT), 1)


def _value(cat, raw):
    """JPEG stores a number as (category, raw bits). If the top bit is 0,
    the number is negative."""
    if cat == 0:
        return 0
    return raw if raw >> (cat - 1) else raw - (1 << cat) + 1


def decode_mcus(payload, q):
    """Decode the 14 blocks of one packet -> array (8, 112) of pixels,
    or None if the data is broken."""
    bits = np.unpackbits(np.frombuffer(payload, np.uint8))
    bits = np.concatenate([bits, np.zeros(64, np.uint8)])      # room to read past the end
    # window[p] = the 16 bits starting at bit p, as a number (fast 'peek')
    weights = 1 << np.arange(15, -1, -1)
    window = np.lib.stride_tricks.sliding_window_view(bits, 16) @ weights
    nbits = len(bits) - 64

    def take(n):                                  # read n raw bits
        nonlocal pos
        v = int(window[pos]) >> (16 - n) if n else 0
        pos += n
        return v

    qt = quant_table(q)
    blocks = np.zeros((MCU_PER_PACKET, 8, 8))
    pos, dc = 0, 0
    for m in range(MCU_PER_PACKET):
        if pos >= nbits:
            return None
        zz = np.zeros(64)
        cat = DC_SYM[window[pos]]                 # DC = difference to previous block
        if cat < 0:
            return None
        pos += DC_LEN[window[pos]]
        dc += _value(cat, take(cat))
        zz[0] = dc
        k = 1
        while k < 64:                             # AC coefficients
            if pos >= nbits:                      # data ended in mid-block
                return None
            w = window[pos]
            s = AC_SYM[w]
            if s < 0:
                return None
            pos += AC_LEN[w]
            run, size = s >> 4, s & 15
            if run == 0 and size == 0:            # EOB: rest are zeros
                break
            k += run
            if k >= 64:
                return None
            zz[k] = _value(size, take(size))
            k += 1
        F = (zz[ZIGZAG] * qt).reshape(8, 8)       # dequantize, back to 8x8 grid
        blocks[m] = C.T @ F @ C / 4 + 128         # inverse DCT
    return np.clip(blocks, 0, 255).transpose(1, 0, 2).reshape(8, 8 * MCU_PER_PACKET)


def line_period(times):
    """Milliseconds from one image line (8 rows) to the next, measured from
    the time stamps (sorted). The camera scans 6.5 rows per second, so about
    8 / 6.5 s = 1231 ms. The stamps move in steps of 4 ms (1228, 1232, 1232...),
    so the usual distance between two of them, 1232, is a little too long
    (1231.1 measured): after 700 lines the error adds up to half a line. The
    total time divided by the number of lines is exact enough."""
    about = 8000 / 6.5
    n_lines = round((times[-1] - times[0]) / about)
    return (times[-1] - times[0]) / n_lines if n_lines else about


def build_images(packets, apids=(64, 65, 66, 67, 68, 69)):
    """Place every decoded packet in its channel image.
    Row (which 8-pixel line): from the packet's time stamp - all packets of
    one line carry the same time, and lines are ~1.23 s apart.
    Column: from the MCU id (first byte of the data).
    Returns {apid: image (H, 1568) uint8} and decode statistics.
    stats["received"][apid] says which pieces arrived: a (lines, 14) array
    of True/False, one entry per packet (8 rows x 112 pixels). products.py
    uses it to fill the pieces that were lost."""
    img_pk = [p for p in packets if p["apid"] in apids and len(p["data"]) > 6]
    if not img_pk:
        return {}, dict(ok=0, bad=0)
    times = np.unique([p["ms"] for p in img_pk])
    line_ms = line_period(times)
    t0 = times[0]
    n_lines = int(round((times[-1] - t0) / line_ms)) + 1
    images, stats = {}, dict(ok=0, bad=0, received={})
    for p in img_pk:
        mcu_id, q = p["data"][0], p["data"][5]
        if mcu_id + MCU_PER_PACKET > MCU_PER_LINE or q == 0:
            stats["bad"] += 1
            continue
        pix = decode_mcus(p["data"][6:], q)
        if pix is None:
            stats["bad"] += 1
            continue
        stats["ok"] += 1
        img = images.setdefault(p["apid"], np.zeros((8 * n_lines, WIDTH), np.uint8))
        row = int(round((p["ms"] - t0) / line_ms)) * 8
        img[row:row + 8, mcu_id * 8:mcu_id * 8 + pix.shape[1]] = pix
        got = stats["received"].setdefault(
            p["apid"], np.zeros((n_lines, MCU_PER_LINE // MCU_PER_PACKET), bool))
        got[row // 8, mcu_id // MCU_PER_PACKET] = True
    return images, stats
