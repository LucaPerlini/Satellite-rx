"""Forward error correction for Meteor LRPT.

Two layers protect the data, and we undo them in this order:
  1. Convolutional code (rate 1/2, K=7)  -> undone by the Viterbi decoder
  2. Reed-Solomon RS(255,223)            -> undone by rs_decode

Reference for every constant here: CCSDS 131.0-B (TM Synchronization and
Channel Coding) and the open-source Meteor decoder "medet" (artlav).
"""
import numpy as np

# ---------------------------------------------------------------------------
# 1. QPSK symbols -> soft bits
# ---------------------------------------------------------------------------

def qpsk_soft_bits(symbols):
    """Each QPSK symbol carries 2 coded bits: one on I, one on Q.
    We keep the *soft* value (how far from zero), not just the sign:
    the Viterbi decoder trusts strong values more than weak ones.
    Convention: positive value = bit 0, negative value = bit 1.
    Returns an array of shape (N, 2): column 0 = I, column 1 = Q."""
    s = symbols / np.sqrt(np.mean(np.abs(symbols) ** 2))
    return np.stack([s.real, s.imag], axis=1).astype(np.float32)


def fix_ambiguity(soft, rotation, swap):
    """QPSK looks the same after a 90 degree rotation, so the carrier loop
    can lock in any of 4 positions, and I/Q may be swapped. We cannot know
    which from the symbols alone: we try each case and keep the one where
    the sync word appears.
      rotation = 0..3 (times 90 degrees), swap = True/False"""
    i, q = soft[:, 0], soft[:, 1]
    if swap:
        i, q = q, i
    for _ in range(rotation):          # multiply by j: (I, Q) -> (-Q, I)
        i, q = -q, i
    return np.stack([i, q], axis=1)


# ---------------------------------------------------------------------------
# 2. Convolutional code, rate 1/2, constraint length K=7
# ---------------------------------------------------------------------------
# CCSDS generators G1=171 (octal) and G2=133 (octal). Written with the newest
# input bit in bit 0 they become 0x4F and 0x6D (same numbers medet uses).
# Meteor sends both outputs as they are (no inverted output).
G1, G2 = 0x4F, 0x6D


def _parity(x):
    return bin(x).count("1") & 1


def conv_encode(bits):
    """Encode bits (0/1 array) -> coded bits, 2 per input bit (G1 then G2).
    Used to test the decoder and to measure the channel bit error rate."""
    reg = 0
    out = np.zeros(2 * len(bits), dtype=np.uint8)
    for n, b in enumerate(bits):
        reg = ((reg << 1) | int(b)) & 0x7F     # 7-bit shift register
        out[2 * n] = _parity(reg & G1)
        out[2 * n + 1] = _parity(reg & G2)
    return out


# Trellis tables. A state is the last 6 input bits (newest in bit 0).
# Each new state s has exactly 2 possible previous states:
#   prev0 = s >> 1          and          prev1 = (s >> 1) | 32
# and the input bit that leads into s is (s & 1).
_STATES = np.arange(64)
_PREV = np.stack([_STATES >> 1, (_STATES >> 1) | 32])            # (2, 64)
# Expected coded bits on each branch, as +1 (bit 0) / -1 (bit 1)
_EXP1 = np.zeros((2, 64), np.float32)
_EXP2 = np.zeros((2, 64), np.float32)
for _k in range(2):
    for _s in range(64):
        _reg = (int(_PREV[_k, _s]) << 1) | (_s & 1)
        _EXP1[_k, _s] = 1 - 2 * _parity(_reg & G1)
        _EXP2[_k, _s] = 1 - 2 * _parity(_reg & G2)


def viterbi_decode(soft, block=4096, margin=256):
    """Soft-decision Viterbi decoder.
    soft: (N, 2) soft coded bits (one row per QPSK symbol).
    Returns N decoded bits (0/1).

    Speed trick: a Python loop over millions of bits is slow, so we cut the
    stream into blocks and decode ALL blocks at the same time (numpy works on
    the block axis). Each block gets `margin` extra symbols on both sides so
    the decoder has settled before and after the part we keep.
    block=4096 (was 65536): more, shorter blocks side by side = fewer loop
    steps. Gives exactly the same bits (checked), ~6x faster on short pieces."""
    n = len(soft)
    nblk = max(1, int(np.ceil(n / block)))
    L = block + 2 * margin
    # index of the symbol each block reads at each step (outside 0..n-1 -> zeros)
    idx = np.arange(nblk)[:, None] * block - margin + np.arange(L)[None, :]
    valid = (idx >= 0) & (idx < n)
    r = np.where(valid[..., None], soft[np.clip(idx, 0, n - 1)], 0.0)   # (B, L, 2)

    metric = np.zeros((nblk, 64), np.float32)      # path metric of each state
    decisions = np.zeros((L, nblk, 8), np.uint8)   # which predecessor won (packed bits)
    for t in range(L):
        r1 = r[:, t, 0:1]
        r2 = r[:, t, 1:2]
        # candidate metric through prev0 and through prev1 (higher = better)
        m0 = metric[:, _PREV[0]] + r1 * _EXP1[0] + r2 * _EXP2[0]
        m1 = metric[:, _PREV[1]] + r1 * _EXP1[1] + r2 * _EXP2[1]
        pick1 = m1 > m0
        metric = np.where(pick1, m1, m0)
        metric -= metric.max(axis=1, keepdims=True)          # keep numbers small
        decisions[t] = np.packbits(pick1, axis=1)

    # Traceback: start from the best final state and walk backwards
    state = metric.argmax(axis=1)
    rows = np.arange(nblk)
    bits = np.zeros((nblk, L), np.uint8)
    for t in range(L - 1, -1, -1):
        bits[:, t] = state & 1
        d = (decisions[t, rows, state >> 3] >> (7 - (state & 7))) & 1
        state = (state >> 1) | (d.astype(np.int64) << 5)

    return bits[:, margin:margin + block].reshape(-1)[:n]


# ---------------------------------------------------------------------------
# 3. Reed-Solomon RS(255,223), CCSDS flavour, corrects up to 16 bad bytes
# ---------------------------------------------------------------------------
# Galois field GF(256) built from the polynomial x^8+x^7+x^2+x+1 (0x187).
# CCSDS uses beta = alpha^11 as the code's base element and the 32 parity
# "roots" beta^112 ... beta^143. Meteor uses the conventional byte layout
# (no "dual basis" conversion) - checked against medet's ecc.pas.
_alpha = np.zeros(255, np.int64)
_v = 1
for _i in range(255):
    _alpha[_i] = _v
    _v <<= 1
    if _v & 0x100:
        _v ^= 0x187
EXP = _alpha[(11 * np.arange(510)) % 255]       # EXP[k] = beta^k  (doubled length)
LOG = np.zeros(256, np.int64)                   # LOG[EXP[k]] = k
LOG[EXP[:255]] = np.arange(255)
FCR = 112                                       # first root is beta^112
NPAR = 32                                       # 32 parity bytes


def gf_mul(a, b):
    if a == 0 or b == 0:
        return 0
    return int(EXP[LOG[a] + LOG[b]])


def gf_inv(a):
    return int(EXP[255 - LOG[a]])


def _poly_eval(p, x):
    """Evaluate polynomial p (p[0] = constant term) at x."""
    y = 0
    for c in reversed(p):
        y = gf_mul(y, x) ^ c
    return y


# Syndrome matrix: byte i of the block is the coefficient of x^(254-i)
_SYN_POW = ((FCR + np.arange(NPAR))[:, None] * (254 - np.arange(255))[None, :]) % 255


def rs_decode(block):
    """Correct one 255-byte codeword in place.
    Returns number of corrected bytes, or -1 if it cannot be fixed."""
    data = np.asarray(block, dtype=np.int64)
    # Syndromes: S_j = codeword evaluated at beta^(112+j). All zero = no error.
    nz = data != 0
    terms = np.where(nz, EXP[(LOG[data][None, :] + _SYN_POW) % 255], 0)
    S = [int(x) for x in np.bitwise_xor.reduce(terms, axis=1)]
    if not any(S):
        return 0

    # Berlekamp-Massey: find the error locator polynomial Lambda(x)
    lam, prev = [1], [1]
    L, m, b = 0, 1, 1
    for n in range(NPAR):
        d = S[n]
        for i in range(1, L + 1):
            if i < len(lam):
                d ^= gf_mul(lam[i], S[n - i])
        if d == 0:
            m += 1
            continue
        coef = gf_mul(d, gf_inv(b))
        new = lam + [0] * max(0, len(prev) + m - len(lam))
        for i, p in enumerate(prev):
            new[i + m] ^= gf_mul(coef, p)
        if 2 * L <= n:
            L, prev, b, m = n + 1 - L, lam, d, 1
        else:
            m += 1
        lam = new
    lam = lam[:L + 1]
    if L > NPAR // 2:
        return -1

    # Chien search: error at byte i  <=>  Lambda(beta^-(254-i)) == 0
    positions = [i for i in range(255)
                 if _poly_eval(lam, int(EXP[(255 - (254 - i)) % 255])) == 0]
    if len(positions) != L:
        return -1

    # Forney: error values. Omega(x) = S(x) * Lambda(x) mod x^32
    omega = [0] * NPAR
    for i in range(NPAR):
        for j in range(min(i, L) + 1):
            omega[i] ^= gf_mul(S[i - j], lam[j])
    dlam = [lam[i] if i % 2 == 1 else 0 for i in range(1, len(lam))]   # derivative
    for i in positions:
        X = int(EXP[254 - i])
        Xinv = gf_inv(X)
        num = gf_mul(_poly_eval(omega, Xinv), int(EXP[((1 - FCR) * LOG[X]) % 255]))
        den = _poly_eval(dlam, Xinv)
        if den == 0:
            return -1
        block[i] ^= gf_mul(num, gf_inv(den))
    return L


def rs_encode(msg):
    """Systematic RS encoder (223 bytes -> 255 bytes). Only used for tests."""
    g = [1]                                   # generator = prod (x - beta^(112+j))
    for j in range(NPAR):
        root = int(EXP[FCR + j])
        g = [0] + g
        for i in range(len(g) - 1):
            g[i] ^= gf_mul(g[i + 1], root)
    g = g[::-1]                               # highest degree first
    buf = list(msg) + [0] * NPAR
    for i in range(len(msg)):
        c = buf[i]
        if c:
            for j in range(1, len(g)):
                buf[i + j] ^= gf_mul(g[j], c)
    return np.array(list(msg) + buf[len(msg):], dtype=np.uint8)
