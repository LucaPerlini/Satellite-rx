"""From decoded bits to CCSDS packets.

  bits -> find sync word (ASM) -> CADUs (1024 bytes each)
       -> derandomize -> Reed-Solomon check/correct
       -> VCDU header -> M_PDU -> CCSDS packets (by APID)
"""
import numpy as np
from meteor.fec import rs_decode

ASM = 0x1ACFFC1D            # Attached Sync Marker, starts every CADU
CADU_BYTES = 1024           # 4 bytes ASM + 1020 bytes coded frame
CADU_BITS = CADU_BYTES * 8
_ASM_PM = 1.0 - 2.0 * np.unpackbits(
    np.array([0x1A, 0xCF, 0xFC, 0x1D], np.uint8)).astype(np.float32)


def asm_correlation(bits):
    """Slide the 32-bit sync word over the bits. At each position:
      +32 = perfect sync word, -32 = perfect *inverted* sync word
      (an inverted stream happens when the phase is off by 180 degrees)."""
    pm = 1.0 - 2.0 * bits.astype(np.float32)
    return np.correlate(pm, _ASM_PM, mode="valid")


def find_ambiguity(soft, n_test=50000):
    """Try all 8 phase/swap cases on a short piece; return (rotation, swap)
    giving the most sync words, plus how many were found."""
    from meteor.compiled import viterbi_decode
    from meteor.fec import fix_ambiguity
    mid = max(0, len(soft) // 2 - n_test // 2)     # middle = strongest signal
    piece = soft[mid:mid + n_test]
    best = (0, False, -1)
    for swap in (False, True):
        for rot in range(4):
            bits = viterbi_decode(fix_ambiguity(piece, rot, swap))
            n = int(np.sum(asm_correlation(bits) >= 26))   # <= 3 wrong bits
            if n > best[2]:
                best = (rot, swap, n)
    return best


def find_cadus(bits, min_corr=24):
    """Return start positions (in bits) of CADUs and whether each is inverted.
    We accept a sync word with up to 4 wrong bits (corr >= 24). A 'flywheel'
    also tries the position 8192 bits after a good frame even when the sync
    word there is damaged: Reed-Solomon will tell us later if it was real."""
    corr = asm_correlation(bits)
    good = np.where(np.abs(corr) >= min_corr)[0]
    starts = set(good.tolist())
    for p in good:                                  # flywheel
        q = p + CADU_BITS
        while q + CADU_BITS <= len(bits) and q not in starts and abs(corr[q]) >= 8:
            starts.add(q)
            q += CADU_BITS
    starts = sorted(p for p in starts if p + CADU_BITS <= len(bits))
    return [(p, corr[p] < 0) for p in starts]


def pn_sequence(n=255):
    """CCSDS pseudo-random sequence, polynomial x^8+x^7+x^5+x^3+1, all-ones
    start. The satellite XORs it onto the frame so the bits keep changing
    (helps the receiver's timing loop). XOR again to undo it."""
    reg = 0xFF
    out = np.zeros(n, np.uint8)
    for i in range(n):
        byte = 0
        for _ in range(8):
            byte = (byte << 1) | (reg & 1)                 # output bit
            fb = (reg ^ (reg >> 3) ^ (reg >> 5) ^ (reg >> 7)) & 1
            reg = (reg >> 1) | (fb << 7)
        out[i] = byte
    return out


PN = pn_sequence()


def decode_cadu(bits, start, inverted):
    """Take one CADU from the bit stream: undo inversion, derandomize,
    Reed-Solomon (4 interleaved codewords). Returns (frame, rs_results)
    where frame is the 1020 corrected bytes and rs_results is a list of
    4 numbers: bytes corrected per codeword, -1 = uncorrectable."""
    b = bits[start + 32:start + CADU_BITS]                 # skip the ASM
    if inverted:
        b = 1 - b
    frame = np.packbits(b) ^ np.resize(PN, 1020)          # derandomize
    results = []
    for k in range(4):                                     # interleave depth 4:
        cw = frame[k::4].copy()                            # byte k, k+4, k+8 ...
        results.append(rs_decode(cw))
        frame[k::4] = cw
    return frame, results


def already_have(good, start):
    """True if a good frame was already found at this place, or a few bits
    away. good: {start position: frame}. Frames are CADU_BITS apart, so
    anything closer than half a frame is the same one."""
    return any(abs(start - s) < CADU_BITS // 2 for s in good)


def decode_all_frames(soft, rotation, swap):
    """Decode the whole stream into good (RS-corrected) frames.

    Why decode twice? The carrier loop sometimes slips by 90 degrees during
    the pass (a 'cycle slip'). A 180 degree slip only inverts the bits (we
    catch that with the inverted sync word), but a 90 degree slip scrambles
    everything. So we Viterbi-decode with `rotation` AND `rotation + 1`:
    together they cover all 4 phases, and each frame is kept from whichever
    version passes Reed-Solomon.
    Returns (frames in time order, stats dict)."""
    from meteor.compiled import viterbi_decode
    from meteor.fec import fix_ambiguity
    good = {}                                   # start position -> frame bytes
    stats = dict(tried=0, ok=0, fixed_bytes=0)
    for rot in (rotation, (rotation + 1) % 4):
        bits = viterbi_decode(fix_ambiguity(soft, rot, swap))
        for start, inverted in find_cadus(bits):
            if already_have(good, start):
                continue
            stats["tried"] += 1
            frame, rs = decode_cadu(bits, start, inverted)
            if min(rs) >= 0:                    # all 4 codewords OK
                good[start] = frame
                stats["ok"] += 1
                stats["fixed_bytes"] += sum(rs)
    stats["expected"] = len(soft) // CADU_BITS   # 8192 symbols per frame
    return [good[k] for k in sorted(good)], stats


def decode_frames_smart(soft, rotation, swap, viterbi=None):
    """Same result as decode_all_frames, less work.

    decode_all_frames runs the (slow) Viterbi decoder twice over the WHOLE
    stream: once with `rotation` and once with `rotation + 1`, to survive
    90 degree cycle slips. But a slip only damages the frames after it, until
    the loop slips back. So here we:
      1. decode everything once with `rotation`,
      2. look where frames are missing,
      3. decode again with `rotation + 1` ONLY around those missing frames.
    On a clean pass step 3 costs almost nothing.

    (Why not differential decoding? Some satellites encode the data
    differentially, which makes the phase ambiguity disappear. The QPSK
    signal of the sample recording does not: 0 sync words that way. M2 3
    and M2 4 do, see undo_differential in oqpsk.py.)"""
    from meteor.compiled import viterbi_decode
    from meteor.fec import fix_ambiguity
    good = {}
    stats = dict(tried=0, ok=0, fixed_bytes=0, from_slip=0)

    def try_frames(bits, offset, from_slip):
        for start, inverted in find_cadus(bits):
            if already_have(good, start + offset):
                continue
            stats["tried"] += 1
            frame, rs = decode_cadu(bits, start, inverted)
            if min(rs) >= 0:
                good[start + offset] = frame
                stats["ok"] += 1
                stats["fixed_bytes"] += sum(rs)
                stats["from_slip"] += from_slip

    # 1. whole stream, main rotation (1 bit out per symbol in)
    try_frames(viterbi_decode(fix_ambiguity(soft, rotation, swap)), 0, 0)

    # 2. good frames start every CADU_BITS. Where two starts are further
    #    apart, frames are missing in between.
    starts = [-CADU_BITS] + sorted(good) + [len(soft)]
    holes = [(a, b) for a, b in zip(starts[:-1], starts[1:])
             if b - a > 1.5 * CADU_BITS]

    # 3. re-decode each hole (+1 frame on each side) with the other rotation
    other = (rotation + 1) % 4
    for a, b in holes:
        s0 = max(0, a)
        s1 = min(len(soft), b + CADU_BITS)
        piece = fix_ambiguity(soft[s0:s1], other, swap)
        try_frames(viterbi_decode(piece), s0, 1)

    stats["expected"] = len(soft) // CADU_BITS
    return [good[k] for k in sorted(good)], stats


# ---------------------------------------------------------------------------
# VCDU -> packets
# ---------------------------------------------------------------------------

def parse_vcdu(frame):
    """Read the header of one (corrected) frame. Layout of the first 892 bytes:
      0-5   VCDU primary header (version, spacecraft id, VCID, frame counter)
      6-7   VCDU insert zone (Meteor: encryption info, normally zero)
      8-9   M_PDU header: 11-bit 'first header pointer'
      10-891 packet zone (882 bytes)"""
    w = (int(frame[0]) << 8) | int(frame[1])
    return dict(
        version=w >> 14,
        scid=(w >> 6) & 0xFF,
        vcid=w & 0x3F,
        counter=(int(frame[2]) << 16) | (int(frame[3]) << 8) | int(frame[4]),
        first_hdr=((int(frame[8]) << 8) | int(frame[9])) & 0x7FF,
        zone=bytes(frame[10:892]),
    )


class PacketAssembler:
    """CCSDS packets are written back-to-back across frames, so one packet
    can start in one frame and end in the next. We glue the packet zones of
    consecutive frames together and cut packets out of that byte stream.
    After a missing frame we restart at the 'first header pointer', which
    says where the first new packet begins in this frame (2047 = none)."""

    def __init__(self):
        self.buf = b""
        self.last_counter = None
        self.synced = False

    def push(self, vcdu):
        """Feed one frame; returns the list of complete packets (bytes)."""
        fhp = vcdu["first_hdr"]
        continuous = (self.last_counter is not None and
                      vcdu["counter"] == (self.last_counter + 1) % (1 << 24))
        self.last_counter = vcdu["counter"]
        if continuous and self.synced:
            self.buf += vcdu["zone"]
        elif fhp != 2047:                       # (re)start at a packet start
            self.buf = vcdu["zone"][fhp:]
            self.synced = True
        else:
            self.synced = False
            self.buf = b""
            return []

        packets = []
        while len(self.buf) >= 6:
            length = ((self.buf[4] << 8) | self.buf[5]) + 7   # header + data
            if len(self.buf) < length:
                break
            packets.append(self.buf[:length])
            self.buf = self.buf[length:]
        return packets


def parse_packet(pkt):
    """CCSDS packet primary header (6 bytes) + Meteor time stamp (8 bytes)."""
    w = (pkt[0] << 8) | pkt[1]
    return dict(
        apid=w & 0x7FF,
        seq=((pkt[2] << 8) | pkt[3]) & 0x3FFF,
        ms=(pkt[8] << 24) | (pkt[9] << 16) | (pkt[10] << 8) | pkt[11],  # ms of day
        data=pkt[14:],          # for image APIDs: MCU id, headers, JPEG data
    )
