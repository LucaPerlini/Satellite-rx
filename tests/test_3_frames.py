"""Step 6b second half and 6c: sync words, frames, packets."""
import numpy as np
import pytest

from meteor.fec import qpsk_soft_bits
from meteor.frames import (PN, PacketAssembler, decode_all_frames, decode_cadu,
                           decode_frames_smart, find_ambiguity, find_cadus,
                           parse_packet, parse_vcdu)
from transmitter import (bits_to_symbols, frames_to_bits, packets_to_frames,
                         picture_to_packets, random_frames, sample_picture)


def same_frames(a, b):
    return len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b))


def test_randomizer_start():
    """The first bytes given in the CCSDS standard (131.0-B)."""
    assert PN[:5].tolist() == [0xFF, 0x48, 0x0E, 0xC0, 0x9A]


def test_frames_are_found_also_inverted():
    frames = random_frames(3)
    bits = np.r_[np.zeros(77, np.uint8), frames_to_bits(frames)]
    for stream, is_inverted in ((bits, False), (1 - bits, True)):
        found = {p: inv for p, inv in find_cadus(stream)}
        for k, frame in enumerate(frames):
            start = 77 + 8192 * k
            assert found[start] == is_inverted
            got, rs = decode_cadu(stream, start, is_inverted)
            assert np.array_equal(got, frame) and rs == [0, 0, 0, 0]


@pytest.mark.parametrize("turns", range(4))
@pytest.mark.parametrize("swap", [False, True])
def test_any_phase_and_swap_decodes(turns, swap):
    """The receiver cannot know these 8 cases: it must find the right one."""
    frames = random_frames(6)
    symbols = bits_to_symbols(frames_to_bits(frames)) * 1j ** turns
    if swap:
        symbols = symbols.imag + 1j * symbols.real
    soft = qpsk_soft_bits(symbols)
    rotation, swapped, n_sync = find_ambiguity(soft)
    assert n_sync > 0
    got, _ = decode_frames_smart(soft, rotation, swapped)
    assert same_frames(got, frames)


def test_cycle_slip_in_the_middle():
    """The phase jumps 90 degrees halfway: at most the frame it hits is lost."""
    frames = random_frames(10)
    symbols = bits_to_symbols(frames_to_bits(frames))
    symbols[5 * 8192 + 4000:] *= 1j
    soft = qpsk_soft_bits(symbols)
    for decoder in (decode_all_frames, decode_frames_smart):
        got, stats = decoder(soft, 0, False)
        assert same_frames(got, frames[:5] + frames[6:]), decoder.__name__


def test_packets_are_put_back_together():
    """Packets run across frame borders. Losing one frame must only cost the
    packets that touch it."""
    sent = picture_to_packets(sample_picture(6))
    frames = packets_to_frames(sent)

    def receive(frames):
        assembler = PacketAssembler()
        packets = [p for f in frames for p in assembler.push(parse_vcdu(f))]
        return [p for p in packets if parse_packet(p)["apid"] == 64]

    assert receive(frames) == sent
    got = receive(frames[:4] + frames[5:])
    edge = np.cumsum([0] + [len(p) for p in sent])
    untouched = [p for p, a, b in zip(sent, edge[:-1], edge[1:])
                 if b <= 4 * 882 or a >= 5 * 882]
    assert got == untouched


def test_packet_header():
    p = parse_packet(picture_to_packets(sample_picture(1), apid=68)[3])
    assert (p["apid"], p["seq"], p["ms"], p["data"][0]) == (68, 3, 40_000_000, 42)


@pytest.mark.parametrize("before", [0, 100, 4095, 4096, 4097])
def test_no_frame_is_lost_wherever_the_first_one_starts(before):
    """`before` = bits before the first frame. 4096 (half a frame) lost 5 of 12."""
    frames = random_frames(12)
    bits = np.r_[np.random.default_rng(0).integers(0, 2, before), frames_to_bits(frames)]
    soft = qpsk_soft_bits(bits_to_symbols(bits))
    for decoder in (decode_all_frames, decode_frames_smart):
        got, _ = decoder(soft, 0, False)
        assert same_frames(got, frames), decoder.__name__
