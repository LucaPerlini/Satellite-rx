"""Step 6d: JPEG blocks, picture, gaps, colours."""
import numpy as np

from meteor.frames import parse_packet
from meteor.image import build_images, decode_mcus
from meteor.pipeline import clean_packets
from meteor.products import fill_gaps, make_rgb
from transmitter import encode_mcus, picture_to_packets, sample_picture


def test_jpeg_block_comes_back():
    piece = sample_picture(1)[:, 112:224]
    for q, error in ((30, 15), (80, 6), (100, 1)):        # better quality, less error
        got = decode_mcus(encode_mcus(piece, q), q)
        assert np.abs(got - piece).max() <= error, q


def test_picture_comes_back_and_lost_packets_stay_black():
    picture = sample_picture(5)
    packets = [parse_packet(p) for p in picture_to_packets(picture)]
    lost = 2 * 14 + 3                                     # line 2, piece 3
    del packets[lost]
    images, stats = build_images(packets)
    got, received = images[64], stats["received"][64]
    assert got.shape == picture.shape and stats["bad"] == 0
    assert received.sum() == 5 * 14 - 1 and not received[2, 3]
    hole = np.zeros(picture.shape, bool)
    hole[16:24, 336:448] = True
    assert np.all(got[hole] == 0)
    assert np.abs(got[~hole].astype(int) - picture[~hole]).max() <= 8


def test_gap_filling():
    img = np.zeros((8 * 12, 1568), np.uint8)
    received = np.ones((12, 14), bool)
    img[:] = np.arange(96)[:, None]                       # gets brighter downwards
    received[3:5, 0] = False                              # short gap: interpolate
    received[2:9, 1] = False                              # long gap: paint grey
    broken = img.copy()
    broken[24:40, :112] = 0
    broken[16:72, 112:224] = 0
    got, n_interpolated, n_grey = fill_gaps(broken, received, max_lines=4, grey=200)
    assert (n_interpolated, n_grey) == (2, 7)
    assert np.abs(got[:, :112].astype(int) - img[:, :112]).max() <= 1
    assert np.all(got[16:72, 112:224] == 200)
    assert np.array_equal(got[:, 224:], img[:, 224:])


def test_colours():
    a, b = np.full((8, 1568), 50, np.uint8), np.full((8, 1568), 200, np.uint8)
    rgb = make_rgb({64: a, 65: b}, ["composite", "natural"])   # natural needs 66 too
    assert list(rgb) == ["composite"]
    assert rgb["composite"][0, 0].tolist() == [200, 200, 50]


def test_duplicates_and_wrong_times_are_removed():
    packets = [dict(apid=64, seq=i, ms=40_000_000 + i * 1231, data=b"") for i in range(50)]
    crazy = dict(apid=64, seq=3, ms=5, data=b"")
    assert clean_packets(packets + packets[20:30] + [crazy]) == packets


def test_pass_across_midnight_stays_in_order():
    day = 86_400_000
    packets = [dict(apid=64, seq=i, ms=(day - 60_000 + i * 1231) % day, data=b"")
               for i in range(100)]
    ms = [p["ms"] for p in clean_packets(packets)]
    assert len(ms) == 100 and np.all(np.diff(ms) == 1231)
