# Meteor LRPT decoder: from symbols to image

Dec 7, 2026 · @Luca

## Result on the real recording

`scripts/06_decode.py` turns the whole 105 s recording into a real image: clouds over the Dutch and German coast with Denmark at the top. It runs in about 75 s on the cloud test machine (about 50 s for your DSP steps 1 to 5, about 25 s for decoding).

| Stage | Result |
| --- | --- |
| Phase ambiguity | rotation 90°, I/Q swapped (found automatically) |
| Frames passing Reed-Solomon | 923 of \~926 expected (99.7%) |
| Bytes Reed-Solomon had to fix | 169 in total |
| Channel bit error rate before Viterbi (mid-pass) | about 0.001% |
| Packets reassembled | 3,580 (APIDs 64, 65, 68 = image, 70 = telemetry) |
| Image packets decoded | 3,496 ok, 0 broken |
| Image size | 1568 × 680 pixels per channel |

The few thin coloured or black streaks in the composite are single lost packets: when a frame is missing, the packets that crossed it are lost too.

## How to run it

Run it from the project root like the other scripts, so `output/` is found:

```
cd ~/meteor-rx
source .venv/bin/activate
python scripts/06_decode.py
```

It needs only numpy, scipy and matplotlib, which you already have. For a quick test, set `START_S = 40` and `DURATION_S = 10` at the top of the script; `DURATION_S = None` means "to the end". It prints one line per stage with the elapsed time:

```
[ 49.7s] 7587400 symbols
[ 58.4s] phase: rotation=90 deg, I/Q swap=True (6 sync words in test piece)
[ 72.1s] frames passing Reed-Solomon: 923 of ~926 expected (169 bytes corrected)
[ 72.1s] 3580 packets, APIDs: [64, 65, 68, 70]
[ 73.8s] image packets decoded: 3496 ok, 0 bad
saved output/channel_64_....png  (one per channel)
saved output/composite_....png
```

If the frames line says 0, the problem is upstream: look at the constellation from `05_tracking.py` first.

## The big picture: unwrapping the layers

The satellite wraps the image in layers, like envelopes inside envelopes. The receiver opens them in reverse order. Each step below says which function does it.

1. **Symbols to soft bits**: each QPSK symbol carries 2 coded bits (`fec.qpsk_soft_bits`).
2. **Fix the phase ambiguity**: rotate or swap I/Q until the sync word appears (`frames.find_ambiguity`, `fec.fix_ambiguity`).
3. **Viterbi**: undo the rate-1/2 convolutional code, turning 2 coded bits into 1 data bit (`fec.viterbi_decode`).
4. **Find frames**: the sync word `1ACFFC1D` marks the start of every 1024-byte frame, called a CADU (`frames.find_cadus`).
5. **Derandomize**: XOR off the pseudo-random pattern the satellite added (`frames.decode_cadu`).
6. **Reed-Solomon**: check and correct each frame, or reject it (`fec.rs_decode`).
7. **Frames to packets**: glue frames together and cut out the CCSDS packets (`frames.PacketAssembler`).
8. **Packets to pixels**: JPEG-like decoding, then place each 8×112 strip in the image (`image.build_images`).

Rule of thumb: steps 3 and 6 are the error-correction layers. Everything else is bookkeeping, and every number in it comes from the CCSDS standards.

## fec.py: the two error-correction codes

**Soft bits.** `qpsk_soft_bits` splits each symbol into I and Q and keeps the actual values, not just the signs. Positive means bit 0, negative means bit 1. A value near zero means "not sure", and the Viterbi decoder gives it less weight. This is called soft decision, and it is worth about 2 dB of SNR compared with using only the signs.

**Phase ambiguity.** QPSK looks exactly the same if you rotate it by 90°, so your carrier loop can lock in any of 4 positions. The radio may also swap I and Q. From the symbols alone you cannot tell which case you are in. `fix_ambiguity(soft, rotation, swap)` applies one of the 8 cases (4 rotations × swap or not). The right case is found later by looking for the sync word.

**Convolutional code.** The satellite feeds each data bit into a 7-bit shift register and sends 2 bits computed from it (generators 0x4F and 0x6D, the CCSDS 171/133 octal pair). Because every sent bit depends on the last 7 data bits, there are only 64 possible "states". `conv_encode` does this; we use it only for tests and to measure the error rate.

**Viterbi decoder.** `viterbi_decode` follows all 64 possible states at once. At every step, each state keeps only the better of its 2 possible histories (higher score = closer match to the soft bits we received). At the end it walks back from the best state. The result is the most likely data. To keep Python fast, it cuts the stream into blocks of 65,536 symbols and decodes all blocks at the same time with numpy. Each block overlaps its neighbours by 256 symbols so the edges are clean. The whole pass takes about 6 s.

**Reed-Solomon RS(255,223).** Each codeword is 223 data bytes plus 32 check bytes, and it can fix up to 16 wrong bytes. `rs_decode` works in 4 steps:

1. **Syndromes**: 32 numbers that are all zero if nothing is wrong.
2. **Berlekamp-Massey**: builds an "error locator" polynomial from the syndromes.
3. **Chien search**: finds the roots of that polynomial, which are the positions of the bad bytes.
4. **Forney**: computes what to XOR into each bad byte.

If more than 16 bytes are wrong, it returns -1 and the frame is thrown away. That makes RS the best honesty check in the chain: a frame that passes is almost certainly correct. Meteor uses the plain CCSDS byte layout with no "dual basis" conversion. I checked this against medet's `ecc.pas`, and the real data confirms it, because frames pass.

## frames.py: sync, cleanup, and packets

**How the phase ambiguity gets resolved.** `find_ambiguity` takes 50,000 symbols from the middle of the pass, where the signal is strongest. It runs Viterbi on all 8 cases and counts how often the 32-bit sync word `1ACFFC1D` appears. On your file, only "swap + 90°" and "swap + 270°" found it, 6 times each, exactly 8192 bits apart. Every other case found nothing. 270° is 90° plus 180°, and a 180° error just flips every bit, so the decoder also accepts the inverted sync word `E53003E2` and flips that frame back.

**Cycle slips (a real finding on your data).** With a single phase choice, only 688 of 926 frames passed. The reason is that your carrier loop occasionally slips by 90° during the pass. 180° slips are harmless (inverted sync word), but a 90° slip scrambles everything after it. `decode_all_frames` therefore runs Viterbi twice, with `rotation` and `rotation + 1`. Between them these cover all 4 phases, and each frame is kept from whichever copy passes Reed-Solomon. That raised the count to 923 of 926.

**Finding frames.** `find_cadus` slides the sync word along the bits and accepts matches with up to 4 wrong bits. A "flywheel" also tries the spot 8192 bits after a good frame even if its sync word is damaged. False alarms are harmless, because Reed-Solomon rejects them.

**Derandomize, then Reed-Solomon.** `decode_cadu` removes the sync word and XORs the 1020 bytes with the CCSDS pseudo-random sequence (`pn_sequence`, which starts `FF 48 0E C0`; checked against medet). The satellite adds this sequence so long runs of identical bits never occur, which keeps your timing loop fed. The 1020 bytes hold 4 interleaved RS codewords: bytes 0, 4, 8 and so on form codeword 0, bytes 1, 5, 9 form codeword 1, and so on. Interleaving spreads a burst of errors (which Viterbi tends to produce) across 4 codewords, so each one only sees a quarter of it.

**Frame header (VCDU).** `parse_vcdu` reads the first 10 bytes: version, spacecraft id, virtual channel id (VCID; image data is on VCID 5), a frame counter, and the "first header pointer". Then come 882 bytes of packet data.

**Packets.** Packets run back to back across frames, so one packet can start in one frame and finish in the next. `PacketAssembler` glues consecutive frames together and cuts out complete packets, using the 2-byte length field in each packet header. If the frame counter jumps because a frame was lost, it restarts at the first header pointer, which says where the next new packet starts (2047 means none in this frame). `parse_packet` reads the APID (which instrument channel), the sequence counter, and the timestamp in ms of the day.

## image.py: the JPEG-like codec

The MSU-MR camera sends each channel as small 8×8 pixel blocks called MCUs, compressed almost exactly like a baseline JPEG. Every image packet has the same layout:

| Bytes of packet data | Meaning |
| --- | --- |
| 0 | MCU id: column of the first block (0, 14, 28 … 182) |
| 1–2 | scan header |
| 3–4 | segment header |
| 5 | quality factor Q (1–100) |
| 6 … end | Huffman-coded data for 14 blocks |

`decode_mcus` decodes the 14 blocks of one packet like this:

1. **Huffman decoding** with the standard JPEG luminance tables (JPEG Annex K). The first number of each block is the DC value, the block's average brightness, stored as the difference from the previous block. Then come up to 63 AC values, stored as "skip N zeros, then a value" pairs, ending with an end-of-block code. To read codes quickly, `window[p]` holds the 16 bits starting at bit `p`, and a 65,536-entry lookup table turns those 16 bits into (symbol, code length) in one step.
2. **Un-zigzag**: the 64 values arrive in zig-zag order (low frequencies first), and `ZIGZAG` puts them back on the 8×8 grid.
3. **Dequantize**: multiply by the standard JPEG quantization table scaled by Q, using the same formula as medet (`quant_table`).
4. **Inverse DCT**: turn frequencies back into pixels with the matrix form `C.T @ F @ C / 4`, then add 128 and clip to 0–255.

**Placing the strips.** One image line is 196 blocks = 1568 pixels wide and 8 pixels tall, sent as 14 packets per channel. The column comes from the MCU id. The row comes from the timestamp: all packets of one line carry the same time, and lines are about 1.23 s apart. Using time instead of counting packets means a lost packet leaves a black gap but never shifts the rest of the image.

**Channels.** Your pass carried APIDs 64, 65 and 68. On the current Meteor satellites these are visible, near-infrared and thermal infrared (APIDs 66 and 68 change between satellites and over time). The composite uses red = green = APID 65 and blue = APID 64, the usual "221" false-colour mix: land comes out yellow-green, water dark blue, clouds white. In the infrared channel (68), cold cloud tops are dark; invert it (`255 - img`) if you want white clouds.

## Known limits and good next experiments

- **Cycle slips are a DSP symptom.** The double Viterbi works around them, but a carrier loop that slips less is the real fix. Try lowering `alpha` and `beta` in `dd_carrier_tracking`, then watch whether the slips disappear (the frame count with a single rotation goes up from 688).
- **Lost packets show as streaks.** Filling a missing strip from the line above, or from another channel, is a nice small exercise in `build_images`.
- **No geometry correction.** The image is the raw scan: the edges are squeezed by the Earth's curvature, and a southbound pass would come out upside down. This pass came out north-up.
- **Speed.** The slowest parts are now your own `gardner_timing` and `dd_carrier_tracking` loops (about 50 s together), not the decoder.
- **A good learning test:** flip one bit in a frame on purpose and watch `rs_decode` fix it, or flip 17 bytes and watch it give up.

## Sources

- [medet / meteor\_decoder by artlav](https://github.com/artlav/meteor_decoder): reference for Meteor's polynomials, PN table, RS layout, packet layout and JPEG details
- [Meteor-M2 LRPT technical summary](https://meteorm2.particlesector.com/technical/): QPSK, 72 ksym/s, sync word
- CCSDS 131.0-B, TM Synchronization and Channel Coding: convolutional code, sync word, randomizer, Reed-Solomon
- JPEG standard (ITU-T T.81), Annex K: the standard Huffman and quantization tables
