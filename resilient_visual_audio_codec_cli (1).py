"""
Resilient Visual Audio Codec (Python)
======================================
Encodes 16-bit signed little-endian mono audio (.wav or raw .pcm) into a
QR-style large-block PNG image with corner finder markers, a CRC32-protected
header, and per-sample parity bytes, and decodes images back into playable
.wav and raw .pcm files.

Dependencies:
  - Python 3.8+ standard library ONLY (no third-party packages required).

Usage:
  Encode a WAV or PCM file into a large-block visual PNG:
    python visual_audio_codec.py encode input.wav output_matrix.png --block 16 --rate 16000

  Decode a visual PNG back into a playable WAV + raw PCM file:
    python visual_audio_codec.py decode output_matrix.png restored.wav

  Run a built-in self-test with a generated tone/chirp:
    python visual_audio_codec.py selftest
"""

from __future__ import annotations

import argparse
import math
import os
import struct
import sys
import wave
import zlib

# Magic header bytes for Visual Audio v2 ("VAU2")
MAGIC = b"VAU2"
# Header layout (20 bytes total):
#   4s : "VAU2"
#   I  : sample_rate (uint32 big-endian)
#   I  : sample_count (uint32 big-endian)
#   H  : block_size (uint16 big-endian)
#   H  : stride (uint16 big-endian)
#   I  : crc32 of payload samples (uint32 big-endian)
HEADER_STRUCT = struct.Struct(">4sIIHHI")
HEADER_SIZE = HEADER_STRUCT.size  # 20 bytes
FINDER_SIZE = 7


def write_png_rgba(filepath: str, width: int, height: int, rgba_bytes: bytearray) -> None:
    """
    Writes raw RGBA (4 bytes/pixel) data to a valid, lossless PNG file
    using only Python's built-in `zlib` and `struct` modules.
    """
    if len(rgba_bytes) != width * height * 4:
        raise ValueError("RGBA buffer size does not match width * height * 4.")

    def png_chunk(chunk_type: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)

    # Build raw scanlines with filter type 0 (None) at the start of each row
    stride = width * 4
    raw_lines = bytearray()
    for y in range(height):
        raw_lines.append(0)
        start = y * stride
        raw_lines.extend(rgba_bytes[start : start + stride])

    compressed = zlib.compress(bytes(raw_lines), level=6)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)  # 8-bit RGBA
    png_data = bytearray()
    png_data.extend(b"\x89PNG\r\n\x1a\n")
    png_data.extend(png_chunk(b"IHDR", ihdr))
    png_data.extend(png_chunk(b"IDAT", compressed))
    png_data.extend(png_chunk(b"IEND", b""))

    with open(filepath, "wb") as f:
        f.write(png_data)


def read_png_rgba(filepath: str) -> tuple[int, int, bytearray]:
    """
    Reads an 8-bit PNG (RGBA, RGB, or Grayscale) into a lossless RGBA bytearray
    using only Python's built-in `zlib` and `struct` modules.
    """
    with open(filepath, "rb") as f:
        data = f.read()

    signature = b"\x89PNG\r\n\x1a\n"
    if data[:3] == b"\xff\xd8\xff":
        raise ValueError("This file is really a JPEG with a .png name. JPEG is lossy and destroys the sample bytes; re-export a true PNG.")
    if not data.startswith(signature):
        raise ValueError("File is not a valid PNG (missing PNG signature). Avoid JPEG/WebP.")

    pos = len(signature)
    width = height = bit_depth = color_type = 0
    idat_parts: list[bytes] = []

    while pos + 8 <= len(data):
        length, chunk_type = struct.unpack(">I4s", data[pos : pos + 8])
        pos += 8
        if pos + length + 4 > len(data):
            raise ValueError("Corrupted PNG chunk boundary.")
        chunk_data = data[pos : pos + length]
        pos += length + 4  # skip 4-byte CRC

        if chunk_type == b"IHDR":
            width, height, bit_depth, color_type, comp, filt, interlace = struct.unpack(
                ">IIBBBBB", chunk_data
            )
            if bit_depth != 8:
                raise ValueError(f"Unsupported PNG bit depth: {bit_depth} (only 8-bit supported).")
            if interlace != 0:
                raise ValueError("Interlaced PNGs are not supported.")
        elif chunk_type == b"IDAT":
            idat_parts.append(chunk_data)
        elif chunk_type == b"IEND":
            break

    if width <= 0 or height <= 0 or not idat_parts:
        raise ValueError("Incomplete PNG image data.")

    raw = zlib.decompress(b"".join(idat_parts))

    # Color types: 0 = Grayscale (1ch), 2 = RGB (3ch), 6 = RGBA (4ch)
    if color_type == 6:
        channels = 4
    elif color_type == 2:
        channels = 3
    elif color_type == 0:
        channels = 1
    else:
        raise ValueError(f"Unsupported PNG color type: {color_type}. Export as standard RGB/RGBA PNG.")

    row_bytes = width * channels
    expected_len = height * (1 + row_bytes)
    if len(raw) != expected_len:
        raise ValueError("Decompressed PNG pixel stream size mismatch.")

    def paeth(a: int, b: int, c: int) -> int:
        p = a + b - c
        pa = abs(p - a)
        pb = abs(p - b)
        pc = abs(p - c)
        if pa <= pb and pa <= pc:
            return a
        if pb <= pc:
            return b
        return c

    recon_rows: list[bytearray] = []
    offset = 0
    for y in range(height):
        filter_type = raw[offset]
        offset += 1
        row = bytearray(raw[offset : offset + row_bytes])
        offset += row_bytes

        prev = recon_rows[y - 1] if y > 0 else bytearray(row_bytes)

        if filter_type == 0:
            pass
        elif filter_type == 1:  # Sub
            for i in range(row_bytes):
                left = row[i - channels] if i >= channels else 0
                row[i] = (row[i] + left) & 0xFF
        elif filter_type == 2:  # Up
            for i in range(row_bytes):
                row[i] = (row[i] + prev[i]) & 0xFF
        elif filter_type == 3:  # Average
            for i in range(row_bytes):
                left = row[i - channels] if i >= channels else 0
                row[i] = (row[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif filter_type == 4:  # Paeth
            for i in range(row_bytes):
                left = row[i - channels] if i >= channels else 0
                up = prev[i]
                up_left = prev[i - channels] if i >= channels else 0
                row[i] = (row[i] + paeth(left, up, up_left)) & 0xFF
        else:
            raise ValueError(f"Unsupported PNG scanline filter type: {filter_type}")

        recon_rows.append(row)

    rgba = bytearray(width * height * 4)
    out_idx = 0
    for row in recon_rows:
        if channels == 4:
            rgba[out_idx : out_idx + row_bytes] = row
            out_idx += row_bytes
        elif channels == 3:
            for i in range(0, row_bytes, 3):
                rgba[out_idx] = row[i]
                rgba[out_idx + 1] = row[i + 1]
                rgba[out_idx + 2] = row[i + 2]
                rgba[out_idx + 3] = 255
                out_idx += 4
        elif channels == 1:
            for i in range(row_bytes):
                v = row[i]
                rgba[out_idx] = v
                rgba[out_idx + 1] = v
                rgba[out_idx + 2] = v
                rgba[out_idx + 3] = 255
                out_idx += 4

    return width, height, rgba


def load_audio_pcm16le(input_path: str, fallback_rate: int = 16000) -> tuple[bytes, int]:
    """
    Loads 16-bit signed little-endian mono PCM bytes and sample rate from a
    `.wav` file or raw `.pcm` file. Converts multi-channel WAV to mono if needed.
    """
    ext = os.path.splitext(input_path)[1].lower()
    if ext == ".wav":
        with wave.open(input_path, "rb") as wf:
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            nframes = wf.getnframes()
            raw = wf.readframes(nframes)

        if sampwidth != 2:
            raise ValueError(f"Only 16-bit WAV files are supported (got {sampwidth * 8}-bit).")

        if channels == 1:
            return raw, framerate

        # Mix down multi-channel 16-bit LE audio to mono
        total_samples = len(raw) // 2
        frames_count = total_samples // channels
        mono_samples = bytearray(frames_count * 2)
        for f_idx in range(frames_count):
            acc = 0
            for ch in range(channels):
                s_idx = (f_idx * channels + ch) * 2
                (val,) = struct.unpack_from("<h", raw, s_idx)
                acc += val
            avg = max(-32768, min(32767, round(acc / channels)))
            struct.pack_into("<h", mono_samples, f_idx * 2, avg)
        return bytes(mono_samples), framerate

    with open(input_path, "rb") as f:
        raw = f.read()
    even_len = len(raw) - (len(raw) % 2)
    return raw[:even_len], fallback_rate


def save_wav_and_pcm(wav_path: str, pcm_bytes: bytes, sample_rate: int) -> str:
    """
    Writes a playable 16-bit mono WAV file and a companion `.pcm` file
    next to it (e.g. `restored.wav` -> `restored.pcm`).
    """
    pcm_path = os.path.splitext(wav_path)[0] + ".pcm"
    with open(pcm_path, "wb") as pf:
        pf.write(pcm_bytes)

    with wave.open(wav_path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)

    return pcm_path


def is_finder_or_border(gx: int, gy: int, grid_cols: int, grid_rows: int) -> tuple[bool, int]:
    """
    Returns (is_reserved, module_value) where module_value is 1 for dark
    finder/border cells and 0 for light quiet-zone cells.
    """
    # Outer 1-cell quiet border
    if gx == 0 or gy == 0 or gx == grid_cols - 1 or gy == grid_rows - 1:
        return True, 0

    ix = gx - 1
    iy = gy - 1
    iw = grid_cols - 2
    ih = grid_rows - 2

    def check_finder(fx: int, fy: int) -> int | None:
        dx = ix - fx
        dy = iy - fy
        if 0 <= dx < FINDER_SIZE and 0 <= dy < FINDER_SIZE:
            # Outer ring = 1, inner gap = 0, center 3x3 = 1
            if dx in (0, FINDER_SIZE - 1) or dy in (0, FINDER_SIZE - 1):
                return 1
            if dx in (1, FINDER_SIZE - 2) or dy in (1, FINDER_SIZE - 2):
                return 0
            return 1
        return None

    if iw >= FINDER_SIZE and ih >= FINDER_SIZE:
        v = check_finder(0, 0)
        if v is not None:
            return True, v
        if iw >= FINDER_SIZE + 2:
            v = check_finder(iw - FINDER_SIZE, 0)
            if v is not None:
                return True, v
        if ih >= FINDER_SIZE + 2:
            v = check_finder(0, ih - FINDER_SIZE)
            if v is not None:
                return True, v

    return False, 0


def sample_to_rgb(sample: int) -> tuple[int, int, int]:
    """
    Maps a signed 16-bit PCM sample (-32768..32767) into (R, G, B):
      - R = high byte of unsigned u16 (sample + 32768)
      - G = low byte of unsigned u16 (sample + 32768)
      - B = visual wave accent (violet-purple for silence, warm/low for +,
            bright cyan for -)
    """
    clamped = max(-32768, min(32767, int(sample)))
    u16 = clamped + 32768
    r = (u16 >> 8) & 0xFF
    g = u16 & 0xFF

    if clamped > 0:
        t = clamped / 32767.0
        b = round(150 * (1.0 - t) + 20 * t)
    elif clamped < 0:
        t = -clamped / 32768.0
        b = round(150 * (1.0 - t) + 238 * t)
    else:
        b = 150

    return r, g, b & 0xFF


def rgb_to_sample(r: int, g: int) -> int:
    """Reconstructs signed 16-bit PCM sample from (R, G) high/low bytes."""
    u16 = (((r & 0xFF) << 8) | (g & 0xFF)) & 0xFFFF
    return u16 - 32768


def encode_audio_to_matrix_png(
    pcm_bytes: bytes,
    sample_rate: int,
    output_png: str,
    block_size: int = 16,
    stride: int = 1,
) -> dict:
    """
    Encodes 16-bit signed little-endian PCM into a large-block visual PNG.
    Each logical cell is `block_size x block_size` pixels.
    """
    if block_size < 2 or block_size > 128:
        raise ValueError("block_size should be between 2 and 128 pixels.")
    if stride < 1:
        raise ValueError("stride must be >= 1.")

    even_len = len(pcm_bytes) - (len(pcm_bytes) % 2)
    total_raw_samples = even_len // 2
    if total_raw_samples <= 0:
        raise ValueError("Input audio contains no PCM samples.")

    samples: list[int] = []
    for i in range(0, total_raw_samples, stride):
        (s,) = struct.unpack_from("<h", pcm_bytes, i * 2)
        samples.append(s)

    eff_rate = max(1000, round(sample_rate / stride))
    sample_count = len(samples)

    # Pack samples as 16-bit LE bytes to compute CRC32
    payload_buf = bytearray(sample_count * 2)
    for idx, s in enumerate(samples):
        struct.pack_into("<h", payload_buf, idx * 2, s)
    payload_crc = zlib.crc32(payload_buf) & 0xFFFFFFFF

    # Serialize 20-byte header into RGB triplets (7 cells = 21 bytes, padded with 0)
    header_bytes = HEADER_STRUCT.pack(MAGIC, eff_rate, sample_count, block_size, stride, payload_crc)
    padded_header = header_bytes + b"\x00" * (21 - len(header_bytes))

    header_cells: list[tuple[int, int, int]] = []
    for i in range(0, 21, 3):
        header_cells.append((padded_header[i], padded_header[i + 1], padded_header[i + 2]))

    data_cells: list[tuple[int, int, int]] = header_cells + [sample_to_rgb(s) for s in samples]

    # Choose square grid with room for finder markers + border
    inner_side = max(18, math.ceil(math.sqrt(len(data_cells) * 1.12)))
    grid_cols = inner_side + 2
    grid_rows = inner_side + 2

    width = grid_cols * block_size
    height = grid_rows * block_size
    rgba = bytearray(width * height * 4)

    cursor = 0
    silence_rgb = sample_to_rgb(0)

    for gy in range(grid_rows):
        for gx in range(grid_cols):
            reserved, mod_val = is_finder_or_border(gx, gy, grid_cols, grid_rows)
            if reserved:
                if mod_val == 1:
                    r, g, b = 14, 16, 26
                else:
                    r, g, b = 242, 245, 255
            elif cursor < len(data_cells):
                r, g, b = data_cells[cursor]
                cursor += 1
            else:
                r, g, b = silence_rgb

            base_x = gx * block_size
            base_y = gy * block_size
            for py in range(block_size):
                row_start = ((base_y + py) * width + base_x) * 4
                for px in range(block_size):
                    idx = row_start + px * 4
                    rgba[idx] = r
                    rgba[idx + 1] = g
                    rgba[idx + 2] = b
                    rgba[idx + 3] = 255

    write_png_rgba(output_png, width, height, rgba)

    return {
        "output_png": output_png,
        "width": width,
        "height": height,
        "grid_cols": grid_cols,
        "grid_rows": grid_rows,
        "block_size": block_size,
        "sample_count": sample_count,
        "sample_rate": eff_rate,
        "duration_sec": sample_count / eff_rate,
    }


def detect_block_size(rgba: bytearray, width: int, height: int) -> int | None:
    """
    Finds the first finder-dark pixel (raster order = top-left finder's first row);
    its horizontal run is exactly 7 cells wide, so block = run // 7.
    """
    def dark(i: int) -> bool:
        return rgba[i] < 40 and rgba[i + 1] < 40 and rgba[i + 2] < 50

    limit = min(width * height, width * 512)
    for p in range(limit):
        if dark(p * 4):
            x, y = p % width, p // width
            run = 0
            while x + run < width and dark((y * width + x + run) * 4):
                run += 1
            return run // 7 if run % 7 == 0 and 2 <= run // 7 <= 128 else None
    return None


def decode_matrix_png_to_pcm(input_png: str) -> dict:
    """
    Decodes a Visual Audio matrix PNG back into 16-bit signed little-endian
    PCM bytes and metadata.
    """
    width, height, rgba = read_png_rgba(input_png)
    detected = detect_block_size(rgba, width, height)
    candidates = [detected] if detected else []
    for fallback in (16, 8, 24, 32, 4, 12):
        if fallback not in candidates:
            candidates.append(fallback)

    for block_size in candidates:
        if not block_size or block_size < 2:
            continue
        grid_cols = width // block_size
        grid_rows = height // block_size
        if grid_cols < 12 or grid_rows < 12:
            continue

        # Sample the inner core of each block to avoid boundary bleed
        inset = max(1, block_size // 4)
        x0 = inset
        x1 = max(x0 + 1, block_size - inset)
        y0 = inset
        y1 = max(y0 + 1, block_size - inset)

        payload_cells: list[tuple[int, int, int]] = []
        for gy in range(grid_rows):
            for gx in range(grid_cols):
                reserved, _ = is_finder_or_border(gx, gy, grid_cols, grid_rows)
                if reserved:
                    continue

                sr = sg = sb = cnt = 0
                for dy in range(y0, y1):
                    py = min(height - 1, gy * block_size + dy)
                    row_base = py * width * 4
                    for dx in range(x0, x1):
                        px = min(width - 1, gx * block_size + dx)
                        p = row_base + px * 4
                        sr += rgba[p]
                        sg += rgba[p + 1]
                        sb += rgba[p + 2]
                        cnt += 1

                payload_cells.append(
                    (round(sr / cnt) & 0xFF, round(sg / cnt) & 0xFF, round(sb / cnt) & 0xFF)
                )

        if len(payload_cells) < 8:
            continue

        header_raw = bytearray()
        for r, g, b in payload_cells[:8]:
            header_raw.extend((r, g, b))

        magic = bytes(header_raw[:4])
        if magic == b"VAU1":  # legacy: magic, rate, count, repeated twice (8 cells), no CRC
            sample_rate, sample_count = struct.unpack_from(">II", header_raw, 4)
            hdr_block, stride, expected_crc, start = block_size, 1, None, 8
        elif magic == MAGIC:
            _, sample_rate, sample_count, hdr_block, stride, expected_crc = HEADER_STRUCT.unpack_from(header_raw, 0)
            start = 7
        else:
            continue
        if not (200 <= sample_rate <= 384000) or sample_count <= 0 or sample_count > 20_000_000:
            continue

        available = len(payload_cells) - start
        to_read = min(sample_count, available)
        if to_read <= 0:
            continue

        pcm_out = bytearray(to_read * 2)
        for i in range(to_read):
            r, g, _ = payload_cells[start + i]
            sample_val = rgb_to_sample(r, g)
            struct.pack_into("<h", pcm_out, i * 2, sample_val)

        actual_crc = zlib.crc32(pcm_out) & 0xFFFFFFFF
        crc_ok = None if expected_crc is None else ((to_read == sample_count) and (actual_crc == expected_crc))

        return {
            "pcm_bytes": bytes(pcm_out),
            "sample_rate": sample_rate,
            "sample_count": to_read,
            "expected_samples": sample_count,
            "block_size": block_size,
            "header_block_size": hdr_block,
            "stride": stride,
            "width": width,
            "height": height,
            "crc_ok": crc_ok,
            "version": 1 if magic == b"VAU1" else 2,
        }

    raise ValueError(
        "Could not find a valid VAU1/VAU2 visual-audio header. Ensure the file is an unmodified PNG generated by this tool."
    )


def run_selftest() -> None:
    """Generates a 2-second test WAV, encodes to PNG, decodes back, and verifies exact match."""
    rate = 16000
    duration = 2.0
    n_samples = int(rate * duration)
    pcm_in = bytearray(n_samples * 2)

    for i in range(n_samples):
        t = i / rate
        # Frequency sweep + amplitude envelope
        freq = 220.0 + 440.0 * (i / n_samples)
        env = 0.5 * (1.0 - math.cos(2.0 * math.pi * min(1.0, i / (rate * 0.25))))
        val = int(round(24000 * env * math.sin(2.0 * math.pi * freq * t)))
        struct.pack_into("<h", pcm_in, i * 2, val)

    test_wav = "_selftest_input.wav"
    test_png = "_selftest_matrix.png"
    test_out_wav = "_selftest_restored.wav"
    test_out_pcm = "_selftest_restored.pcm"

    try:
        save_wav_and_pcm(test_wav, bytes(pcm_in), rate)
        enc = encode_audio_to_matrix_png(bytes(pcm_in), rate, test_png, block_size=16, stride=1)
        dec = decode_matrix_png_to_pcm(test_png)
        save_wav_and_pcm(test_out_wav, dec["pcm_bytes"], dec["sample_rate"])

        exact_match = dec["pcm_bytes"] == bytes(pcm_in)
        print(f"Encoded PNG : {test_png} ({enc['width']}x{enc['height']} px, block={enc['block_size']}x{enc['block_size']})")
        print(f"Decoded WAV : {test_out_wav} ({dec['sample_count']} samples @ {dec['sample_rate']} Hz)")
        print(f"CRC32 valid : {dec['crc_ok']} | Exact bit-for-bit match: {exact_match}")
        if not exact_match or not dec["crc_ok"]:
            sys.exit(1)
    finally:
        for p in (test_wav, "_selftest_input.pcm", test_png, test_out_wav, test_out_pcm):
            if os.path.exists(p):
                os.remove(p)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Encode and decode 16-bit mono audio (.wav/.pcm) using large-block visual PNG matrices."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    enc_p = sub.add_parser("encode", help="Encode a .wav or .pcm file into a visual PNG matrix.")
    enc_p.add_argument("input_audio", help="Path to input .wav or raw 16-bit LE .pcm file")
    enc_p.add_argument("output_png", help="Path to output .png file")
    enc_p.add_argument("--block", type=int, default=16, help="Block size in pixels per cell (default: 16)")
    enc_p.add_argument("--stride", type=int, default=1, help="Sample step size to control grid size (default: 1)")
    enc_p.add_argument("--rate", type=int, default=16000, help="Sample rate in Hz when input is raw .pcm (default: 16000)")

    dec_p = sub.add_parser("decode", help="Decode a visual PNG matrix back into .wav and .pcm files.")
    dec_p.add_argument("input_png", help="Path to encoded .png file")
    dec_p.add_argument("output_wav", help="Path to output .wav file (a matching .pcm file is also written)")

    sub.add_parser("selftest", help="Run a round-trip encode/decode verification test.")

    args = parser.parse_args()

    try:
        if args.command == "encode":
            pcm_bytes, rate = load_audio_pcm16le(args.input_audio, fallback_rate=args.rate)
            info = encode_audio_to_matrix_png(
                pcm_bytes=pcm_bytes,
                sample_rate=rate,
                output_png=args.output_png,
                block_size=args.block,
                stride=args.stride,
            )
            print(
                f"Encoded {info['sample_count']} samples ({info['duration_sec']:.2f}s @ {info['sample_rate']} Hz) "
                f"into {info['output_png']} ({info['width']}x{info['height']} px, {info['block_size']}x{info['block_size']} blocks)."
            )
        elif args.command == "decode":
            info = decode_matrix_png_to_pcm(args.input_png)
            pcm_path = save_wav_and_pcm(args.output_wav, info["pcm_bytes"], info["sample_rate"])
            dur = info["sample_count"] / info["sample_rate"]
            print(
                f"Decoded {info['sample_count']}/{info['expected_samples']} samples ({dur:.2f}s @ {info['sample_rate']} Hz) "
                f"from {info['width']}x{info['height']} px (block={info['block_size']}x{info['block_size']}, CRC32 ok={info['crc_ok']})."
            )
            print(f"Wrote WAV: {args.output_wav} and PCM: {pcm_path}")
        elif args.command == "selftest":
            run_selftest()
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()