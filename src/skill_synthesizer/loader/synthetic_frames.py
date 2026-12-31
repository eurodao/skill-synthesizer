"""Use stored DEFLATE blocks so PNG bytes stay stable across zlib versions."""
from __future__ import annotations

import struct
import zlib
from pathlib import Path

# Each hex digit pair is one five-pixel row, top to bottom.
_FONT_ROWS = {
    " ": "00000000000000", "-": "0000001f000000", "_": "0000000000001f",
    ".": "00000000000c0c", ":": "000c0c000c0c00", "=": "00001f001f0000",
    "\\": "10080402010000", "+": "0004041f040400",
    "0": "0e11131519110e", "1": "040c040404040e", "2": "0e11010204081f",
    "3": "1e01010601011e", "4": "02060a121f0202", "5": "1f10101e01011e",
    "6": "0e10101e11110e", "7": "1f010204080808", "8": "0e11110e11110e",
    "9": "0e11110f01010e",
    "A": "0e11111f111111", "B": "1e11111e11111e", "C": "0e11101010110e",
    "D": "1e11111111111e", "E": "1f10101e10101f", "F": "1f10101e101010",
    "G": "0e11101711110f", "H": "1111111f111111", "I": "0e04040404040e",
    "J": "0702020212120c", "K": "11121418141211", "L": "1010101010101f",
    "M": "111b1515111111", "N": "11191513111111", "O": "0e11111111110e",
    "P": "1e11111e101010", "Q": "0e11111115120d", "R": "1e11111e141211",
    "S": "0f10100e01011e", "T": "1f040404040404", "U": "1111111111110e",
    "V": "11111111110a04", "W": "1111111515150a", "X": "11110a040a1111",
    "Y": "11110a04040404", "Z": "1f01020408101f",
    "a": "00000e010f110f", "b": "10101e1111111e", "c": "00000e1110110e",
    "d": "01010f1111110f", "e": "00000e111f100e", "f": "0609091c080808",
    "g": "000f11110f010e", "h": "10101e11111111", "i": "04000c0404040e",
    "j": "0200060202120c", "k": "101011121c1211", "l": "0c04040404040e",
    "m": "00001a15151515", "n": "00001e11111111", "o": "00000e1111110e",
    "p": "00001e111e1010", "q": "00000f110f0101", "r": "00001619101010",
    "s": "00000f100e011e", "t": "08081c08080906", "u": "0000111111130d",
    "v": "00001111110a04", "w": "0000111115150a", "x": "0000110a040a11",
    "y": "000011110f010e", "z": "00001f0204081f",
}
GLYPHS = {char: bytes.fromhex(rows) for char, rows in _FONT_ROWS.items()}
WIDTH = 512
SCALE = 2
COLUMNS = 41


def _display(text: str) -> str:
    # Unavailable glyphs remain readable and unambiguous as Unicode code points.
    return "".join(c if c in GLYPHS and c != "\\" else f"\\U{ord(c):08x}" for c in text)


def frame_png(demo_id: str, frame_idx: int, t_rel: float) -> bytes:
    """Render the complete identity in pixels, including frame index and time."""
    lines: list[str] = []
    for label in (demo_id, f"frame={frame_idx:05d}", f"t_rel={t_rel:.9f}"):
        label = _display(label)
        lines.extend(label[i:i + COLUMNS] for i in range(0, len(label), COLUMNS))
    height = max(96, 16 * len(lines) + 16)
    stride = WIDTH // 8
    pixels = bytearray(b"\xff" * (stride * height))
    for line_idx, line in enumerate(lines):
        for col, char in enumerate(line):
            for row, bits in enumerate(GLYPHS[char]):
                for bit in range(5):
                    if bits & (1 << (4 - bit)):
                        for dy in range(SCALE):
                            y = 8 + line_idx * 16 + row * SCALE + dy
                            for dx in range(SCALE):
                                x = 8 + col * 12 + bit * SCALE + dx
                                pixels[y * stride + x // 8] &= ~(0x80 >> (x % 8))
    scanlines = b"".join(b"\0" + pixels[y * stride:(y + 1) * stride] for y in range(height))
    # RFC 1950 header, then a single final uncompressed RFC 1951 block.
    size = len(scanlines)
    if size + 68 > 20 * 1024:
        raise ValueError("The synthetic frame label exceeds the 20 KB PNG limit")
    idat = b"\x78\x01\x01" + struct.pack("<HH", size, size ^ 0xffff) + scanlines
    idat += struct.pack(">I", zlib.adler32(scanlines))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind
            + data))

    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", WIDTH, height, 1, 0, 0, 0, 0))
            + chunk(b"IDAT", idat) + chunk(b"IEND", b""))


def write_frame(frames_dir: Path, demo_id: str, frame_idx: int, t_rel: float) -> Path:
    """Write once; identical existing bytes are reusable, conflicts are errors."""
    if not demo_id or any(token in demo_id for token in ("/", "\\", "..")):
        raise ValueError(f"Unsafe demonstration ID: {demo_id!r}")
    root = frames_dir.resolve()
    target = root / demo_id / f"{frame_idx:05d}.png"
    if not target.resolve().is_relative_to(root):
        raise ValueError("The synthetic frame path must stay inside frames_dir after resolving symlinks")
    data = frame_png(demo_id, frame_idx, t_rel)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        with target.open("xb") as stream:
            stream.write(data)
    except FileExistsError:
        if target.read_bytes() != data:
            raise ValueError(f"Synthetic frame already exists with different contents: {target}") from None
    return target.resolve()
