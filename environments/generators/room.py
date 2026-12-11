"""Generate single-camera Rain World arena rooms using only original geometry."""
import argparse
import json
import re
import struct
import zlib
from pathlib import Path

KINDS = ("flat", "gap", "poles", "shaft", "stairs", "gravity")
SUPPORTED_KINDS = (*KINDS, "bump")
NAME = re.compile(r"LAB_[A-Z0-9_]{1,32}", re.ASCII)


def _png():
    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data)))

    width, height = 1400, 800
    # Rain World encodes terrain depth in the red channel. White is empty space.
    pixels = (b"\x00" + b"\xff\xff\xff" * width) * height
    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">2I5B", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(pixels))
            + chunk(b"IEND", b""))


def generate(directory, name, kind, *, length=64, start=8, gap=5, rise=2,
             pole_height=12, spacing=5, shaft_width=6, shaft_height=20,
             platform_width=4, gravity=None, arrangement="alternating", feature_x=None,
             features=()):
    if not NAME.fullmatch(name) or kind not in SUPPORTED_KINDS:
        raise ValueError("Expected LAB_ room name and a supported layout.")
    if not 32 <= length <= 70 or not 2 <= start < length - 2:
        raise ValueError("Length must be 32–70 and start must be inside the room.")
    gravity = (0.45 if kind == "gravity" else 1.0) if gravity is None else gravity
    if not 0 <= gravity <= 3:
        raise ValueError("Gravity must be in [0, 3].")
    height = 38
    tiles = [["0"] * height for _ in range(length)]

    def solid(x0, y0, x1, y1):
        for x in range(x0, x1):
            for y in range(y0, y1):
                tiles[x][y] = "1"

    solid(0, 0, length, 1)
    solid(0, 0, 1, height)
    solid(length - 1, 0, length, height)
    solid(0, height - 1, length, height)
    solid(1, 1, length - 1, 4)
    if features and kind != "flat":
        raise ValueError("Feature sequences use a flat base.")
    previous_end = 1
    for kind_at_x, x, width, height_at_x in features:
        if not 4 <= x < x + width <= length - 4 or x <= previous_end:
            raise ValueError("Features must be ordered with at least one ground tile between them.")
        if kind_at_x == "bump" and 1 <= height_at_x <= 3:
            solid(x, 4, x + width, 4 + height_at_x)
        elif kind_at_x == "gap" and height_at_x == 0:
            for column in tiles[x:x + width]:
                column[1:4] = ["0"] * 3
        else:
            raise ValueError("Expected a bump of height 1–3 or a shallow, level gap.")
        previous_end = x + width
    edge = length // 2 if feature_x is None else feature_x
    if kind in ("gap", "bump") and not 4 <= edge < length - 4:
        raise ValueError("Feature must be inside the room.")
    if kind == "gap":
        if not 1 <= gap <= length - edge - 4 or not -2 <= rise <= 12:
            raise ValueError("Gap or platform height difference is out of bounds.")
        for x in range(edge, edge + gap):
            tiles[x][1:4] = ["0"] * 3
        if rise >= 0:
            solid(edge + gap, 4, length - 1, 4 + rise)
        else:
            for x in range(edge + gap, length - 1):
                tiles[x][4 + rise:4] = ["0"] * -rise
    if kind == "bump":
        if not 1 <= rise <= 2 or not 1 <= platform_width <= length - edge - 4:
            raise ValueError("Obstacle dimensions are out of bounds.")
        solid(edge, 4, edge + platform_width, 4 + rise)
    if kind == "poles":
        if not 2 <= pole_height <= 30 or not 2 <= spacing < length // 3:
            raise ValueError("Pole height or spacing is out of bounds.")
        if arrangement not in ("uniform", "alternating"):
            raise ValueError("Unknown pole arrangement.")
        for index, x in enumerate(range(length // 3, length - 3, spacing)):
            top = max(2, pole_height - 3) if arrangement == "alternating" and index % 2 else pole_height
            tiles[x][4:4 + top] = ["0,1"] * top
    if kind == "shaft":
        left = length // 3
        right = left + shaft_width + 1
        if not 2 <= shaft_width or right >= length - 2 or not 2 <= shaft_height <= 30:
            raise ValueError("Shaft dimensions are out of bounds.")
        solid(left, 4, left + 1, 4 + shaft_height)
        solid(right, 4, right + 1, 4 + shaft_height)
        start = (left + right) // 2
    if kind == "stairs":
        first = length // 3
        if not 1 <= rise <= 7 or not 1 <= platform_width or not 1 <= spacing:
            raise ValueError("Step parameters are out of bounds.")
        if first + 3 * spacing + platform_width >= length:
            raise ValueError("Platforms exceed the room width.")
        for index in range(4):
            x = first + index * spacing
            y = 4 + (index + 1) * rise
            solid(x, y, x + platform_width, y + 1)

    # A den node high in the wall lets the native arena preprocessor bake connectivity.
    tiles[1][height - 4] = "4,3"
    tiles[0][height - 4] = "1,5"

    spawn_y = next(y for y in range(2, height - 2)
                   if tiles[start][y - 1] == "1" and tiles[start][y] != "1"
                   and tiles[start][y + 1] != "1")

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    room = directory / f"{name}.txt"
    # The game fills connectivity and AI data at first load.
    encoded = "|".join(tile for column in tiles for tile in reversed(column)) + "|"
    lines = [name, f"{length}*{height}|-1|0", "2*8|0|0", "0,0",
             "Border: Solid", "", "", "", "", "-1|0|0", "", encoded]
    room.write_text("\n".join(lines) + "\n", encoding="ascii")
    room.with_name(name + "_1.png").write_bytes(_png())
    room.with_suffix(".json").write_text(json.dumps({
        "schema": 1, "layout": kind, "spawn_x": start, "spawn_y": spawn_y,
        "gravity": gravity,
    }, indent=2) + "\n", encoding="utf-8")
    return room


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("kind", choices=(*SUPPORTED_KINDS, "all"))
    parser.add_argument("--name")
    parser.add_argument("--arrangement", choices=("uniform", "alternating"))
    for option in ("length", "start", "gap", "rise", "pole-height", "spacing",
                   "shaft-width", "shaft-height", "platform-width", "gravity", "feature-x"):
        parser.add_argument(f"--{option}", type=float if option == "gravity" else int)
    args = vars(parser.parse_args())
    directory, kind, name = (args.pop(key) for key in ("directory", "kind", "name"))
    if kind == "all" and name:
        parser.error("--name applies to one layout.")
    try:
        for layout in KINDS if kind == "all" else (kind,):
            print(generate(directory, name or f"LAB_{layout.upper()}_01", layout,
                           **{key: value for key, value in args.items() if value is not None}))
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
