#!/usr/bin/env python3
"""Make printable ArUco markers for the markers in the map file.

    python3 tools/perception/make_aruco_markers.py                    # all markers in the default map
    python3 tools/perception/make_aruco_markers.py --map my_map.yaml --out ~/markers
    python3 tools/perception/make_aruco_markers.py --ids 0 1 --size 0.20

Writes one PDF page per marker (markers.pdf) plus a PNG each. Every page is
at true physical size: print at 100% / "actual size", never "fit to page".
Then measure the black square with a ruler and put that number in the map
file's marker_size -- printers scale by a percent or two, and that becomes a
percent of range error on every fix.

The white margin around the black square is part of the marker: the
detector needs it. Do not trim it off, and mount the marker flat (a curled
marker is a mis-sized marker).
"""

import argparse
import os
import sys

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src", "excavator_perception"))
from excavator_perception.aruco_map import MarkerMap, get_dictionary, render_marker  # noqa: E402

#: A4 minus ~5 mm a side that most printers cannot reach.
A4_PRINTABLE_MM = (200, 287)

DEFAULT_MAP = os.path.join(HERE, "..", "..", "src", "excavator_perception", "config", "aruco_map.yaml")


def make_page(dictionary, marker_id, size_m, dpi):
    px_per_m = dpi / 0.0254
    side = int(round(size_m * px_per_m))
    # White quiet zone of one cell (a 4x4 marker is 6 cells across with its
    # border). That is what the detector needs, and it is what lets a 150 mm
    # 4x4 marker fit the printable width of A4.
    cells = get_dictionary(dictionary).markerSize + 2
    margin = int(round(side / cells))
    label_h = int(0.012 * px_per_m)
    page = Image.new("L", (side + 2 * margin, side + 2 * margin + label_h), 255)
    page.paste(Image.fromarray(render_marker(dictionary, marker_id, side)), (margin, margin))
    draw = ImageDraw.Draw(page)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", max(10, label_h // 2))
    except OSError:
        font = ImageFont.load_default()
    draw.text((margin, side + 2 * margin - label_h // 3),
              f"{dictionary}  id {marker_id}  black square {size_m * 1000:.0f} mm  (print at 100%)",
              fill=0, font=font)
    # Cut marks at the outer edge of the quiet zone.
    w, h = page.size
    for x, y in ((0, 0), (w - 1, 0), (0, side + 2 * margin - 1), (w - 1, side + 2 * margin - 1)):
        draw.line((x - 20, y, x + 20, y), fill=128)
        draw.line((x, y - 20, x, y + 20), fill=128)
    return page


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", default=DEFAULT_MAP, help="marker map YAML (ids, sizes, dictionary)")
    ap.add_argument("--ids", type=int, nargs="*", help="only these ids (default: all in the map)")
    ap.add_argument("--size", type=float, help="override black-square edge, metres")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--out", default="aruco_markers", help="output directory")
    args = ap.parse_args()

    marker_map = MarkerMap.load(args.map)
    ids = args.ids if args.ids else sorted(marker_map.markers)
    os.makedirs(args.out, exist_ok=True)

    pages = []
    for mid in ids:
        if args.size:
            size = args.size
        elif mid in marker_map.markers:
            size = marker_map.markers[mid].size
        else:
            sys.exit(f"id {mid} is not in {args.map}; pass --size")
        page = make_page(marker_map.dictionary, mid, size, args.dpi)
        w_mm, h_mm = (v / args.dpi * 25.4 for v in page.size)
        if w_mm > A4_PRINTABLE_MM[0] or h_mm > A4_PRINTABLE_MM[1]:
            print(f"  note: page is {w_mm:.0f} x {h_mm:.0f} mm, bigger than A4's printable "
                  f"{A4_PRINTABLE_MM[0]} x {A4_PRINTABLE_MM[1]} mm -- needs A3, or use --size 0.15")
        png = os.path.join(args.out, f"aruco_{mid:02d}.png")
        page.save(png, dpi=(args.dpi, args.dpi))
        pages.append(page)
        print(f"id {mid:2d}  {size * 1000:.0f} mm  -> {png}")

    pdf = os.path.join(args.out, "markers.pdf")
    pages[0].save(pdf, save_all=True, append_images=pages[1:], resolution=args.dpi)
    print(f"{len(pages)} pages -> {pdf}   (print at 100%, then measure the black square)")


if __name__ == "__main__":
    main()
