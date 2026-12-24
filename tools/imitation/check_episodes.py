#!/usr/bin/env python3
"""Check recorded demonstrations before uploading them for training.

    python3 tools/imitation/check_episodes.py ~/episodes
    python3 tools/imitation/check_episodes.py ~/episodes --sheet /tmp/sheet.jpg   # first/mid/last frames

One line per episode, plus warnings for the things that quietly ruin a
dataset:

  missing frames   the camera fell behind; the policy gets no image there
  no motion        an episode where nothing moved teaches "do nothing"
  tracks moved     the dig policy runs parked; a demo that drove is a
                   different task and should be discarded or relabelled
  short            under a few seconds is usually a mis-press of r
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from episode import load_episode  # noqa: E402


def check(path):
    meta, d = load_episode(path)
    n = meta["num_frames"]
    warnings = []
    missing = int((~d["has_image"]).sum())
    if missing:
        warnings.append(f"{missing} missing frames")
    travel = np.abs(np.diff(d["action"], axis=0)).sum(axis=0)
    if travel.sum() < 1.0:
        warnings.append("no motion")
    if np.abs(d["tracks"]).sum() > 0:
        warnings.append("tracks moved")
    if meta["duration_s"] < 3.0:
        warnings.append("short")
    moved = ", ".join(f"{name} {t:.0f}" for name, t in zip(meta["joint_names"], travel) if t >= 1)
    return meta, n, moved, warnings


def contact_sheet(paths, out):
    import cv2
    rows = []
    for p in paths:
        meta, d = load_episode(p)
        n = meta["num_frames"]
        tiles = []
        for i in (0, n // 2, n - 1):
            img = cv2.imread(str(Path(p) / "color" / f"{i:06d}.jpg"))
            if img is None:
                w, h = meta["image_size"]
                img = np.zeros((h, w, 3), np.uint8)
            cv2.putText(img, f"{Path(p).name} #{i}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
            tiles.append(img)
        rows.append(np.hstack(tiles))
    cv2.imwrite(out, np.vstack(rows))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", help="directory holding episode_XXXX folders")
    ap.add_argument("--sheet", help="write a contact sheet (first/middle/last frame per episode)")
    args = ap.parse_args()

    paths = sorted(p for p in Path(args.root).glob("episode_*") if (p / "data.npz").exists())
    if not paths:
        sys.exit(f"no saved episodes in {args.root}")
    total_s, bad = 0.0, 0
    for p in paths:
        meta, n, moved, warnings = check(p)
        total_s += meta["duration_s"]
        bad += bool(warnings)
        flag = ("  !! " + "; ".join(warnings)) if warnings else ""
        print(f"{p.name}  {n:5d} frames  {meta['duration_s']:6.1f}s  {meta['task']:<6} moved: {moved or '-'}{flag}")
    print(f"\n{len(paths)} episodes, {total_s / 60:.1f} min, {bad} with warnings")
    if args.sheet:
        contact_sheet(paths, args.sheet)
        print(f"contact sheet -> {args.sheet}")


if __name__ == "__main__":
    main()
