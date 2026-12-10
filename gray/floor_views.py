#!/usr/bin/env python3
"""The view of steerv2-floor: per frame, the mean of the lower-middle cells of the 7 x 7 image grid (where the floor ahead is).

    python -m gray.floor_views --grids <data>/grids --out <data>/floor

Reads <grids>/<recording>/{patches.npy (K, 49, 384), rows.npy (frames; -1: no grid)} of gray/patches.py --all and writes
<out>/<recording>/dino.npy (frames, 384), the layout of the class tokens, so that gray.steer2 --images <out> trains on it.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from gray.steer2 import FLOOR


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--grids", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    folders = sorted(p for p in args.grids.iterdir() if (p / "patches.npy").exists())
    for count, folder in enumerate(folders):
        target = args.out / folder.name / "dino.npy"
        if target.exists():
            continue
        grid, rows = np.load(folder / "patches.npy", mmap_mode="r"), np.load(folder / "rows.npy")
        pooled = np.concatenate([np.asarray(grid[a : a + 4096][:, FLOOR], dtype=np.float32).mean(1) for a in range(0, len(grid), 4096)])
        out = np.zeros((len(rows), pooled.shape[1]), np.float16)
        out[rows >= 0] = pooled[rows[rows >= 0]]
        target.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(target) + ".tmp.npy", out)
        Path(str(target) + ".tmp.npy").rename(target)
        if (count + 1) % 50 == 0:
            print(f"{count + 1} of {len(folders)}", flush=True)
    print(f"{len(folders)} recordings in {args.out}")


if __name__ == "__main__":
    main()
