#!/usr/bin/env python3
"""The image grids of only the frames that can be "now" in a moment: a copy small enough to carry to another machine.

    python -m gray.grid_rows --grids <data>/grids --out <data>/grids-moments

<data>/grids (gray/patches.py --all) holds the 7 x 7 grid of every frame of every recording, 621 GB. Training and scoring
on moments (gray/head.py, gray/motion.py, gray/score.py) only read the grid of the frame at now, and now is the start of a
sentence moved by -5 to +15 frames. This writes, in the same form and readable by the same code, only those frames of the
recordings that have a moment of the navigation subset (about 35 GB):

    <out>/<id>/patches.npy   (M, 49, 384) f16   the kept frames, in the order of the recording
    <out>/<id>/rows.npy      (N,) i32           for each frame of the recording its row in patches.npy, -1 if not kept
    <out>/<id>/meta.json     counts

Asking for a frame that was not kept fails in the loader ("no image grid"), it is never silently another frame.
"""

from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from gray.moments import EARLY, LATE


def one(job: tuple[str, np.ndarray, Path, Path]) -> tuple[str, int]:
    name, nows, source, out = job
    target = out / name
    if (target / "meta.json").is_file():
        return name, json.loads((target / "meta.json").read_text())["kept"]
    rows = np.load(source / name / "rows.npy")
    grid = np.load(source / name / "patches.npy", mmap_mode="r")
    wanted = np.unique((nows[:, None] + np.arange(-EARLY, LATE + 1)[None]).ravel())
    wanted = wanted[(wanted >= 0) & (wanted < len(rows))]
    wanted = wanted[rows[wanted] >= 0]
    target.mkdir(parents=True, exist_ok=True)
    np.save(target / "patches.npy", np.ascontiguousarray(grid[rows[wanted]]))
    new = np.full(len(rows), -1, dtype=np.int32)
    new[wanted] = np.arange(len(wanted), dtype=np.int32)
    np.save(target / "rows.npy", new)
    (target / "meta.json").write_text(json.dumps({"sequence_id": name, "frames": int(len(rows)), "kept": int(len(wanted)), "moments": int(len(nows)),
                                                  "early": EARLY, "late": LATE, "from": str(source)}, indent=1))
    return name, int(len(wanted))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--moments", type=Path, default=Path("/ptmp/enazaren/gray/moments/moments.npz"))
    parser.add_argument("--grids", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--processes", type=int, default=16)
    args = parser.parse_args()
    table = np.load(args.moments)
    subset = table["subset"]
    by_sequence: dict[str, list[int]] = {}
    for name, now in zip(table["sequence"][subset].tolist(), table["now"][subset].tolist()):
        by_sequence.setdefault(name, []).append(now)
    jobs = [(name, np.array(nows, dtype=np.int64), args.grids, args.out) for name, nows in sorted(by_sequence.items())]
    print(f"{len(jobs)} recordings, {int(subset.sum()):,d} moments", flush=True)
    began, kept = time.time(), 0
    with Pool(args.processes) as pool:
        for i, (name, count) in enumerate(pool.imap_unordered(one, jobs)):
            kept += count
            if (i + 1) % 100 == 0 or i + 1 == len(jobs):
                print(f"{i + 1}/{len(jobs)}: {kept:,d} frames kept, {kept * 49 * 384 * 2 / 1e9:.1f} GB; {time.time() - began:.0f} s", flush=True)
    (args.out / "recordings.txt").write_text("\n".join(name for name, *_ in jobs) + "\n")
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
