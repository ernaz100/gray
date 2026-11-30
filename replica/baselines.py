"""What the closed loop of loop.py gives without a planner: the same episodes, walked by rules that see nothing.

    env/bin/python baselines.py --episodes 24 --out runs/head-v5-c [--speed 0.5] [--refused slide]

straight   walks along the start heading at a constant speed
wander     the same, and takes a new random heading whenever a step is refused (or, sliding, after a second of sliding)
shortest   knows where the object is and walks the shortest way over the floor at that speed: what could be reached at all

The floor rules use the step rule of loop.py (Scene.step). No pictures are rendered. Writes episodes-<rule>.json with the
fields summary.py reads.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from loop import NEAR, RATE, Scene, episodes_of, heading, upright_starts
from paths import DATA


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--scenes", nargs="*", default=None)
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--seconds", type=int, default=12)
    parser.add_argument("--speed", type=float, default=0.5, help="metres per second")
    parser.add_argument("--refused", choices=["stay", "slide"], default="slide")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    real = upright_starts()
    scenes = args.scenes or sorted(p.stem for p in (DATA / "replica_hab").glob("*apartment*.npz"))
    results = {"straight": [], "wander": [], "shortest": []}
    for name in scenes:
        scene = Scene(name)
        for task in episodes_of(scene, args.seed, args.episodes, real):
            kind, far = task["object"], task["far"]
            first = float(far[task["row"], task["col"]])
            base = {"scene": name, "episode": task["episode"], "object": kind, "seed": args.seed, "start_m": round(first, 2), "bearing_deg": round(task["bearing"]),
                    "straight_m": round(task["straight"], 2), "steps": args.seconds * RATE}
            time = first / args.speed
            there = time <= args.seconds
            results["shortest"].append(base | {"arrived_s": round(time, 2) if there else None, "there_at_end": there, "refused_steps": 0, "slid_steps": 0,
                                               "walked_m": round(min(first, args.speed * args.seconds), 2), "covered": round(min(1.0, args.speed * args.seconds / first), 3)})
            for rule in ("straight", "wander"):
                turn = np.random.default_rng([args.seed, 2, task["noise"]])
                xz, yaw = task["pose"][[0, 2]].copy(), heading(task["pose"])
                refused = slid = run = 0
                walked, arrived, nearest = 0.0, None, first
                for step in range(args.seconds * RATE):
                    move = args.speed / RATE * np.array([-math.sin(yaw), math.cos(yaw)])
                    new, how = scene.step(xz, move, args.refused == "slide")
                    refused += how == "refused"
                    slid += how == "slid"
                    run = run + 1 if how == "slid" else 0
                    if rule == "wander" and (how == "refused" or run >= RATE):
                        yaw, run = turn.uniform(0, 2 * math.pi), 0
                    walked += float(np.hypot(*(new - xz)))
                    xz = new
                    here = np.array([xz[0], -xz[1]])
                    r, c = scene.cell_of(here)
                    if 0 <= r < far.shape[0] and 0 <= c < far.shape[1] and np.isfinite(far[r, c]):
                        nearest = min(nearest, float(far[r, c]))
                    if arrived is None and scene.to_object(here, kind) <= NEAR:
                        arrived = (step + 1) / RATE
                gap = scene.to_object(np.array([xz[0], -xz[1]]), kind)
                results[rule].append(base | {"end_to_object_m": round(gap, 2), "there_at_end": bool(gap <= NEAR), "arrived_s": arrived, "refused_steps": int(refused),
                                             "slid_steps": int(slid), "walked_m": round(walked, 2), "covered": round(1 - nearest / first, 3)})
    for rule, rows in results.items():
        (args.out / f"episodes-{rule}.json").write_text(json.dumps(rows, indent=1))
        print(f"{rule:9s} n={len(rows)}  there at some time {np.mean([r['arrived_s'] is not None for r in rows]):.0%}  at the end {np.mean([r['there_at_end'] for r in rows]):.0%}  "
              f"covered {np.mean([r['covered'] for r in rows]):.0%}  refused {sum(r['refused_steps'] for r in rows) / sum(r['steps'] for r in rows):.1%}  walked {np.mean([r['walked_m'] for r in rows]):.1f} m")


if __name__ == "__main__":
    main()
