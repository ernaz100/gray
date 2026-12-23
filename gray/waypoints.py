#!/usr/bin/env python3
"""Does a model of gray/steer.py walk through a head pose it is given ahead (a waypoint)?

    python -m gray.waypoints --run <runs>/steerv3 --data <data> [--known shared]

Held-out moments that go 1 m or further, 30 frames seen. One later frame's head pose is given (``--ahead`` frames after the last
seen one) and the rest of the 5 s is generated around it (``steer.sample``, ``known_head``). Which pose:

    none        no waypoint, for comparison
    recorded    the recorded pose at that frame
    left, right the recorded pose turned by 60 degrees about where the last seen frame is, so the way there is another one than the
                model would take by itself: following it can only come from the waypoint

Printed per kind and distance ahead, in cm on the ground:

    beside      the frames before and after the waypoint, from the waypoint: a path that goes through it is within a step (about 10)
    jump        the largest step between two frames within 3 frames of the waypoint; "recorded" says what a real one is
    way         the generated path from the recorded one up to the waypoint (turned with the waypoint for left and right)
    after       the head's distance from the waypoint 1 s later (it should go on from there and not return to its own way)
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from gray import frames, steer
from gray.common import to_device
from gray.moments import collate

SEEN, TURN = 30, 60.0


def turned(pose: torch.Tensor, degrees: float) -> torch.Tensor:
    """Anchored head poses (B, L, 9), turned about the origin and the vertical."""
    here = torch.zeros(pose.shape[0], 9, device=pose.device, dtype=pose.dtype)  # a pose at the origin that looks ``degrees`` to the side
    yaw = torch.tensor(math.radians(degrees), device=pose.device, dtype=pose.dtype)
    ahead, right = torch.stack([-yaw.sin(), 0 * yaw, yaw.cos()]), torch.stack([yaw.cos(), 0 * yaw, yaw.sin()])
    axes = torch.stack([torch.linalg.cross(right, ahead), right, ahead], dim=1)
    here[:, 3:6], here[:, 6:9] = axes[0], axes[1]
    return frames.unanchor(pose, here)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True, help="folder with moments, tracks, pinhole, grids, cache and body")
    parser.add_argument("--known", choices=("clean", "shared"), default="clean", help="how the waypoint is given (steer.sample, known_as)")
    parser.add_argument("--ahead", type=int, nargs="+", default=[15, 30, 44], help="frames from the last seen one to the waypoint (15 a second)")
    parser.add_argument("--moments", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--noise", type=float, default=0.5, help="the starting noise is multiplied by this (4 steps and 0.5: as the planner draws)")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, stats, config = steer.load(args.run, device)
    d = args.data
    data = steer.Clips(d / "moments/moments.npz", d / "tracks", d / "pinhole", d / "cache", held=True, body=d / "body", text=config.get("text", "tokens"), seen=SEEN,
                       **({"vjepa": d / "vjepa-seen"} if config.get("vjepa") not in (None, "None") else {"patches": d / "grids"}))
    going = np.flatnonzero(np.asarray(data.table["going"])[data.rows])
    picked = np.random.default_rng(0).permutation(going)[: args.moments]
    loader = DataLoader(Subset(data, picked.tolist()), batch_size=args.batch_size, num_workers=args.workers, collate_fn=collate)
    sums: dict[tuple[str, int], list[np.ndarray]] = {}
    flat = lambda x: x[..., [0, 2]]  # noqa: E731
    for batch in loader:
        batch = to_device(batch, device)
        truth = frames.anchor(batch["pose"], batch["seen"] - 1)
        here = batch["pose"][:, SEEN - 1]
        for ahead in args.ahead:
            at = SEEN - 1 + ahead
            mask = torch.zeros(truth.shape[:2], dtype=torch.bool, device=device)
            mask[:, at] = True
            for kind, degrees in (("none", 0.0), ("recorded", 0.0), ("left", TURN), ("right", -TURN)):
                goal = truth if degrees == 0 else turned(truth, degrees)
                known = None if kind == "none" else (frames.unanchor(goal, here), mask)
                generator = torch.Generator(device=device).manual_seed(0)
                path = steer.sample(model, batch, stats, args.steps, 1, args.noise, 1.0, generator, device == "cuda", known_head=known, known_as=args.known)[0]
                for name, p in ((kind, path), ("the recorded path", goal)) if kind == "recorded" else ((kind, path),):
                    point = flat(goal[:, at])
                    beside = (flat(p[:, [at - 1, at + 1]]) - point[:, None]).norm(dim=-1).mean(1)
                    jump = flat(p[:, at - 3 : at + 4]).diff(dim=1).norm(dim=-1).amax(1)
                    way = (flat(p[:, SEEN : at + 1]) - flat(goal[:, SEEN : at + 1])).norm(dim=-1).mean(1)
                    after = (flat(p[:, min(at + 15, truth.shape[1] - 1)]) - point).norm(dim=-1)
                    sums.setdefault((name, ahead), []).append(torch.stack([beside, jump, way, after], dim=1).cpu().numpy() * 100)
    print(f"{args.run.name}, waypoint given {args.known}, {len(picked)} held-out moments that go, {args.steps} steps, noise times {args.noise:g}; mean cm")
    print("| waypoint | s ahead | beside | jump | way | after |\n|---|---:|---:|---:|---:|---:|")
    result = {}
    for (name, ahead), parts in sums.items():
        mean = np.concatenate(parts).mean(0)
        result[f"{name}@{ahead}"] = dict(zip(("beside", "jump", "way", "after"), mean.tolist()))
        print(f"| {name} | {ahead / 15:.1f} | " + " | ".join(f"{v:.1f}" for v in mean) + " |")
    (args.run / f"waypoints-{args.known}-steps-{args.steps}-noise-{args.noise:g}.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
