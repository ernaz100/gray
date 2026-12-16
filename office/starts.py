#!/usr/bin/env python3
"""Starts in the office scan, taken from the recorded walks (torch env; Habitat draws the first views).

    cd replica && env/bin/python ../office/starts.py --out runs/office          # named things: "C walks towards the <object>."
    ...                                              also writes runs/office-forward: every start, with "C walks forward."

A start is a moment of one of the three recordings, every ``--step`` seconds, kept when the person stands or walks there:
the camera is 1.4 m or more above the floor, over the main walkable floor and 0.3 m or more from anything blocked, and
not looking straight down. Taken from the recording: the place and the direction the camera looks in, seen from above.
Not taken: the camera's height and tilt. The recording's camera is an action camera on the head that looks about 30
degrees down; the motion model knows the camera of the Aria glasses, so, as in Replica, the height and tilt are those of
a recorded Nymeria head pose (loop.upright_starts), drawn with a fixed seed.

Named things: the classes door, chair, table and sofa of the scene file (office/objects.py); a start gets, in turn, a
class of which one stands 2 to 6 m of walking away (the rule of the Replica starts); a start with none is in the
"forward" set only. Starts one second apart see nearly the same place: they are not independent samples.

Writes starts.npz as blind_starts.py does (scene, object, sentence, pose, floor, picture, bearing), and with it what the
person did from that moment: ``person`` (121, 2), the recorded camera every 1/15 s for 8 s in the scan's frame (NaN where
the recording has no pose or has ended), ``recording`` and ``frame``.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "replica"))
from loop import PHRASE, Scene, camera_of, place, upright_starts  # noqa: E402
from paths import LOCAL as L  # noqa: E402
from scan import Flat  # noqa: E402

D = L / "data"
NAME = "TUB_2OG"
RECORDINGS = ("SUB6_TUB_2OG_multiroom.03", "SUB6_TUB_2OG_multiroom.05", "SUB6_TUB_2KIT_realdemo.06")
KINDS = ("door", "chair", "table", "sofa")
FPS = 30


def rotation(q: list[float]) -> np.ndarray:
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--step", type=float, default=1.0, help="seconds between the moments tried")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    scene, real, rng = Scene(NAME), upright_starts(), np.random.default_rng(args.seed)
    fields = {kind: scene.walking_distance(scene.near(kind)) for kind in KINDS}
    out = {k: [] for k in ("scene", "object", "sentence", "pose", "floor", "picture", "bearing", "person", "recording", "frame", "walks")}
    tried = dropped = turn = 0
    why = {"no pose": 0, "low camera": 0, "not on free floor": 0, "looks down": 0, "nothing 2 to 6 m away": 0}
    renderer = Flat(NAME, lit=True)
    for recording in RECORDINGS:
        cam = json.loads((D / "ireplica/camera_localization" / f"{recording}.json").read_text())
        keys = sorted(cam)
        where = np.array([cam[k]["position"] if cam[k] and cam[k].get("position") else [np.nan] * 3 for k in keys], dtype=np.float64)
        for f in range(0, len(keys) - 1, int(round(args.step * FPS))):
            tried += 1
            if not np.isfinite(where[f, 0]):
                why["no pose"] += 1; continue
            if where[f, 2] - scene.floor < 1.4:
                why["low camera"] += 1; continue
            xy = where[f, :2]
            row, col = scene.cell_of(xy)
            if not (scene.at(scene.main, xy) and scene.clear[row, col] >= 0.3):
                why["not on free floor"] += 1; continue
            forward = rotation(cam[keys[f]]["quaternion"])[:2, 2]
            if np.linalg.norm(forward) < 0.3:
                why["looks down"] += 1; continue
            forward = forward / np.linalg.norm(forward)
            near = [kind for kind in KINDS if 2.0 <= fields[kind][row, col] <= 6.0]
            kind = near[turn % len(near)] if near else ""
            turn += bool(near)
            why["nothing 2 to 6 m away"] += not near
            start = real[rng.integers(len(real))].copy().astype(np.float64)
            flat = lambda yaw: camera_of(place(start[None], yaw, xy[0], -xy[1])[0], scene.floor)[:2, 2]  # noqa: E731
            base = flat(0.0)
            wanted = math.atan2(forward[1], forward[0]) - math.atan2(base[1], base[0])
            yaw = min((wanted, -wanted), key=lambda a: -float(flat(a) @ forward) / max(np.linalg.norm(flat(a)), 1e-9))
            pose = place(start[None], yaw, xy[0], -xy[1])[0]
            looks = camera_of(pose, scene.floor)[:2, 2]
            assert float(looks @ forward) / np.linalg.norm(looks) > 0.999, "the start does not look where the recording looked"
            bearing = float("nan")
            if kind:
                towards = min((c[:2] - xy for c in scene.centres[scene.names == kind]), key=np.linalg.norm)
                bearing = math.degrees(math.acos(float(np.clip(towards @ forward / max(np.linalg.norm(towards), 1e-6), -1, 1))))
            later = f + 2 * np.arange(121)
            person = np.full((121, 2), np.nan)
            ok = later < len(where)
            person[ok] = where[later[ok], :2]
            picture = renderer(camera_of(pose, scene.floor))
            out["scene"].append(NAME); out["object"].append(kind); out["sentence"].append(f"C walks towards the {PHRASE[kind]}." if kind else "")
            out["pose"].append(pose); out["floor"].append(scene.floor); out["bearing"].append(bearing); out["person"].append(person)
            out["recording"].append(recording); out["frame"].append(f)
            out["walks"].append(float(np.nansum(np.linalg.norm(np.diff(person, axis=0), axis=1))))
            out["picture"].append(np.asarray(Image.fromarray(picture).resize((448, 448), Image.LANCZOS)))
    renderer.close()
    arrays = {k: np.array(v) for k, v in out.items()}
    named = arrays["object"] != ""
    for folder, keep, sentences in ((args.out, named, arrays["sentence"]),
                                    (args.out.with_name(args.out.name + "-forward"), np.ones(len(named), bool), np.array(["C walks forward."] * len(named)))):
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(folder / "starts.npz", **{k: v[keep] for k, v in {**arrays, "sentence": sentences}.items()})
    black = np.array([(p.sum(-1) == 0).mean() for p in arrays["picture"]])
    print(f"{tried} moments tried, {len(named)} starts, {int(named.sum())} of them with a named thing 2 to 6 m away; not a start, or without a thing: {why}")
    print("by recording:", {r: int((arrays["recording"] == r).sum()) for r in RECORDINGS}, "| by object:", {k: int((arrays["object"] == k).sum()) for k in KINDS})
    print(f"the person walks {np.median(arrays['walks']):.2f} m in the 8 s after a start (median; 1 m or more in {int((arrays['walks'] >= 1).sum())}); "
          f"object behind the camera (bearing over 90) in {int((arrays['bearing'] > 90).sum())} of {int(named.sum())}; black share of the first view: median {np.median(black):.0%}, over a third in {int((black > 1 / 3).sum())}")


if __name__ == "__main__":
    main()
