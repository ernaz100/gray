"""Sentences other than "C walks towards the X." on the 216 Replica starts: does the walk change with the sentence? (torch env, CPU)

    env/bin/python prompt_score.py --out runs/prompts [--base runs/blind/steer_every15_seen30.npz]

Each folder <out>/<kind>/ holds starts.npz (the starts of runs/blind with another sentence) and the walk walk.py made
from it (steer_every15_seen30.npz): the same starts, first views and random numbers as the base, so a difference is the sentence's.
Per kind, and for the base, of the 216 starts:

    into something    the pelvis is in a blocked cell for 0.3 s while moving (walk_score.py's rule)
    within 1 m        of the object the base sentence names, at any time; "stays": also at the end
    passes            comes within 1.5 m of it and is then 1 m or more further from it than at its nearest
    stops             moves under 0.2 m/s in the last second
    turn              how far the head has turned, left positive, after 2 s and after 8 s (every turn on the way summed, so
                      a full turn is 360); "left" / "right": 30 degrees or more that way after 2 s
    turns round       has turned 120 degrees or more, either way, within 3 s

Left is the camera's own left (the second axis of the head pose; loop.camera_of). Writes <out>/prompts.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from walk_score import first_hit, to_scan_track
from scene import Scene
from paths import WORK

RATE = 15


def turned(track: np.ndarray) -> np.ndarray:
    """Head poses (T, 9) -> degrees turned since the first, left positive, every frame's turn summed (T,)."""
    first, second = track[:, 3:6], track[:, 6:9]
    third = np.cross(first, second)
    forward = np.stack([first[:, 2], third[:, 2]], axis=-1)  # the camera's forward axis seen from above (the track's x and z)
    left = np.stack([first[:, 1], third[:, 1]], axis=-1)
    hand = np.sign(np.median(forward[:, 0] * left[:, 1] - forward[:, 1] * left[:, 0]))  # which way round left is from forward
    cross = forward[:-1, 0] * forward[1:, 1] - forward[:-1, 1] * forward[1:, 0]
    dot = (forward[:-1] * forward[1:]).sum(-1)
    return np.concatenate([[0.0], np.cumsum(np.degrees(np.arctan2(cross, dot)) * hand)])


def measures(data, starts, scenes: dict, depths: dict) -> dict[str, np.ndarray]:
    rows = {k: [] for k in ("into", "there", "stays", "passes", "stops", "travel", "nearest", "turn2", "turn8", "round", "beside", "stays_beside")}
    for i, name in enumerate(starts["scene"]):
        name = str(name)
        if name not in scenes:
            scenes[name] = Scene(name)
            depths[name] = ndimage.distance_transform_edt(scenes[name].blocked) * scenes[name].cell
        scene = scenes[name]
        pelvis = to_scan_track(data["joints"][i], scene.floor)[:, 0]  # 30 per second
        far = scene.to_object(pelvis[:, :2], str(starts["object"][i]))
        nearest = int(far.argmin())
        step = np.linalg.norm(np.diff(pelvis[:, :2], axis=0), axis=1)
        turn = turned(data["track"][i])
        rows["into"].append(first_hit(scene, depths[name], pelvis, 30) is not None)
        rows["there"].append(far.min() <= 1.0)
        rows["stays"].append(far[-1] <= 1.0)
        beside = np.array([scene.at(scene.beside(str(starts["object"][i])), at) for at in pelvis[:, :2]])  # within 1 m and no wall between
        rows["beside"].append(beside.any())
        rows["stays_beside"].append(beside[-1])
        rows["passes"].append(far.min() <= 1.5 and far[nearest:].max() >= far.min() + 1.0)
        rows["stops"].append(step[-30:].sum() < 0.2)
        rows["travel"].append(step.sum())
        rows["nearest"].append(far.min())
        rows["turn2"].append(turn[2 * RATE])
        rows["turn8"].append(turn[-1])
        rows["round"].append(np.abs(turn[: 3 * RATE + 1]).max() >= 120)
    return {k: np.array(v) for k, v in rows.items()}


def summary(m: dict[str, np.ndarray], keep: np.ndarray) -> dict:
    count = lambda key: int(m[key][keep].sum())  # noqa: E731
    return {"starts": int(keep.sum()), "into_something": count("into"), "within_1m": count("there"), "stays_within_1m": count("stays"), "beside": count("beside"), "stays_beside": count("stays_beside"), "passes": count("passes"),
            "stops": count("stops"), "travel_m": round(float(m["travel"][keep].mean()), 2), "nearest_m_median": round(float(np.median(m["nearest"][keep])), 2),
            "turn_2s_median": round(float(np.median(m["turn2"][keep])), 1), "turn_8s_median": round(float(np.median(m["turn8"][keep])), 1),
            "left_2s": int((m["turn2"][keep] >= 30).sum()), "right_2s": int((m["turn2"][keep] <= -30).sum()),
            "left_8s": int((m["turn8"][keep] >= 30).sum()), "right_8s": int((m["turn8"][keep] <= -30).sum()), "turns_round_3s": count("round")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base", type=Path, default=WORK / "runs/blind/steer_every15_seen30.npz")
    parser.add_argument("--walk", default="steer_every15_seen30.npz")
    args = parser.parse_args()
    starts = np.load(args.base.parent / "starts.npz")
    scenes, depths = {}, {}
    behind = starts["bearing"] > 90  # the object is behind the walker at the start
    walks = {"towards (the base)": (args.base, str(starts["sentence"][0]))}
    for folder in sorted(p.parent for p in args.out.glob(f"*/{args.walk}")):
        walks[folder.name] = (folder / args.walk, str(np.load(folder / "starts.npz")["sentence"][0]))
    result, per = {}, {}
    for kind, (file, sentence) in walks.items():
        per[kind] = measures(np.load(file), starts, scenes, depths)
        result[kind] = {"sentence": sentence, "all": summary(per[kind], np.ones(len(behind), bool)), "object_behind": summary(per[kind], behind),
                        "object_ahead": summary(per[kind], ~behind)}
    base = per["towards (the base)"]
    print(f"{'sentence (for the first start)':<56}{'into':>5}{'1 m':>5}{'stays':>6}{'passes':>7}{'stops':>6}{'walked':>8}{'turn 2 s':>9}{'8 s':>7}{'left/right 2 s':>16}{'8 s':>10}{'round':>6}{'same as base':>14}")
    for kind, r in result.items():
        a, m = r["all"], per[kind]
        same = int((np.abs(m["turn8"] - base["turn8"]) < 1.0).sum())  # walks that are the base walk again
        result[kind]["same_walk_as_base"] = same
        print(f"{r['sentence']:<56}{a['into_something']:>5}{a['within_1m']:>5}{a['stays_within_1m']:>6}{a['passes']:>7}{a['stops']:>6}{a['travel_m']:>7.2f}m{a['turn_2s_median']:>9.0f}"
              f"{a['turn_8s_median']:>7.0f}{a['left_2s']:>9} /{a['right_2s']:>4}{a['left_8s']:>6} /{a['right_8s']:>4}{a['turns_round_3s']:>6}{same:>14}")
    b = result["towards (the base)"]["object_behind"]
    print(f"\nthe {b['starts']} starts with the object behind the walker:")
    for kind, r in result.items():
        a = r["object_behind"]
        print(f"  {r['sentence']:<54} within 1 m {a['within_1m']:>3}, turns round within 3 s {a['turns_round_3s']:>3}, into something {a['into_something']:>3}, walked {a['travel_m']:.2f} m")
    (args.out / "prompts.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
