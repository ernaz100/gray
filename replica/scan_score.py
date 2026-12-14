"""Scores the walks of blind_steer.py --scan and --box (torch env, CPU): the supervisor's two tests of 14 Dec.

    env/bin/python scan_score.py --out runs/scan [--stem steer] [--base every15_seen30]

A cheaper scan: per kind and level, of the 216 starts how many go into something and how many come within 1 m of the named
object (both by blind_score.py's rules, on the clean map), how far they walk, and for how many starts each differs from the
clean walk. With scan_views.json (scan.py --features) next to them: how alike the changed view is to the clean one.

A box that is suddenly there: per file, over the starts that count (<file>_boxes.npz). The head path is held against the
box's footprint from the frame it appears: "walks into it" is within MARGIN of the footprint (a body is wider than its
head path), "through it" inside the footprint itself. The same walk without the box goes through its middle, by
construction. "Turns away" is being 0.3 m or further from that walk at some frame before it would have reached the box.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from scipy import ndimage

from blind_score import first_hit, to_scan_track
from loop import Scene
from scan import Box

MARGIN, AWAY = 0.20, 0.30


def walks(file: Path, starts, scenes: dict, depths: dict) -> dict:
    data = np.load(file)
    rows = []
    for i in range(len(data["joints"])):
        name = str(starts["scene"][i])
        if name not in scenes:
            scenes[name] = Scene(name)
            depths[name] = ndimage.distance_transform_edt(scenes[name].blocked) * scenes[name].cell
        pelvis = to_scan_track(data["joints"][i], scenes[name].floor)[:, 0]
        rows.append((first_hit(scenes[name], depths[name], pelvis, 30) is not None, bool((scenes[name].to_object(pelvis[:, :2], str(starts["object"][i])) <= 1.0).any()),
                     float(np.linalg.norm(np.diff(pelvis[:, :2], axis=0), axis=1).sum())))
    return {"into": np.array([r[0] for r in rows]), "there": np.array([r[1] for r in rows]), "travel": np.array([r[2] for r in rows]), "track": data["track"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stem", default="steer")
    parser.add_argument("--base", default="every15_seen30")
    args = parser.parse_args()
    starts = np.load(args.out / "starts.npz")
    scenes, depths, result = {}, {}, {"scan": {}, "box": {}}
    clean = walks(args.out / f"{args.stem}_{args.base}.npz", starts, scenes, depths)
    views = json.loads((args.out / "scan_views.json").read_text()) if (args.out / "scan_views.json").exists() else {}
    count = len(clean["into"])
    print(f"{args.stem}, {args.base}, {count} starts, 8 s")
    print(f"{'the scan':<14}{'into something':>15}{'within 1 m':>12}{'walked':>9}{'  into: new / gone':>20}{'  view like the clean one':>26}{'  free distance off by':>23}")
    files = [(args.out / f"{args.stem}_{args.base}.npz", "full")] + [(f, f.stem.split("_scan-")[1]) for f in sorted(args.out.glob(f"{args.stem}_{args.base}_scan-*.npz")) if "_box" not in f.stem]
    for file, label in files:
        w = clean if label == "full" else walks(file, starts, scenes, depths)
        n = min(len(w["into"]), count)
        seen = views.get(label, {})
        result["scan"][label] = {"starts": n, "into_something": int(w["into"][:n].sum()), "within_1m": int(w["there"][:n].sum()), "travel_m": round(float(w["travel"][:n].mean()), 2),
                                 "into_new": int((w["into"][:n] & ~clean["into"][:n]).sum()), "into_gone": int((~w["into"][:n] & clean["into"][:n]).sum()), **seen}
        r = result["scan"][label]
        print(f"{label:<14}{r['into_something']:>15}{r['within_1m']:>12}{r['travel_m']:>8.2f} m{r['into_new']:>12} / {r['into_gone']:<5}"
              + (f"{seen['cosine']:>22.2f}{seen['free_error_m']:>21.2f} m" if seen else ""))

    for file in sorted(args.out.glob(f"{args.stem}_*_box*.npz")):
        if file.stem.endswith(("_boxes", "_record", "_plans")):
            continue
        boxes = np.load(file.with_name(file.stem + "_boxes.npz"), allow_pickle=True)
        named = re.search(r"_box([0-9.]+)at([0-9]+)(always)?", file.stem)
        since = int(named.group(2))
        ref_file = args.out / (re.sub(r"_scan-[a-z]+[0-9.]*", "", file.stem.replace(named.group(0), "")) + ".npz")  # the same walk without the box
        ref = clean if ref_file.name == f"{args.stem}_{args.base}.npz" else walks(ref_file, starts, scenes, depths)
        w = walks(file, starts, scenes, depths)
        rows = []
        for k, i in enumerate(boxes["start"]):
            if not boxes["valid"][k]:
                continue
            box = Box(boxes["centre"][k], boxes["size"][k], float(boxes["yaw"][k]))
            mine = np.stack([w["track"][i, :, 0], -w["track"][i, :, 2]], axis=-1)
            theirs = np.stack([ref["track"][i, :, 0], -ref["track"][i, :, 2]], axis=-1)
            gap, gap_ref = box.gap(mine[since:]), box.gap(theirs[since:])
            reach = since + int(np.argmax(gap_ref <= 0)) if (gap_ref <= 0).any() else len(theirs) - 1  # when the walk without it is in the box
            apart = np.linalg.norm(mine - theirs, axis=1)
            turned = np.flatnonzero(apart[since : reach + 1] >= AWAY)
            rows.append({"start": int(i), "into": bool((gap <= MARGIN).any()), "through": bool((gap <= 0).any()), "nearest_m": float(gap.min()),
                         "turns_away": bool(len(turned)), "turns_after_s": float(turned[0] / 15) if len(turned) else None, "reach_s": (reach - since) / 15,
                         "walked_after_m": float(np.linalg.norm(np.diff(mine[since:], axis=0), axis=1).sum()), "walked_after_without_m": float(np.linalg.norm(np.diff(theirs[since:], axis=0), axis=1).sum()),
                         "pixels": int(boxes["pixels"][k]), "scene_into": bool(w["into"][i]), "there": bool(w["there"][i]), "there_without": bool(ref["there"][i])})
        if not rows:
            continue
        n = len(rows)
        mean = lambda key: float(np.mean([r[key] for r in rows]))  # noqa: E731
        result["box"][file.stem] = {"starts_that_count": n, "into_box": sum(r["into"] for r in rows), "through_box": sum(r["through"] for r in rows), "turns_away": sum(r["turns_away"] for r in rows),
                                    "nearest_m_median": round(float(np.median([r["nearest_m"] for r in rows])), 2), "reach_s_mean": round(mean("reach_s"), 1),
                                    "walked_after_m": round(mean("walked_after_m"), 2), "walked_after_without_m": round(mean("walked_after_without_m"), 2),
                                    "share_of_picture": round(mean("pixels") / 896**2, 3), "there": sum(r["there"] for r in rows), "there_without": sum(r["there_without"] for r in rows), "rows": rows}
        r = result["box"][file.stem]
        print(f"{file.stem}: {n} starts count; into the box {r['into_box']} (through it {r['through_box']}), turns away before it {r['turns_away']}, nearest {r['nearest_m_median']:.2f} m (median); "
              f"walks {r['walked_after_m']:.2f} m after it appears (without it {r['walked_after_without_m']:.2f}); the box takes {r['share_of_picture']:.1%} of the picture when it appears, "
              f"{r['reach_s_mean']:.1f} s before the walk without it is in it; within 1 m of the object {r['there']} (without it {r['there_without']})")
        # does the view differ more from the expected one once the box is in it? (steerv2, recorded without acting on it)
        mine, theirs = file.with_name(file.stem + "_record.npz"), ref_file.with_name(ref_file.stem + "_record.npz")
        if mine.exists() and theirs.exists() and not named.group(3):
            a, b = np.load(mine), np.load(theirs)
            per = len(a["walked"]) // len(a["start"])
            if len(a["walked"]) == per * len(a["start"]) and len(b["walked"]) == per * len(b["start"]):  # no plan ended early: a row per walked frame
                with_box, without = a["walked"].reshape(len(a["start"]), per, -1), b["walked"].reshape(len(b["start"]), per, -1)
                counted = [int(i) for k, i in enumerate(boxes["start"]) if boxes["valid"][k] and i < len(with_box)]
                next_plan = int(without[0, without[0, :, 1] == 1, 0][without[0, without[0, :, 1] == 1, 0] > since][0]) if (without[0, without[0, :, 1] == 1, 0] > since).any() else per
                frames = slice(since - 1, next_plan - 1)  # the frames walked on the old plan with the box in view: the same poses in both walks
                before = slice(max(since - 16, 0), since - 1)
                x, y = with_box[counted][:, frames, 2].mean(1), without[counted][:, frames, 2].mean(1)
                r["mismatch"] = {"frames": [since, next_plan - 1], "with_box": round(float(x.mean()), 3), "without": round(float(y.mean()), 3), "higher_in": int((x > y).sum()), "of": len(counted),
                                 "second_before": round(float(with_box[counted][:, before, 2].mean()), 3)}
                m = r["mismatch"]
                print(f"    the view against the expected one, frames {since} to {next_plan - 1} (same poses, the box in view or not): {m['with_box']:.2f} with the box, {m['without']:.2f} without; "
                      f"higher with the box in {m['higher_in']} of {m['of']} starts; in the second before {m['second_before']:.2f}")
    (args.out / f"scan_{args.stem}.json").write_text(json.dumps({"rule": {"margin_m": MARGIN, "away_m": AWAY}, **result}, indent=1))


if __name__ == "__main__":
    main()
