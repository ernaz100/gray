"""What steerv2's expected view is good for in Replica: read off the records of blind_steer.py (after blind_score.py).

    env/bin/python view_tests.py --out runs/blind --run steerv2-expect80 [--base every45_seen30]

1. Does the mismatch say that the plan is about to go wrong? Per walked frame of the run that records without acting
   (--mismatch inf): will the plan, if kept, take the head within the next second to where a head may not be? How well each
   value tells such frames from the others (1.0: perfectly, 0.5: not at all), over all frames and among frames equally far
   into their plan (a value that only grows with the plan's age is a clock).
2. The expected view against the view the plan was made from, by frames into the plan.
3. Free distance ahead read off the real and off the expected view against the map's.
4. Every run of the model: plans per walk, starts that go into something, that come within 1 m of the object.
5. Drawing several plans: do the drawn plans differ by the map, and does the score find the better ones?
Writes <out>/view_tests_<run>.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

from free_probe import free_of_pose
from loop import Scene


def told(value: np.ndarray, bad: np.ndarray) -> float:
    """The chance that a frame before trouble has a larger value than one that is not (area under the ROC curve)."""
    ok = np.isfinite(value)
    value, bad = value[ok], bad[ok]
    if bad.sum() == 0 or (~bad).sum() == 0:
        return float("nan")
    ranks = rankdata(value)
    return float((ranks[bad].sum() - bad.sum() * (bad.sum() + 1) / 2) / (bad.sum() * (~bad).sum()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--base", default="every45_seen30")
    args = parser.parse_args()
    starts = np.load(args.out / "starts.npz")
    record = np.load(args.out / f"{args.run}_{args.base}_mismatchinf_record.npz")
    track = np.load(args.out / f"{args.run}_{args.base}_mismatchinf.npz")["track"]
    walked, plan_xz = record["walked"], record["plan_xz"]
    order = record["start"]
    begins = np.flatnonzero(np.diff(walked[:, 0], prepend=np.inf) < 0)  # a new start where the frame number falls back
    start_of = np.zeros(len(walked), int)
    start_of[begins] = 1
    start_of = order[np.cumsum(start_of) - 1]
    scenes: dict[str, Scene] = {}
    soon, now_bad, true_free = np.zeros(len(walked), bool), np.zeros(len(walked), bool), np.zeros(len(walked))
    for n, (frame, step, plan) in enumerate(zip(walked[:, 0].astype(int), walked[:, 1].astype(int), walked[:, 8].astype(int))):
        name = str(starts["scene"][start_of[n]])
        scene = scenes.setdefault(name, Scene(name))
        free = lambda xz: scene.at(scene.free, np.array([xz[0], -xz[1]]))  # noqa: E731
        ahead = plan_xz[plan, step : step + 15]
        now_bad[n] = not free(plan_xz[plan, step - 1])
        soon[n] = any(not free(xz) for xz in ahead[np.isfinite(ahead[:, 0])])
        true_free[n] = free_of_pose(scene, track[start_of[n], frame].astype(np.float64))
    use = ~now_bad
    step = walked[:, 1]
    table = np.array([walked[step == s, 2].mean() for s in range(1, int(step.max()) + 1)])
    values = {"frames into the plan (a clock)": step, "mismatch": walked[:, 2], "mismatch against the view the plan was made from": walked[:, 3],
              "mismatch / its mean at this many frames into a plan": walked[:, 2] / table[step.astype(int) - 1], "mismatch / the error the model expects": walked[:, 2] / walked[:, 4],
              "the error the model expects": walked[:, 4], "free distance: expected view minus real view": walked[:, 5] - walked[:, 6],
              "minus free distance of the real view (no expectation)": -walked[:, 6], "minus free distance by the map (the truth)": -true_free}
    bands = [(1, 5), (6, 15), (16, 30), (31, 45)]
    out = {"frames": int(use.sum()), "before_trouble": int((soon & use).sum()), "tells_trouble": {}}
    print(f"{args.run}: {use.sum():,d} walked frames where the head is free; at {int((soon & use).sum()):,d} the kept plan goes where a head may not be within 1 s")
    for name, value in values.items():
        whole = told(value[use], soon[use])
        each = [told(value[use & (step >= a) & (step <= b)], soon[use & (step >= a) & (step <= b)]) for a, b in bands]
        out["tells_trouble"][name] = {"all": whole, **{f"{a}-{b}": e for (a, b), e in zip(bands, each)}}
        print(f"  {name:62s} {whole:.2f} | by frames into the plan " + " ".join(f"{a}-{b}: {e:.2f}" for (a, b), e in zip(bands, each)))
    out["by_frames_into_plan"] = {f"{a}-{b}": {"expected view": float(walked[(step >= a) & (step <= b), 2].mean()), "the view the plan was made from": float(walked[(step >= a) & (step <= b), 3].mean()),
                                               "error the model expects": float(walked[(step >= a) & (step <= b), 4].mean())} for a, b in bands}
    print("  squared error to the real view, by frames into the plan (expected view / the view the plan was made from / what the model expects): "
          + "; ".join(f"{k}: {v['expected view']:.2f} / {v['the view the plan was made from']:.2f} / {v['error the model expects']:.2f}" for k, v in out["by_frames_into_plan"].items()))
    out["free_distance"] = {"real view against the map": float(np.corrcoef(walked[:, 6], true_free)[0, 1]), "expected view against the map": float(np.corrcoef(walked[:, 5], true_free)[0, 1]),
                            "expected view against the real view": float(np.corrcoef(walked[:, 5], walked[:, 6])[0, 1]),
                            "expected against the map, by frames into the plan": {f"{a}-{b}": float(np.corrcoef(walked[(step >= a) & (step <= b), 5], true_free[(step >= a) & (step <= b)])[0, 1]) for a, b in bands}}
    print("  free distance ahead, correlation:", json.dumps(out["free_distance"]))

    scored = json.loads((args.out / "blind.json").read_text())["summary"]
    out["runs"] = {}
    print("  run | plans per walk | go into something | within 1 m of the object | metres")
    for file in sorted(args.out.glob(f"{args.run}_*.npz")):
        if file.stem.endswith(("_record", "_plans")):
            continue
        label = file.stem.replace("_", ", ")
        if label not in scored:
            continue
        setting = file.stem[len(args.run) + 1 :]
        other = args.out / f"{file.stem}_record.npz"
        every = int(setting.split("_")[0].replace("every", "")) if setting.startswith("every") else 75
        plans = float(np.load(other)["plans"].mean()) if other.exists() and len(np.load(other)["plans"]) else (1.0 if every >= 75 else 120 / every)
        s = scored[label]
        out["runs"][setting] = {"plans": plans, "into": s["go_into_something"], "there": s["there"], "travel_m": s["travel_m_mean"]}
        print(f"  {setting:42s} {plans:5.1f} {s['go_into_something']:4d} {s['there']:4d} {s['travel_m_mean']:6.2f}")
    out["choose"] = {}
    for other in sorted(args.out.glob(f"{args.run}_*choose*_record.npz")):
        r = np.load(other)
        bad, score = r["plan_bad"], r["plan_score"]
        differ = bad.max(1) > bad.min(1)
        rank = [spearmanr(s, -b).statistic for s, b in zip(score[differ], bad[differ]) if np.ptp(s) > 0]
        took = bad[np.arange(len(bad)), r["plan_pick"]]
        out["choose"][other.stem] = {"plans": int(len(bad)), "drawn_differ_by_the_map": float(differ.mean()), "bad_frames_first": float(bad[:, 0].mean()), "bad_frames_best": float(bad.min(1).mean()),
                                     "bad_frames_taken": float(took.mean()), "bad_frames_by_score": float(bad[np.arange(len(bad)), score.argmax(1)].mean()),
                                     "rank_correlation_score_to_map": float(np.nanmean(rank)) if rank else float("nan")}
        print(" ", other.stem, json.dumps(out["choose"][other.stem]))
    (args.out / f"view_tests_{args.run}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
