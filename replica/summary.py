"""The numbers of a closed-loop run (loop.py), with the blind rules of baselines.py beside them if given.

    python summary.py runs/head-v5-c [runs/baselines-slide]
"""
import json
import sys
from pathlib import Path

import numpy as np

folder = Path(sys.argv[1])
R = {t: json.load(open(folder / f"episodes-{t}.json")) for t in ("right", "wrong", "none")}
if len(sys.argv) > 2:
    R |= {t: json.load(open(Path(sys.argv[2]) / f"episodes-{t}.json")) for t in ("straight", "wander", "shortest")}
ever = lambda r: r["arrived_s"] is not None  # noqa: E731
print("same starts:", all(len({(r["start_m"], r["object"], r["bearing_deg"]) for r in rows}) == 1 for rows in zip(*R.values())))


def line(rs):
    steps = sum(r["steps"] for r in rs)
    return (f"n={len(rs):3d}  some time {np.mean([ever(r) for r in rs]):4.0%}  at end {np.mean([r['there_at_end'] for r in rs]):4.0%}  covered {np.mean([r['covered'] for r in rs]):4.0%}  "
            f"refused {sum(r['refused_steps'] for r in rs) / steps:5.1%}  slid {sum(r.get('slid_steps', 0) for r in rs) / steps:5.1%}  any refused {np.mean([r['refused_steps'] > 0 for r in rs]):4.0%}  "
            f"walked {np.mean([r['walked_m'] for r in rs]):.1f} m  way {np.mean([r['start_m'] for r in rs]):.1f} m")


for t, rs in R.items():
    print(f"{t:8s}", line(rs))
rng = np.random.default_rng(0)
n = len(R["right"])
i = rng.integers(n, size=(5000, n))
for key, f in (("some time", ever), ("at end", lambda r: r["there_at_end"]), ("covered", lambda r: r["covered"])):
    a = np.array([f(r) for r in R["right"]], float)
    for other in [t for t in R if t != "right"]:
        o = np.array([f(r) for r in R[other]], float)
        d = (a[i] - o[i]).mean(1)
        print(f"{key}: right minus {other} {(a - o).mean():+.1%}  (95 %: {np.percentile(d, 2.5):+.1%} to {np.percentile(d, 97.5):+.1%})")
for name, keep in (("object ahead at the start (within 40 degrees)", lambda r: r["bearing_deg"] <= 40), ("to the side (40 to 100)", lambda r: 40 < r["bearing_deg"] <= 100),
                   ("behind (over 100)", lambda r: r["bearing_deg"] > 100), ("way 2 to 3.5 m", lambda r: r["start_m"] <= 3.5), ("way 3.5 to 6 m", lambda r: r["start_m"] > 3.5)):
    k = [j for j, r in enumerate(R["right"]) if keep(r)]
    print(f"{name:46s} n={len(k):3d}  " + "  ".join(f"{t} {np.mean([ever(R[t][j]) for j in k]):4.0%}" for t in R))
for key in ("object", "scene"):
    for v in sorted({r[key] for r in R["right"]}):
        k = [j for j, r in enumerate(R["right"]) if r[key] == v]
        print(f"  {v:16s} n={len(k):3d}  " + "  ".join(f"{t} {np.mean([ever(R[t][j]) for j in k]):4.0%}" for t in R))
rs = R["right"]
held = lambda r: r["refused_steps"] + r.get("slid_steps", 0)  # noqa: E731
stuck = [r for r in rs if held(r) >= 45]
print(f"episodes with 3 s or more of refused or sliding steps: {len(stuck) / len(rs):.0%}; they arrive in {np.mean([ever(r) for r in stuck]) if stuck else 0:.0%}; "
      f"the others in {np.mean([ever(r) for r in rs if held(r) < 45]):.0%}")
print("arrival time, median s:", np.median([r["arrived_s"] for r in rs if ever(r)]), "; of those that arrive, still there at the end:", f"{np.mean([r['there_at_end'] for r in rs if ever(r)]):.0%}")

if "planned_m" in rs[0]:
    print("\nDoes the plan get shorter at the object? Where the 5 s plan ends, metres from here, per second of the episodes:")
    for t in ("right", "wrong", "none"):
        plan = np.array([p for r in R[t] for p in r["planned_m"]])
        gap = np.array([g for r in R[t] for g in r["to_object_m"]])
        print(f"  {t:6s} within 1 m of the object: median {np.median(plan[gap <= 1]):.2f} m (n={int((gap <= 1).sum())});  1 to 2 m: {np.median(plan[(gap > 1) & (gap <= 2)]):.2f};  "
              f"further: {np.median(plan[gap > 2]):.2f}")
    print("A stop rule: the episode ends at the first second whose plan ends less than this far from here; success is to have stopped within 1 m of the object.")
    for limit in (0.25, 0.5, 0.75, 1.0, 1.5):
        cells = []
        for t in ("right", "wrong", "none"):
            stops = [next((s for s, p in enumerate(r["planned_m"]) if p < limit), None) for r in R[t]]
            good = [s is not None and r["to_object_m"][s] <= 1 for s, r in zip(stops, R[t])]
            cells.append(f"{t}: stops {np.mean([s is not None for s in stops]):4.0%}, at the object {np.mean(good):4.0%}")
        print(f"  under {limit:.2f} m   " + "   ".join(cells))
