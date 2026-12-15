"""What the tables of scan_score.py leave open, read off the same files (torch env, CPU; results of 15 Dec in DESIGN.md).

    env/bin/python scan_after.py --out runs/scan

(0) Each cheaper scan against the clean walks, start by start: collisions new and gone, the object reached no more and newly
    (two-sided sign test), the change in distance walked with its 95 % interval.
(1) How often walks whose views were changed without any obstacle pass the place of the box: what "into the box" is worth.
(2) How much of the picture the box takes along the walk (rays through the box, nothing of the room hiding it), and where
    the camera looks.
(3) steerv2, recorded only: mismatch, the view against the one the plan was made from and the free distance read off the
    view, on the same poses with the box in view and without.
"""
import argparse
import math
from pathlib import Path

import numpy as np
from scipy import stats

from loop import Scene, camera_of
from scan import FOCAL, SIZE, Box
from scan_score import MARGIN, walks

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--out", type=Path, required=True)
O = parser.parse_args().out
starts = np.load(O / "starts.npz")

print("(0) each cheaper scan against the clean walks, start by start")
scenes, depths = {}, {}
clean = walks(O / "steer_every15_seen30.npz", starts, scenes, depths)
for k in ("texel1", "texel2", "texel4", "texel8", "vertex0", "holes5", "holes15", "holes30", "debris1", "debris4", "debris16"):
    w = walks(O / f"steer_every15_seen30_scan-{k}.npz", starts, scenes, depths)
    new, gone = int((w["into"] & ~clean["into"]).sum()), int((~w["into"] & clean["into"]).sum())
    lost, won = int((~w["there"] & clean["there"]).sum()), int((w["there"] & ~clean["there"]).sum())
    p_into = stats.binomtest(new, new + gone, 0.5).pvalue if new + gone else 1.0
    p_there = stats.binomtest(lost, lost + won, 0.5).pvalue if lost + won else 1.0
    d = w["travel"] - clean["travel"]
    row = dict(into=int(w["into"].sum()), new=new, gone=gone, p_into=round(float(p_into), 4), there=int(w["there"].sum()), lost=lost, won=won, p_there=round(float(p_there), 4),
                  travel=round(float(w["travel"].mean()), 2), travel_diff=round(float(d.mean()), 2), travel_ci=round(float(1.96 * d.std(ddof=1) / np.sqrt(len(d))), 2),
                  per_100m=round(100 * float(w["into"].sum()) / float(w["travel"].sum()), 1))
    print("  ", k, row)
print("   clean", int(clean["into"].sum()), int(clean["there"].sum()), round(float(clean["travel"].mean()), 2), "per 100 m", round(100 * float(clean["into"].sum()) / float(clean["travel"].sum()), 1))


def xy(track):
    return np.stack([track[..., 0], -track[..., 2]], axis=-1)

def boxes_of(stem):
    b = np.load(O / f"{stem}_boxes.npz", allow_pickle=True)
    return [(int(i), Box(b["centre"][k], b["size"][k], float(b["yaw"][k]))) for k, i in enumerate(b["start"]) if b["valid"][k]]

print("(1) walks within 0.20 m of the box's place from frame 30 on / through it")
for lead in ("1", "1.5", "2.5"):
    stem = f"steer_every15_seen30_box{lead}at30"
    bx = boxes_of(stem)
    row = []
    for other in [stem, stem + "always"] + [f"steer_every15_seen30_scan-{k}" for k in ("debris1", "debris4", "texel1", "texel2", "holes5", "vertex0", "debris16", "texel8", "holes30")]:
        t = xy(np.load(O / f"{other}.npz")["track"])
        gaps = [b.gap(t[i, 30:]).min() for i, b in bx]
        row.append(f"{other.split('_')[-1]} {sum(g <= MARGIN for g in gaps)}/{sum(g <= 0 for g in gaps)}")
    print(f"  box {lead} m ahead, {len(bx)} starts:", "; ".join(row))

def share(camera, box, floor, n=48):
    """Share of the picture's rays that meet the box (nothing in the room hides it here)."""
    c, s = math.cos(box.yaw), math.sin(box.yaw)
    turn = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    middle = np.array([box.centre[0], box.centre[1], floor + box.size[2] / 2])
    half = box.size / 2
    u = (np.arange(n) + 0.5) * SIZE / n - SIZE / 2
    uu, vv = np.meshgrid(u, u)
    rays = np.stack([uu / FOCAL, vv / FOCAL, np.ones_like(uu)], axis=-1)
    origin = (camera[:3, 3] - middle) @ turn.T
    ray = (rays @ camera[:3, :3].T) @ turn.T
    ray = np.where(np.abs(ray) < 1e-9, 1e-9, ray)
    a, b = (-half - origin) / ray, (half - origin) / ray
    enter, leave = np.minimum(a, b).max(-1), np.maximum(a, b).min(-1)
    return float(((leave > enter) & (enter > 0.05)).mean())

print("(2) the box in the picture along the walk (no hiding by the room), box 1.5 m ahead")
floors = {}
for stem in ("steer_every15_seen30_box1.5at30", "steer_every15_seen30_box1.5at30always"):
    track = np.load(O / f"{stem}.npz")["track"].astype(np.float64)
    bx = boxes_of(stem)
    by_gap = {g: [] for g in (2.0, 1.5, 1.0, 0.75, 0.5, 0.25)}
    last_seen, at_since, first_frames = [], [], []
    for i, b in bx:
        name = str(starts["scene"][i])
        if name not in floors:
            floors[name] = Scene(name).floor
        t = xy(track[i])
        gap = b.gap(t)
        entered = np.flatnonzero(gap[30:] <= 0)
        end = 30 + (entered[0] if len(entered) else len(gap) - 31)
        first = 0 if stem.endswith("always") else 30
        sh = np.array([share(camera_of(track[i, f], floors[name]), b, floors[name]) for f in range(first, end + 1)])
        at_since.append(sh[30 - first])
        if len(entered):
            seen = np.flatnonzero(sh >= 0.01)
            last_seen.append((end - (first + seen[-1])) / 15 if len(seen) else np.nan)
            first_frames.append((sh >= 0.01).mean())
        for g in by_gap:
            near = np.flatnonzero(gap[first:end + 1] <= g)
            if len(near):
                by_gap[g].append(sh[near[0]])
    print(f"  {stem.split('_')[-1]}: share of the picture at frame 30: {np.mean(at_since):.1%}; "
          + "; ".join(f"at {g} m from it {np.mean(v):.1%} (in view in {np.mean(np.array(v) >= 0.01):.0%} of {len(v)})" for g, v in by_gap.items() if v))
    ls = np.array(last_seen)
    print(f"     of the walks that enter it ({len(ls)}): last frame with the box over 1% of the picture is {np.nanmedian(ls):.2f} s before entering (median; upper quartile {np.nanpercentile(ls, 75):.2f} s, over 0.5 s in {int((ls > 0.5).sum())}), never in view {np.isnan(ls).sum()}; "
          f"in view in {np.mean(first_frames):.0%} of the frames until then")
    # height and pitch of the camera
    cams = [camera_of(track[i, 30], floors[str(starts['scene'][i])]) for i, _ in bx]
    pitch = [math.degrees(math.asin(-c[2, 2])) for c in cams]
    height = [c[2, 3] - floors[str(starts['scene'][i])] for (i, _), c in zip(bx, cams)]
    print(f"     camera at frame 30: {np.mean(height):.2f} m above the floor, looking {np.mean(pitch):.0f} degrees below level (quartiles {np.percentile(pitch, 25):.0f} to {np.percentile(pitch, 75):.0f})")

print("(3) steerv2, recorded only (a plan every 3 s): frames 30 to 45, the same poses with the box in view and without")
N = "steerv2-expect80_every45_seen30"
a, b = np.load(O / f"{N}_box1.5at30_mismatchinf_record.npz"), np.load(O / f"{N}_mismatchinf_record.npz")
per = len(a["walked"]) // len(a["start"])
wa, wb = a["walked"].reshape(len(a["start"]), per, -1), b["walked"].reshape(len(b["start"]), per, -1)
bx = boxes_of(f"{N}_box1.5at30_mismatchinf")
idx = [i for i, _ in bx]
names = {2: "mismatch (real against expected view)", 3: "real view against the view the plan was made from", 6: "free distance read off the real view, m"}
for f0, f1, label in ((29, 45, "frames 30-45 (old plan, same poses)"), (14, 29, "frames 15-29 (before the box)"), (45, 60, "frames 46-60 (next plan, made with the box seen)")):
    print("  " + label + f": frames into plan {wa[idx[0], f0, 1]:.0f}-{wa[idx[0], f1 - 1, 1]:.0f}")
    for col, name in names.items():
        x, y = wa[idx][:, f0:f1, col].mean(1), wb[idx][:, f0:f1, col].mean(1)
        print(f"     {name}: {x.mean():.3f} with, {y.mean():.3f} without; higher with in {(x > y).sum()}, equal in {(x == y).sum()}, of {len(idx)}; mean |difference| {np.abs(x - y).mean():.3f}")
# how large is the box when the mismatch is recorded, and does the mismatch follow it?
pix = np.load(O / f"{N}_box1.5at30_mismatchinf_boxes.npz")["pixels"]
valid = np.load(O / f"{N}_box1.5at30_mismatchinf_boxes.npz")["valid"]
x, y = wa[idx][:, 29:45, 2].mean(1), wb[idx][:, 29:45, 2].mean(1)
p = pix[valid] / 896**2
big = p >= np.median(p)
print(f"     starts where the box takes more than the median {np.median(p):.1%} of the picture: mismatch {x[big].mean():.3f} with, {y[big].mean():.3f} without; the others {x[~big].mean():.3f}, {y[~big].mean():.3f}; "
      f"correlation of the difference with the share {np.corrcoef(p, x - y)[0, 1]:.2f}")
