#!/usr/bin/env python3
"""The walks of the motion model in the office scan, counted, and held against what the recorded person did (torch env, CPU).

    cd replica && env/bin/python ../office/score.py --out runs/office [--walk steer_every15_seen30.npz]

Reads <out>/starts.npz and <out>-forward/starts.npz (office/starts.py) and in each folder the walks of blind_steer.py.
Per set of starts, with the rules of the Replica runs (replica/prompt_score.py, blind_score.py):

    into something    the pelvis is 0.10 m or deeper in a blocked cell, or outside the scanned rooms, for 0.3 s while moving
    within 1 m        of a box of the named class, at any time; "stays": at the end (named things only)
    walked            metres, by the pelvis

and against the person, whose recorded head camera is known for the same 8 s (15 positions a second):

    end apart         metres between the model's head and the person's after 8 s (or at the last moment the recording has)
    apart on the way  the mean of that distance over the 8 s
    same way          both go 1 m or further and the directions from start to end differ by less than 45 degrees; "looked":
                      in how many of those the person went within 45 degrees of where the camera looked at the start, which
                      is what walking straight ahead would score
    as a reference    "stands still": the same measures for a head that stays at the start (so "end apart" is how far the person
                      went); and the person's own head path under the collision rule, which shows what the rule makes of a
                      real walk in this map (doors are closed in the scan and glass is missing from it)

Writes <out>/office.json and <out>/office-walks.jpg: for starts spread over the set, the map around the start with the
model's head path, the person's, and the named thing.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "replica"))
from blind_score import first_hit  # noqa: E402
from loop import Scene, camera_of  # noqa: E402
from prompt_score import measures  # noqa: E402

NAME = "TUB_2OG"


def against_person(head: np.ndarray, person: np.ndarray) -> dict[str, float]:
    """Head path (121, 2) of the model and of the person, both in the scan's frame; the person's may end early (NaN)."""
    known = np.flatnonzero(np.isfinite(person[:, 0]))
    last = int(known[-1])
    apart = np.linalg.norm(head[known] - person[known], axis=1)
    mine, theirs = head[last] - head[0], person[last] - person[known[0]]
    both = np.linalg.norm(mine) >= 1.0 and np.linalg.norm(theirs) >= 1.0
    angle = float(np.degrees(np.arccos(np.clip(mine @ theirs / max(np.linalg.norm(mine) * np.linalg.norm(theirs), 1e-9), -1, 1)))) if both else float("nan")
    return {"end": float(apart[-1]), "mean": float(apart.mean()), "angle": angle, "person_net": float(np.linalg.norm(theirs)), "model_net": float(np.linalg.norm(mine)),
            "still_end": float(np.linalg.norm(person[last] - head[0])), "still_mean": float(np.linalg.norm(person[known] - head[0], axis=1).mean())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--walk", default="steer_every15_seen30.npz")
    args = parser.parse_args()
    scene = Scene(NAME)
    depth = ndimage.distance_transform_edt(scene.blocked) * scene.cell
    scenes, depths = {NAME: scene}, {NAME: depth}
    result, kept = {}, {}
    for label, folder in (("named thing", args.out), ("walks forward", args.out.with_name(args.out.name + "-forward"))):
        if not (folder / args.walk).exists():
            print(f"\n{label}: no {args.walk} in {folder} yet")
            continue
        starts, data = np.load(folder / "starts.npz"), np.load(folder / args.walk)
        named = starts["object"] != ""
        some = {**{k: starts[k] for k in starts.files}, "object": np.where(named, starts["object"], "door")}  # a class to measure against; counted only where named
        m = measures(data, some, scenes, depths)
        head = np.stack([data["track"][:, :, 0], -data["track"][:, :, 2]], axis=-1)  # (starts, 121, 2) in the scan's frame
        versus = [against_person(head[i], starts["person"][i]) for i in range(len(head))]
        v = {k: np.array([row[k] for row in versus]) for k in versus[0]}
        person_hits = np.array([first_hit(scene, depth, np.concatenate([p[np.isfinite(p[:, 0])], np.zeros((int(np.isfinite(p[:, 0]).sum()), 1))], axis=1), 15) is not None
                                for p in starts["person"]])
        black = np.array([(p.sum(-1) == 0).mean() for p in starts["picture"]])
        # the reference "goes where the camera looks at the start": is the person's way within 45 degrees of that direction?
        looks = np.array([camera_of(pose.astype(np.float64), scene.floor)[:2, 2] for pose in starts["pose"]])
        looks /= np.linalg.norm(looks, axis=1, keepdims=True)
        went = np.array([p[np.flatnonzero(np.isfinite(p[:, 0]))[-1]] - p[np.flatnonzero(np.isfinite(p[:, 0]))[0]] for p in starts["person"]])
        ahead = np.degrees(np.arccos(np.clip((looks * went).sum(1) / np.maximum(np.linalg.norm(went, axis=1), 1e-9), -1, 1))) < 45
        behind = starts["bearing"] > 90
        moving = v["person_net"] >= 1.0
        groups = {"all": np.ones(len(head), bool), "first view up to a third black": black <= 1 / 3, "first view over a third black": black > 1 / 3}
        if label == "named thing":
            groups.update({"thing ahead": ~behind, "thing behind": behind})
        else:
            groups.update({"starts that also have a named thing": named})
        rows = {}
        for group, keep in groups.items():
            both = keep & np.isfinite(v["angle"])
            rows[group] = {"starts": int(keep.sum()), "into_something": int(m["into"][keep].sum()), "walked_m": round(float(m["travel"][keep].mean()), 2),
                           "stands_at_the_end": int(m["stops"][keep].sum()),
                           "end_apart_m_median": round(float(np.median(v["end"][keep])), 2), "apart_on_the_way_m_median": round(float(np.median(v["mean"][keep])), 2),
                           "standing_still_end_apart_m_median": round(float(np.median(v["still_end"][keep])), 2),
                           "standing_still_apart_on_the_way_m_median": round(float(np.median(v["still_mean"][keep])), 2),
                           "nearer_than_standing_still": int((v["end"][keep] < v["still_end"][keep]).sum()),
                           "both_go_1m": int(both.sum()), "same_way": int((v["angle"][both] < 45).sum()), "opposite_way": int((v["angle"][both] > 135).sum()),
                           "person_goes_where_the_camera_looked": int(ahead[both].sum()),
                           "person_walked_m_median": round(float(np.median(starts["walks"][keep])), 2), "person_by_the_collision_rule": int(person_hits[keep].sum())}
            if label == "named thing":
                rows[group].update({"within_1m": int(m["there"][keep].sum()), "stays_within_1m": int(m["stays"][keep].sum()), "turns_round_3s": int(m["round"][keep].sum())})
        result[label] = {"sentence": str(starts["sentence"][0]), "file": str(folder / args.walk), **rows}
        kept[label] = (starts, data, head, m, v)
        print(f"\n{label}: \"{starts['sentence'][0]}\" ({len(head)} starts)")
        print(f"{'':34s}{'starts':>7}{'into':>6}{'1 m':>5}{'stays':>6}{'walked':>8}{'stands':>7}{'end apart':>11}{'(still)':>9}{'nearer':>8}{'same way':>10}{'opposite':>9}{'person, rule':>14}{'looked':>10}")
        for group, r in rows.items():
            print(f"{group:34s}{r['starts']:>7}{r['into_something']:>6}{str(r.get('within_1m', '')):>5}{str(r.get('stays_within_1m', '')):>6}{r['walked_m']:>7.2f}m{r['stands_at_the_end']:>7}"
                  f"{r['end_apart_m_median']:>10.2f}m{r['standing_still_end_apart_m_median']:>8.2f}m{r['nearer_than_standing_still']:>8}"
                  f"{r['same_way']:>6} /{r['both_go_1m']:>3}{r['opposite_way']:>9}{r['person_by_the_collision_rule']:>14}{r['person_goes_where_the_camera_looked']:>10}")
    (args.out / "office.json").write_text(json.dumps(result, indent=1))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    starts, data, head, m, v = kept["named thing"]
    picture = np.full(scene.blocked.shape + (3,), 255, np.uint8)
    picture[scene.walkable] = (226, 238, 226)
    picture[scene.blocked] = (60, 60, 60)
    extent = [scene.origin[0], scene.origin[0] + scene.blocked.shape[1] * scene.cell, scene.origin[1], scene.origin[1] + scene.blocked.shape[0] * scene.cell]
    shown = np.linspace(0, len(head) - 1, 12).astype(int)
    figure, axes = plt.subplots(2, 6, figsize=(18, 6.4), dpi=110)
    for axis, i in zip(axes.ravel(), shown):
        axis.imshow(picture, origin="lower", extent=extent, interpolation="nearest")
        for centre, size in zip(scene.centres[scene.names == str(starts["object"][i])], scene.sizes[scene.names == str(starts["object"][i])]):
            axis.add_patch(plt.Rectangle(centre[:2] - size[:2] / 2, size[0], size[1], fill=False, edgecolor="#1a9641", linewidth=2))
        person = starts["person"][i]
        axis.plot(person[:, 0], person[:, 1], color="#e08214", linewidth=2.2, label="the person")
        axis.plot(head[i, :, 0], head[i, :, 1], color="#2166ac", linewidth=2.2, label="the model")
        axis.plot(*head[i, 0], "o", color="black", markersize=5)
        axis.set_xlim(head[i, 0, 0] - 5, head[i, 0, 0] + 5)
        axis.set_ylim(head[i, 0, 1] - 5, head[i, 0, 1] + 5)
        axis.set_xticks([]); axis.set_yticks([])
        note = ("into something" if m["into"][i] else "") + (", " if m["into"][i] and m["there"][i] else "") + ("arrives" if m["there"][i] else "")
        axis.set_title(f"\"{str(starts['sentence'][i])[2:-1]}\"\n{note}", fontsize=10)
    axes[0, 0].legend(loc="lower left", fontsize=8)
    figure.tight_layout(h_pad=2.4)
    figure.savefig(args.out / "office-walks.jpg", pil_kwargs={"quality": 88})
    print(f"\nwrote {args.out}/office.json and office-walks.jpg")


if __name__ == "__main__":
    main()
