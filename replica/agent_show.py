"""Walks whose sentence was chosen along the way, seen from above with the views the chooser was shown (torch env, CPU).

    env/bin/python agent_show.py --walk runs/agent/steer_every15_seen30_oracle30.npz [--starts 5 17 ...] [--count 8]

Per start one row: the map with the walk, coloured by the sentence in force (walks towards: blue; left: green; right:
orange; turns around: purple; stops: red), the same start walked with the one fixed sentence in grey (--base), the object's
boxes, and the views at each choice with the sentence said. Without --starts: starts with the object behind the walker where
this walk arrives within 1 m and the base does not, then such starts where neither arrives. Writes <walk>_sheet.jpg.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from blind_score import to_scan_track
from loop import Scene
from paths import WORK

COLOUR = {"towards": (40, 100, 220), "left": (40, 160, 70), "right": (230, 140, 30), "around": (150, 60, 190), "stop": (210, 50, 50)}
SIDE, THUMB = 420, 140


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--walk", type=Path, required=True)
    parser.add_argument("--base", type=Path, default=WORK / "runs/blind/steer_every15_seen30.npz")
    parser.add_argument("--starts", type=int, nargs="*", default=None)
    parser.add_argument("--count", type=int, default=8)
    args = parser.parse_args()
    starts = np.load(args.base.parent / "starts.npz")
    walk, base = np.load(args.walk), np.load(args.base)
    log = args.walk.with_name(args.walk.stem + "_log")
    scenes = {}

    def nearest(data, i: int) -> float:
        scene = scenes.setdefault(str(starts["scene"][i]), Scene(str(starts["scene"][i])))
        return float(scene.to_object(to_scan_track(data["joints"][i], scene.floor)[:, 0, :2], str(starts["object"][i])).min())

    picks = args.starts
    if picks is None:
        behind = [i for i in range(len(starts["scene"])) if starts["bearing"][i] > 90]
        got = [(i, nearest(walk, i) <= 1.0, nearest(base, i) <= 1.0) for i in behind]
        picks = ([i for i, ours, theirs in got if ours and not theirs] + [i for i, ours, theirs in got if not ours and not theirs])[: args.count]
    rows = []
    for i in picks:
        name, kind = str(starts["scene"][i]), str(starts["object"][i])
        scene = scenes.setdefault(name, Scene(name))
        record = json.loads((log / f"{i:03d}" / "walk.json").read_text())
        track = np.stack([walk["track"][i][:, 0], -walk["track"][i][:, 2]], axis=-1)  # the head, the scan's (x, y)
        other = np.stack([base["track"][i][:, 0], -base["track"][i][:, 2]], axis=-1)
        boxes = []
        for centre, size, turn in zip(scene.centres[scene.names == kind], scene.sizes[scene.names == kind], scene.turns[scene.names == kind]):
            a = 2 * math.atan2(turn[2], turn[3])
            corners = [(centre[0] + sx * size[0] / 2, centre[1] + sy * size[1] / 2) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            boxes.append([np.array([math.cos(a) * x - math.sin(a) * y, math.sin(a) * x + math.cos(a) * y]) for x, y in corners])
        points = np.concatenate([track, other, np.array(min(boxes, key=lambda b: np.linalg.norm(np.mean(b, 0) - track[0])))])
        centre = (points.min(0) + points.max(0)) / 2
        half = max(float((points.max(0) - points.min(0)).max()) / 2 + 0.8, 2.5)
        picture = np.full(scene.blocked.shape + (3,), 255, np.uint8)
        picture[scene.walkable] = (225, 240, 225)
        picture[scene.blocked] = (90, 90, 90)
        lo, hi = np.floor((centre - half - scene.origin) / scene.cell).astype(int), np.floor((centre + half - scene.origin) / scene.cell).astype(int)
        pad = np.pad(picture, ((600, 600), (600, 600), (0, 0)), constant_values=255)
        tile = Image.fromarray(pad[lo[1] + 600 : hi[1] + 600, lo[0] + 600 : hi[0] + 600][::-1]).resize((SIDE, SIDE), Image.NEAREST)
        draw, scale = ImageDraw.Draw(tile), SIDE / (2 * half)
        page = lambda p: (float((p[0] - (centre[0] - half)) * scale), float(SIDE - (p[1] - (centre[1] - half)) * scale))  # noqa: E731
        for box in boxes:
            draw.polygon([page(p) for p in box], outline=(200, 30, 30))
        draw.line([page(p) for p in other], fill=(150, 150, 150), width=2)
        choices = record["choices"]
        for c, after in zip(choices, choices[1:] + [{"frame": len(track) - 1}]):
            draw.line([page(p) for p in track[c["frame"] : after["frame"] + 1]], fill=COLOUR[c["kind"]], width=3)
            x, y = page(track[c["frame"]])
            draw.ellipse([x - 4, y - 4, x + 4, y + 4], fill=COLOUR[c["kind"]], outline=(0, 0, 0))
        x, y = page(track[0])
        draw.ellipse([x - 6, y - 6, x + 6, y + 6], outline=(0, 0, 0), width=2)
        draw.text((6, 4), f"#{i} {name}: {kind}, {float(starts['bearing'][i]):.0f} deg off at the start; nearest {nearest(walk, i):.1f} m (fixed sentence: {nearest(base, i):.1f} m)", fill=(0, 0, 0))
        row = Image.new("RGB", (SIDE + THUMB * len(choices), SIDE), "white")
        row.paste(tile, (0, 0))
        for k, c in enumerate(choices):
            view = Image.open(log / f"{i:03d}" / f"view_{c['frame']:03d}.jpg").resize((THUMB, THUMB))
            row.paste(view, (SIDE + k * THUMB, 0))
            text = ImageDraw.Draw(row)
            text.rectangle([SIDE + k * THUMB, THUMB, SIDE + (k + 1) * THUMB - 1, THUMB + 46], fill=COLOUR[c["kind"]])
            text.text((SIDE + k * THUMB + 4, THUMB + 3), f"{c['seconds']:g} s: {c['kind']}", fill=(255, 255, 255))
            if "bearing_deg" in c:
                text.text((SIDE + k * THUMB + 4, THUMB + 17), f"way {c['bearing_deg']:+.0f} deg", fill=(255, 255, 255))
                text.text((SIDE + k * THUMB + 4, THUMB + 31), f"object {c['to_object_m']:.1f} m", fill=(255, 255, 255))
        rows.append(row)
    sheet = Image.new("RGB", (max(r.width for r in rows), SIDE * len(rows)), "white")
    for k, row in enumerate(rows):
        sheet.paste(row, (0, k * SIDE))
    out = args.walk.with_name(args.walk.stem + "_sheet.jpg")
    sheet.save(out, quality=85)
    print(f"wrote {out}: starts {picks}")


if __name__ == "__main__":
    main()
