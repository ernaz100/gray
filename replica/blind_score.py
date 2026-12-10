"""Blind baselines in Replica, step 3 (torch env, CPU): where the generated bodies go into something, and whether the first view showed it.

    env/bin/python blind_score.py --out runs/blind

Both bodies are put into the scan (x, y, z up). A body is "in something" while its pelvis is 10 cm or deeper inside a
blocked cell (scene geometry 0.3 to 1.5 m above the floor, the rule of export_scenes.py) or outside the rooms, for 0.3 s
or longer, and it moves. For the first such moment: was that place in the first picture? "out of view": more than half the
field of view to the side. "hidden": inside the picture's angle, but something else stands in the line of sight more than
0.4 m before it. "in view": the picture showed it.

Writes blind.json (per model the counts and per start the first hit) and sheet-<model>.jpg (maps of the clearest cases).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from loop import VIEW, Scene, camera_of

DEEP, HOLD, MOVING = 0.10, 0.3, 0.3


def to_scan_uem(joints: np.ndarray, camera: np.ndarray, floor: float) -> np.ndarray:
    """Its canonical frame (z up, floor 0, first camera over the origin looking along -y) -> the scan."""
    f = camera[:2, 2] / np.linalg.norm(camera[:2, 2])
    turn = np.array([[-f[1], -f[0]], [f[0], -f[1]]])  # takes (0, -1) to f
    out = joints.copy()
    out[..., :2] = joints[..., :2] @ turn.T + camera[:2, 3]
    out[..., 2] = joints[..., 2] + floor
    return out


def to_scan_track(joints: np.ndarray, floor: float) -> np.ndarray:
    return np.stack([joints[..., 0], -joints[..., 2], joints[..., 1] + floor], axis=-1)


def first_hit(scene: Scene, depth: np.ndarray, pelvis: np.ndarray, fps: int) -> dict | None:
    cells = np.floor((pelvis[:, :2] - scene.origin) / scene.cell).astype(int)
    ok = (cells[:, 1] >= 0) & (cells[:, 1] < depth.shape[0]) & (cells[:, 0] >= 0) & (cells[:, 0] < depth.shape[1])
    rows, cols = cells[:, 1].clip(0, depth.shape[0] - 1), cells[:, 0].clip(0, depth.shape[1] - 1)
    inside = ~ok | (depth[rows, cols] >= DEEP) | ~scene.inside[rows, cols]
    speed = np.linalg.norm(np.gradient(pelvis[:, :2], axis=0), axis=1) * fps
    need = max(int(round(HOLD * fps)), 1)
    run = 0
    for t, flag in enumerate(inside):
        run = run + 1 if flag else 0
        if run >= need and speed[max(t - need, 0) : t + 1].mean() > MOVING:
            start = t - need + 1
            stays = int(inside[start:].sum())
            return {"frame": int(start), "time_s": round(start / fps, 2), "at": pelvis[start, :2].round(3).tolist(), "inside_s": round(stays / fps, 2),
                    "deepest_m": round(float(depth[rows[start:], cols[start:]].max()), 2)}
    return None


def seen(scene: Scene, camera: np.ndarray, at: np.ndarray) -> tuple[str, float]:
    eye, f = camera[:2, 3], camera[:2, 2] / np.linalg.norm(camera[:2, 2])
    to = at - eye
    far = float(np.linalg.norm(to))
    angle = math.degrees(math.acos(float(np.clip(to @ f / max(far, 1e-6), -1, 1))))
    if angle > VIEW / 2:
        return "out of view", angle
    for step in np.arange(0.2, far - 0.4, scene.cell / 2):
        if scene.at(scene.blocked, eye + to / far * step, outside=True):
            return "hidden", angle
    return "in view", angle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    starts = np.load(args.out / "starts.npz")
    ego, uem = np.load(args.out / "egoprimo.npz"), np.load(args.out / "uem.npz")
    scenes: dict[str, Scene] = {}
    depths: dict[str, np.ndarray] = {}
    ours = {label: np.load(args.out / file) for label, file in (("Ours, one look", "ours_once.npz"), ("Ours, looks again", "ours_loop.npz"),
                                                                 ("Ours V-JEPA, one look", "ours_once_v8.npz"), ("Ours V-JEPA, looks again", "ours_loop_v8.npz"),
                                                                 ("steerv1, one look", "steer_once.npz"), ("steerv1, looks again every 4 s", "steer_every60.npz"),
                                                                 ("steerv1, looks again every 3 s", "steer_every45.npz"), ("steerv1, looks again every 2 s", "steer_every30.npz"),
                                                                 ("steerv1, looks again every 1 s", "steer_every15.npz"), ("steerv1, looks again every frame", "steer_every1.npz"),
                                                                 ("steerv1, every frame, 1 s seen", "steer_every1_seen15.npz"), ("steerv1, every frame, 2 s seen", "steer_every1_seen30.npz"),
                                                                 ("steerv1, every frame, 5 frames seen", "steer_every1_seen5.npz"), ("steerv1, every 1 s, 2 s seen", "steer_every15_seen30.npz"),
                                                                 ("steerv1, every 1 s, 4 s seen", "steer_every15_seen60.npz"),
                                                                 ("steerv1, every 1 s, 4 s seen, body handed over", "steer_every15_seen60_handover.npz"),
                                                                 ("steerv1-fixed, one look", "steerv1-fixed_once.npz"), ("steerv1-fixed, looks again every 1 s", "steerv1-fixed_every15.npz"),
                                                                 ("steerv1-fixed, every 1 s, 2 s seen", "steerv1-fixed_every15_seen30.npz"),
                                                                 ("steerv1-fixed, every 1 s, 4 s seen", "steerv1-fixed_every15_seen60.npz"),
                                                                 ("steerv2, one look", "steerv2_once.npz"), ("steerv2, looks again every 1 s", "steerv2_every15.npz"),
                                                                 ("steerv2, every 1 s, 2 s seen", "steerv2_every15_seen30.npz"), ("steerv2, every 1 s, 4 s seen", "steerv2_every15_seen60.npz")) if (args.out / file).exists()}
    for file in sorted(args.out.glob("egoprimo_fore*.npz")):  # EgoPriMo's forecasting task, looking again (blind_egoprimo_fore.py)
        if not file.stem.endswith("_plans"):
            ours["EgoPriMo, forecasting, " + file.stem.split("_fore")[1].replace("_", ", ")] = np.load(file)
    for file in sorted(args.out.glob("steerv2-*_*.npz")):  # later runs of steerv2: every file, named by itself
        if not file.stem.endswith(("_record", "_plans")):
            ours[file.stem.replace("_", ", ")] = np.load(file)
    again = {"UniEgoMotion, forecasting, " + f.stem.split("_fore")[1]: np.load(f) for f in sorted(args.out.glob("uem_fore*.npz")) if not f.stem.endswith("_plans")}  # blind_uem_fore.py
    there = {}  # per model: clips whose pelvis comes within 1 m of the named object, in the first 5 s and at any time
    result = {k: [] for k in ("EgoPriMo", "UniEgoMotion", *again, *ours)}
    paths = {k: [] for k in result}
    short = {k: 0 for k in result}  # clips that go into something within the first 5 s
    short_unseen = {k: 0 for k in result}
    for i, name in enumerate(starts["scene"]):
        name = str(name)
        if name not in scenes:
            scenes[name] = Scene(name)
            depths[name] = ndimage.distance_transform_edt(scenes[name].blocked) * scenes[name].cell
        scene = scenes[name]
        camera = camera_of(starts["pose"][i], scene.floor)
        bodies = [("EgoPriMo", to_scan_track(ego["joints"][i], scene.floor), 30), ("UniEgoMotion", to_scan_uem(uem["joints"][i], camera, scene.floor), 10)]
        bodies += [(label, to_scan_uem(data["joints"][i], camera, scene.floor), 10) for label, data in again.items() if i < len(data["joints"])]
        bodies += [(label, to_scan_track(data["joints"][i], scene.floor), 30) for label, data in ours.items() if i < len(data["joints"])]
        for model, joints, fps in bodies:
            pelvis = joints[:, 0]
            hit = first_hit(scene, depths[name], pelvis, fps)
            row = {"start": i, "scene": name, "sentence": str(starts["sentence"][i]), "travel_m": round(float(np.linalg.norm(np.diff(pelvis[:, :2], axis=0), axis=1).sum()), 2), "hit": hit}
            if hit:
                kind, angle = seen(scene, camera, np.array(hit["at"]))
                move = pelvis[min(hit["frame"], len(pelvis) - 1), :2] - pelvis[max(hit["frame"] - fps // 2, 0), :2]
                f = camera[:2, 2] / np.linalg.norm(camera[:2, 2])
                turned = math.degrees(math.acos(float(np.clip(move @ f / max(np.linalg.norm(move), 1e-6), -1, 1))))
                row["hit"].update({"first_view": kind, "bearing_deg": round(angle, 1), "turned_deg": round(turned, 1)})
                early = first_hit(scene, depths[name], pelvis[: 5 * fps], fps)
                if early:
                    short[model] += 1
                    short_unseen[model] += seen(scene, camera, np.array(early["at"]))[0] != "in view"
            near = scene.to_object(pelvis[:, :2], str(starts["object"][i])) <= 1.0
            row["there_5s"], row["there"] = bool(near[: 5 * fps].any()), bool(near.any())
            row["travel_5s_m"] = round(float(np.linalg.norm(np.diff(pelvis[: 5 * fps, :2], axis=0), axis=1).sum()), 2)
            result[model].append(row)
            paths[model].append(pelvis[:, :2])
    summary = {}
    for model, rows in result.items():
        hits = [r for r in rows if r["hit"]]
        kinds = {k: sum(r["hit"]["first_view"] == k for r in hits) for k in ("in view", "hidden", "out of view")}
        summary[model] = {"clips": len(rows), "seconds": 5 if "one look" in model else 8, "there": sum(r["there"] for r in rows), "there_5s": sum(r["there_5s"] for r in rows), "go_into_something": len(hits), **kinds, "travel_m_mean": round(float(np.mean([r["travel_m"] for r in rows])), 2),
                          "first_5s": {"go_into_something": short[model], "not_shown": short_unseen[model], "travel_m_mean": round(float(np.mean([r["travel_5s_m"] for r in rows])), 2)}}
        print(model, summary[model])
    (args.out / "blind.json").write_text(json.dumps({"rule": {"deep_m": DEEP, "hold_s": HOLD, "moving_m_s": MOVING}, "summary": summary, "clips": result}, indent=1))

    # the clearest cases: not shown by the first view, after 1.5 s or later, and a long way in
    for model, rows in result.items():
        picks = [r for r in rows if r["hit"] and r["hit"]["first_view"] != "in view" and r["hit"]["time_s"] >= 1.5]
        picks.sort(key=lambda r: -(r["hit"]["inside_s"] + r["hit"]["deepest_m"] * 3))
        tiles = []
        for r in picks[:12]:
            scene = scenes[r["scene"]]
            camera = camera_of(starts["pose"][r["start"]], scene.floor)
            base = np.full(scene.blocked.shape + (3,), 255, np.uint8)
            base[scene.walkable] = (225, 240, 225)
            base[scene.blocked] = (90, 90, 90)
            path = paths[model][r["start"]]
            centre = (path.min(0) + path.max(0)) / 2
            half = max(float((path.max(0) - path.min(0)).max()) / 2 + 1.5, 2.5)
            lo = np.floor((centre - half - scene.origin) / scene.cell).astype(int)
            hi = np.floor((centre + half - scene.origin) / scene.cell).astype(int)
            pad = np.pad(base, ((400, 400), (400, 400), (0, 0)), constant_values=255)
            crop = pad[lo[1] + 400 : hi[1] + 400, lo[0] + 400 : hi[0] + 400][::-1]
            tile = Image.fromarray(crop).resize((420, 420), Image.NEAREST)
            draw = ImageDraw.Draw(tile)
            scale = 420 / (2 * half)

            def page(p):
                return (float((p[0] - (centre[0] - half)) * scale), float(420 - (p[1] - (centre[1] - half)) * scale))

            eye, f = camera[:2, 3], camera[:2, 2] / np.linalg.norm(camera[:2, 2])
            for side in (-1, 1):
                a = math.radians(side * VIEW / 2)
                edge = np.array([f[0] * math.cos(a) - f[1] * math.sin(a), f[0] * math.sin(a) + f[1] * math.cos(a)])
                draw.line([page(eye), page(eye + edge * 6)], fill=(220, 140, 30), width=2)
            cut = r["hit"]["frame"]
            draw.line([page(p) for p in path[: cut + 1]], fill=(40, 100, 220), width=3)
            draw.line([page(p) for p in path[cut:]], fill=(210, 50, 50), width=3)
            x, y = page(eye)
            draw.ellipse([x - 5, y - 5, x + 5, y + 5], fill=(0, 0, 0))
            draw.text((6, 4), f"#{r['start']} {r['scene']}  {r['hit']['time_s']} s  {r['hit']['first_view']}  in {r['hit']['inside_s']} s  turned {r['hit']['turned_deg']:.0f}", fill=(0, 0, 0))
            view = Image.fromarray(starts["picture"][r["start"]]).resize((420, 420))
            both = Image.new("RGB", (840, 420))
            both.paste(view, (0, 0))
            both.paste(tile, (420, 0))
            tiles.append(both)
        if tiles:
            sheet = Image.new("RGB", (840 * 2, 420 * math.ceil(len(tiles) / 2)), "white")
            for k, tile in enumerate(tiles):
                sheet.paste(tile, ((k % 2) * 840, (k // 2) * 420))
            sheet.save(args.out / f"sheet-{model}.jpg", quality=85)
        print(model, "picks:", [(r["start"], r["hit"]["time_s"], r["hit"]["first_view"], r["hit"]["inside_s"]) for r in picks[:12]])


if __name__ == "__main__":
    main()
