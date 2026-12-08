"""Blind baselines in Replica, step 4 (torch env, Blender, ffmpeg): chosen clips as videos, the body as a mesh in the scan.

    env/bin/python blind_render.py --out runs/blind --model EgoPriMo --starts 97 128 [--seconds 8]

Per clip one MP4, three pictures side by side: the first view (the only picture the model is given); the scan from above
and behind the start with the generated body walking in it (ceiling and upper walls cut away; the body turns red while
it is in something by the rule of blind_score.py); and what a camera on the body's head would show at that moment, drawn
by Replica's renderer from the body's own head (pitched as the first view was) -- pictures the model never gets.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from blind_score import DEEP, to_scan_track, to_scan_uem
from blind_starts import Wide
from loop import Scene, camera_of
from paths import LOCAL as L

D = L / "data"
RATE = 15
COLOUR = {"EgoPriMo": (0.92, 0.41, 0.10), "UniEgoMotion": (0.05, 0.50, 0.12), "Ours, looks again": (0.16, 0.47, 0.84), "Ours, one look": (0.16, 0.47, 0.84),
          "steerv1, every 1 s, 4 s seen": (0.16, 0.47, 0.84)}
OURS = {"Ours, looks again": "ours_loop.npz", "Ours, one look": "ours_once.npz", "steerv1, every 1 s, 4 s seen": "steer_every15_seen60.npz"}
AGAIN = ("Ours, looks again", "steerv1, every 1 s, 4 s seen")  # these walk their own camera path and are given its views
TITLE = {"steerv1, every 1 s, 4 s seen": "steerv1"}
FONT = "/usr/share/fonts/google-noto/NotoSans-Regular.ttf"
BOLD = "/usr/share/fonts/google-noto/NotoSans-Bold.ttf"


def font(size: int, bold: bool = False):
    try:
        return ImageFont.truetype(BOLD if bold else FONT, size)
    except OSError:
        return ImageFont.load_default(size)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", choices=list(COLOUR), required=True)
    parser.add_argument("--starts", type=int, nargs="+", required=True)
    parser.add_argument("--seconds", type=float, default=8.0)
    args = parser.parse_args()
    starts = np.load(args.out / "starts.npz")
    notes = {r["start"]: r for r in json.loads((args.out / "blind.json").read_text())["clips"][args.model]}
    if args.model != "UniEgoMotion":
        ego = np.load(args.out / OURS.get(args.model, "egoprimo.npz"))
        faces = ego["faces"]
    else:
        uem = np.load(args.out / "uem.npz")
        faces = uem["faces"]
        cloud = np.load(args.out / "uem_verts.npy", mmap_mode="r")
    count = int(args.seconds * RATE)
    for i in args.starts:
        name = str(starts["scene"][i])
        scene = Scene(name)
        camera = camera_of(starts["pose"][i], scene.floor)
        if args.model != "UniEgoMotion":
            skin = ego["skin"][i, ::2][:count].astype(np.float64)  # 15 per second
            rest, j4, w4 = ego["vertices"].astype(np.float64), ego["joints4"], ego["weights4"].astype(np.float64)
            verts = np.zeros((len(skin), len(rest), 3))
            for k in range(4):
                m = skin[:, j4[:, k]]  # (T, V, 3, 4)
                verts += w4[None, :, k, None] * (np.einsum("tvab,vb->tva", m[..., :3], rest) + m[..., 3])
            verts = to_scan_track(verts, scene.floor)
            joints = to_scan_track(ego["joints"][i, ::2][:count].astype(np.float64), scene.floor)
        else:
            def finer(values: np.ndarray) -> np.ndarray:  # 10 -> 15 per second, between neighbours
                at = np.arange(count) * 10 / RATE
                a = np.floor(at).astype(int).clip(0, len(values) - 1)
                b = (a + 1).clip(0, len(values) - 1)
                w = (at - a).reshape(-1, *([1] * (values.ndim - 1)))
                return values[a] * (1 - w) + values[b] * w

            verts = to_scan_uem(finer(np.asarray(cloud[i], dtype=np.float64)), camera, scene.floor)
            joints = to_scan_uem(finer(uem["joints"][i].astype(np.float64)), camera, scene.floor)
        pelvis = joints[:, 0, :2]
        depth = ndimage.distance_transform_edt(scene.blocked) * scene.cell
        cells = np.floor((pelvis - scene.origin) / scene.cell).astype(int)
        ok = (cells[:, 1] >= 0) & (cells[:, 1] < depth.shape[0]) & (cells[:, 0] >= 0) & (cells[:, 0] < depth.shape[1])
        rows, cols = cells[:, 1].clip(0, depth.shape[0] - 1), cells[:, 0].clip(0, depth.shape[1] - 1)
        inside = ~ok | (depth[rows, cols] >= DEEP) | ~scene.inside[rows, cols]
        hit = notes[i]["hit"]
        if hit:
            inside[: int(hit["time_s"] * RATE)] = False  # red from the first hit of blind_score.py on

        tag = {"Ours, looks again": "Ours-loop", "Ours, one look": "Ours-once", "steerv1, every 1 s, 4 s seen": "steerv1"}.get(args.model, args.model)
        work = args.out / "videos" / f"{tag}-{i}"
        work.mkdir(parents=True, exist_ok=True)
        f = camera[:2, 2] / np.linalg.norm(camera[:2, 2])
        centre = (pelvis.min(0) + pelvis.max(0)) / 2
        reach = max(float(np.linalg.norm(pelvis.max(0) - pelvis.min(0))), 3.0)
        far = reach * 1.05 + 2.2
        eye = [float(centre[0] - f[0] * far * 0.42), float(centre[1] - f[1] * far * 0.42), scene.floor + far * 0.91]
        np.save(work / "verts.npy", verts.astype(np.float32))
        np.save(work / "faces.npy", faces)
        np.save(work / "inside.npy", inside)
        (work / "scene.json").write_text(json.dumps({
            "mesh": str(D / "replica" / name / "mesh.ply"), "cut": scene.floor + 1.75, "size": [880, 800], "lens": 30, "gamma": 1.0,
            "keep_lo": (centre - reach - 5).tolist() + [0], "keep_hi": (centre + reach + 5).tolist() + [0],
            "eye": eye, "centre": [float(centre[0]), float(centre[1]), scene.floor + 0.6], "colour": COLOUR[args.model], "colour_in": (0.85, 0.05, 0.05)}))
        subprocess.run(["blender", "-b", "-P", str(Path(__file__).with_name("blind_blender.py")), "--", str(work)], check=True, stdout=subprocess.DEVNULL)

        # what a camera on the head would show: the head joint, looking where the hips face, pitched as at the start
        renderer = Wide(name)
        first = np.asarray(Image.fromarray(starts["picture"][i]).resize((480, 480), Image.LANCZOS))
        pitch = math.asin(float(np.clip(-camera[2, 2], -1, 1)))  # downward tilt of the first view
        views = []
        for t in range(len(verts)):
            left = joints[t, 1] - joints[t, 2]
            ahead = np.array([left[1], -left[0], 0.0])  # left x up
            ahead /= max(np.linalg.norm(ahead), 1e-6)
            look = ahead * math.cos(pitch) - np.array([0, 0, 1.0]) * math.sin(pitch)
            right = np.cross(look, [0, 0, 1.0])
            right /= np.linalg.norm(right)
            down = np.cross(look, right)
            own = np.eye(4)
            own[:3, 0], own[:3, 1], own[:3, 2], own[:3, 3] = right, down, look, joints[t, 15] + ahead * 0.10 + np.array([0, 0, 0.08])
            if args.model in AGAIN:  # its real camera: the walked head path
                own = camera_of(ego["track"][i, min(t + 1, len(ego["track"][i]) - 1)].astype(np.float64), scene.floor)
            views.append(np.asarray(Image.fromarray(renderer(own)).resize((480, 480), Image.LANCZOS)))
        renderer.close()

        (work / "page").mkdir(exist_ok=True)
        W, H, top = 1920, 960, 96
        for t in range(len(verts)):
            page = Image.new("RGB", (W, H), "white")
            draw = ImageDraw.Draw(page)
            draw.text((24, 14), TITLE.get(args.model, args.model), font=font(34, True), fill=tuple(int(c * 255) for c in COLOUR[args.model]))
            said = " and the sentence " + repr(str(starts["sentence"][i]))
            line = {"EgoPriMo": f"generates {args.seconds:g} s once, from the first view" + said, "UniEgoMotion": f"generates {args.seconds:g} s once, from the first view (no text)",
                    "Ours, looks again": "plans 5 s from the view" + said + ", walks 1 s, looks and plans again", "Ours, one look": "plans 5 s once, from the first view" + said,
                    "steerv1, every 1 s, 4 s seen": "one model for head path and body; plans 5 s from the last 4 s walked" + said + ", walks 1 s, plans again"}[args.model]
            draw.text((24, 58), line, font=font(20), fill=(70, 70, 70))
            draw.text((24, top + 6), "First view" if args.model in AGAIN else "First view: all it is given", font=font(22, True), fill=(20, 20, 20))
            page.paste(Image.fromarray(first), (24, top + 44))
            draw.text((24, top + 536), f"{t / RATE:4.1f} s", font=font(44, True), fill=(20, 20, 20))
            draw.rectangle([24, top + 600, 504, top + 610], fill=(225, 225, 225))
            draw.rectangle([24, top + 600, 24 + int(480 * t / max(len(verts) - 1, 1)), top + 610], fill=(60, 60, 60))
            if inside[t]:
                draw.text((24, top + 630), "inside something", font=font(30, True), fill=(215, 15, 15))
            scan = Image.open(work / "frames" / f"{t:04d}.png").convert("RGB")
            draw.text((528, top + 6), "The generated body in the apartment (ceiling removed)", font=font(22, True), fill=(20, 20, 20))
            page.paste(scan, (528, top + 44))
            draw.text((1428, top + 6), "What its camera shows now" if args.model in AGAIN else "What the head would see now", font=font(22, True), fill=(20, 20, 20))
            page.paste(Image.fromarray(views[t]), (1428, top + 44))
            draw.text((1428, top + 536), "given to the planner; a new plan every second" if args.model in AGAIN else "never given to the model", font=font(20), fill=(70, 70, 70))
            page.save(work / "page" / f"{t:04d}.jpg", quality=92)
        video = args.out / "videos" / f"{tag}-{i}.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(RATE), "-i", str(work / "page" / "%04d.jpg"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(video)], check=True)
        print("wrote", video, flush=True)


if __name__ == "__main__":
    main()
