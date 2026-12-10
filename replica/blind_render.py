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
from blind_starts import SIZE, Wide
from loop import VIEW, Scene, camera_of
from paths import LOCAL as L

D = L / "data"
RATE = 15
COLOUR = {"EgoPriMo": (0.92, 0.41, 0.10), "UniEgoMotion": (0.05, 0.50, 0.12), "Ours, looks again": (0.16, 0.47, 0.84), "Ours, one look": (0.16, 0.47, 0.84),
          "steerv1, every 1 s, 4 s seen": (0.16, 0.47, 0.84), "steerv1, every 1 s, 4 s seen, body handed over": (0.16, 0.47, 0.84), "steerv1, one look": (0.16, 0.47, 0.84)}
OURS = {"Ours, looks again": "ours_loop.npz", "Ours, one look": "ours_once.npz", "steerv1, every 1 s, 4 s seen": "steer_every15_seen60.npz",
        "steerv1, every 1 s, 4 s seen, body handed over": "steer_every15_seen60_handover.npz", "steerv1, one look": "steer_once.npz"}
AGAIN = ("Ours, looks again", "steerv1, every 1 s, 4 s seen", "steerv1, every 1 s, 4 s seen, body handed over")  # these walk their own camera path and are given its views
PLANS = {"steerv1, every 1 s, 4 s seen": "steer_every15_seen60_plans.npz", "steerv1, every 1 s, 4 s seen, body handed over": "steer_every15_seen60_plans.npz"}  # every plan's head path (blind_steer.py --plans): drawn on the floor
ONCE = ("EgoPriMo", "UniEgoMotion", "steerv1, one look")  # generation: everything from the first view, in one go
PLAN, WALKED = (255, 176, 0), (255, 255, 255)
FONT = "/usr/share/fonts/google-noto/NotoSans-Regular.ttf"
BOLD = "/usr/share/fonts/google-noto/NotoSans-Bold.ttf"


def font(size: int, bold: bool = False):
    try:
        return ImageFont.truetype(BOLD if bold else FONT, size)
    except OSError:
        return ImageFont.load_default(size)


def from_above(spec: dict) -> np.ndarray:
    """The camera of blind_blender.py as world-from-camera (right, down, forward), and its focal length in pixels."""
    eye, centre = np.array(spec["eye"]), np.array(spec["centre"])
    look = (centre - eye) / np.linalg.norm(centre - eye)
    right = np.cross(look, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    camera = np.eye(4)
    camera[:3, 0], camera[:3, 1], camera[:3, 2], camera[:3, 3] = right, np.cross(look, right), look, eye
    return camera, spec["lens"] / 36 * spec["size"][0]


def path_on(picture: Image.Image, points: np.ndarray, camera: np.ndarray, focal: float, colour: tuple, width: int, end: bool = False, faded: float = 1.0) -> None:
    """Draw a path (N, 3) in the scan's frame into a picture taken by ``camera`` (world-from-camera; right, down, forward)."""
    if len(points) < 2:
        return
    if faded < 1.0:  # drawn apart and laid over, part see-through, without the dark edge
        layer = Image.new("RGB", picture.size)
        mask = Image.new("L", picture.size, 0)
        path_on(layer, points, camera, focal, colour, width)
        path_on(mask, points, camera, focal, int(255 * faded), width)
        picture.paste(layer, (0, 0), mask.point(lambda v: min(v, int(255 * faded))))
        return
    local = (points - camera[:3, 3]) @ camera[:3, :3]
    near, (w, h) = 0.2, picture.size
    draw = ImageDraw.Draw(picture)
    pixel = lambda q: (w / 2 + focal * q[0] / q[2], h / 2 + focal * q[1] / q[2])  # noqa: E731
    runs, run = [], []
    for a, b in zip(local[:-1], local[1:]):
        if a[2] < near and b[2] < near:
            runs, run = runs + [run], []
            continue
        if a[2] < near:
            a = a + (b - a) * (near - a[2]) / (b[2] - a[2])
        if b[2] < near:
            b = a + (b - a) * (near - a[2]) / (b[2] - a[2])
        run = (run or [pixel(a)]) + [pixel(b)]
    for run in runs + [run]:
        if len(run) > 1:
            for shade, wide in (((20, 20, 20) if isinstance(colour, tuple) else colour, width + max(width // 2, 2)), (colour, width)):
                draw.line(run, fill=shade, width=wide, joint="curve")
                for x, y in (run[0], run[-1]):
                    draw.ellipse([x - wide / 2, y - wide / 2, x + wide / 2, y + wide / 2], fill=shade)
    if end and local[-1][2] > near:
        x, y = pixel(local[-1])
        r = width * 1.6
        draw.ellipse([x - r, y - r, x + r, y + r], fill=colour, outline=(20, 20, 20), width=max(width // 3, 2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--starts", type=int, nargs="+", required=True)
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--keep", action="store_true", help="use the pictures from above that an earlier call drew (only the page changed)")
    args = parser.parse_args()
    starts = np.load(args.out / "starts.npz")
    notes = {r["start"]: r for r in json.loads((args.out / "blind.json").read_text())["clips"][args.model]}
    is_uem = args.model.startswith("UniEgoMotion")
    fore = ", forecasting, " in args.model  # the baselines looking again (blind_egoprimo_fore.py, blind_uem_fore.py): "EgoPriMo, forecasting, 30", "UniEgoMotion, forecasting, 20"
    stem = ("uem_fore" if is_uem else "egoprimo_fore") + args.model.split(", forecasting, ")[1].replace(", ", "_") if fore else None
    again = args.model in AGAIN or fore
    COLOUR[args.model] = COLOUR[args.model.split(",")[0]] if fore else COLOUR[args.model]
    if not is_uem:
        ego = np.load(args.out / (stem + ".npz" if fore else OURS.get(args.model, "egoprimo.npz")))
        faces = ego["faces"]
    else:
        uem = np.load(args.out / (stem + ".npz" if fore else "uem.npz"))
        faces = uem["faces"]
        cloud = np.load(args.out / (stem + "_verts.npy" if fore else "uem_verts.npy"), mmap_mode="r")
    count = int(args.seconds * RATE)
    plans = np.load(args.out / (stem + "_plans.npz" if fore else PLANS[args.model])) if args.model in PLANS or fore else None
    for i in args.starts:
        name = str(starts["scene"][i])
        scene = Scene(name)
        camera = camera_of(starts["pose"][i], scene.floor)
        if not is_uem:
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

        tag = {"Ours, looks again": "Ours-loop", "Ours, one look": "Ours-once", "steerv1, every 1 s, 4 s seen": "steerv1", "steerv1, every 1 s, 4 s seen, body handed over": "steerv1-handover"}.get(args.model, args.model.replace(", forecasting, ", "-fore").replace(", ", "-"))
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
        spec = {
            "mesh": str(D / "replica" / name / "mesh.ply"), "cut": scene.floor + 1.75, "size": [880, 800], "lens": 30, "gamma": 1.0,
            "keep_lo": (centre - reach - 5).tolist() + [0], "keep_hi": (centre + reach + 5).tolist() + [0],
            "eye": eye, "centre": [float(centre[0]), float(centre[1]), scene.floor + 0.6], "colour": COLOUR[args.model], "colour_in": (0.85, 0.05, 0.05)}
        (work / "scene.json").write_text(json.dumps(spec))
        if not (args.keep and len(list((work / "frames").glob("*.png"))) == len(verts)):
            subprocess.run(["blender", "-b", "-P", str(Path(__file__).with_name("blind_blender.py")), "--", str(work)], check=True, stdout=subprocess.DEVNULL)

        # what a camera on the head would show: the head joint, looking where the hips face, pitched as at the start
        renderer = Wide(name)
        first = np.asarray(Image.fromarray(starts["picture"][i]).resize((480, 480), Image.LANCZOS))
        pitch = math.asin(float(np.clip(-camera[2, 2], -1, 1)))  # downward tilt of the first view
        on_floor = lambda poses: np.stack([poses[:, 0], -poses[:, 2], np.full(len(poses), scene.floor + 0.03)], axis=-1)  # noqa: E731
        paths = None  # per frame: the path walked so far and what is left of the plan in force, both on the floor
        if plans is not None:
            row = int(np.flatnonzero(plans["start"] == i)[0])
            made_at, plan, track = plans["made_at"][row], plans["plans"][row].astype(np.float64), plans["track"][row].astype(np.float64)
            paths = []
            for t in range(len(verts)):  # the picture of frame t is taken at track[t + 1]; plan p's step j is track[made_at[p] + 1 + j]
                p = int(np.flatnonzero(made_at <= t)[-1])
                ahead_of = plan[p][t - made_at[p] :]
                ahead_of = ahead_of[~np.isnan(ahead_of[:, 0])]
                older = [on_floor(np.concatenate([track[made_at[q] : made_at[q] + 1], plan[q][~np.isnan(plan[q][:, 0])]])) for q in range(p)]
                paths.append((on_floor(track[: t + 2]), on_floor(np.concatenate([track[t + 1 : t + 2], ahead_of[1:]])), older))
        elif args.model in ONCE:  # generated once: the head joint's whole path is the one plan
            head = np.stack([joints[:, 15, 0], joints[:, 15, 1], np.full(len(joints), scene.floor + 0.03)], axis=-1)
            paths = [(head[: t + 1], head[t:], []) for t in range(len(verts))]
        focal_own = SIZE / 2 / math.tan(math.radians(VIEW) / 2)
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
            if again:  # its real camera: the walked head path
                walked_track = plans["track"][row] if fore else ego["track"][i]  # the forecasting runs: at 15 per second in their plans file
                own = camera_of(walked_track[min(t + 1, len(walked_track) - 1)].astype(np.float64), scene.floor)
            view = Image.fromarray(renderer(own))
            if paths:
                for old in paths[t][2]:
                    path_on(view, old, own, focal_own, PLAN, 8, faded=0.4)
                path_on(view, paths[t][1], own, focal_own, PLAN, 12, end=True)
            views.append(np.asarray(view.resize((480, 480), Image.LANCZOS)))
        renderer.close()

        (work / "page").mkdir(exist_ok=True)
        W, H, top = 1920, 900, 84
        above, focal_above = from_above(spec)
        sentence = str(starts["sentence"][i])
        for t in range(len(verts)):
            page = Image.new("RGB", (W, H), "white")
            draw = ImageDraw.Draw(page)
            if args.model in PLANS or args.model in ONCE or fore:  # only the sentence
                draw.text((24, 20), "\u201c" + sentence + "\u201d", font=font(36, True), fill=(20, 20, 20))
                if is_uem:
                    draw.text((24 + draw.textlength("\u201c" + sentence + "\u201d", font=font(36, True)) + 20, 34), "(this model takes no text)", font=font(20), fill=(110, 110, 110))
            else:
                draw.text((24, 6), TITLE.get(args.model, args.model), font=font(30, True), fill=tuple(int(c * 255) for c in COLOUR[args.model]))
                said = " and the sentence " + repr(sentence)
                line = {"EgoPriMo": f"generates {args.seconds:g} s once, from the first view" + said, "UniEgoMotion": f"generates {args.seconds:g} s once, from the first view (no text)",
                        "Ours, looks again": "plans 5 s from the view" + said + ", walks 1 s, looks and plans again", "Ours, one look": "plans 5 s once, from the first view" + said}[args.model]
                draw.text((24, 48), line, font=font(20), fill=(70, 70, 70))
            draw.text((24, top + 6), "First view" if again else "First view: all it is given", font=font(22, True), fill=(20, 20, 20))
            page.paste(Image.fromarray(first), (24, top + 44))
            draw.text((24, top + 536), f"{t / RATE:4.1f} s", font=font(44, True), fill=(20, 20, 20))
            draw.rectangle([24, top + 600, 504, top + 610], fill=(225, 225, 225))
            draw.rectangle([24, top + 600, 24 + int(480 * t / max(len(verts) - 1, 1)), top + 610], fill=(60, 60, 60))
            if paths:
                for row, (shade, label) in enumerate(((PLAN, "head path, generated once") if args.model in ONCE else (PLAN, "head path of the newest forecast" if fore else "planned head path, new every second"), (tuple(int(255 - (255 - c) * 0.45) for c in PLAN), "earlier forecasts" if fore else "earlier plans"), (WALKED, "walked so far"))):
                    if row == 1 and args.model in ONCE:
                        continue
                    y = top + 640 + 34 * (1 if row == 2 and args.model in ONCE else row)
                    if row != 1:
                        draw.line([24, y + 14, 84, y + 14], fill=(20, 20, 20), width=9)
                    draw.line([26, y + 14, 82, y + 14], fill=shade, width=5)
                    draw.text((98, y), label, font=font(20), fill=(70, 70, 70))
            if inside[t]:
                draw.text((24, top + 750 if paths else top + 630), "inside something", font=font(30, True), fill=(215, 15, 15))
            scan = Image.open(work / "frames" / f"{t:04d}.png").convert("RGB")
            if paths:
                scan = scan.resize((scan.width * 2, scan.height * 2), Image.LANCZOS)
                for old in paths[t][2]:
                    path_on(scan, old, above, focal_above * 2, PLAN, 7, faded=0.45)
                path_on(scan, paths[t][0], above, focal_above * 2, WALKED, 6)
                path_on(scan, paths[t][1], above, focal_above * 2, PLAN, 10, end=True)
                scan = scan.resize((scan.width // 2, scan.height // 2), Image.LANCZOS)
            draw.text((528, top + 6), "From above (ceiling removed)" if paths else "The generated body in the apartment (ceiling removed)", font=font(22, True), fill=(20, 20, 20))
            page.paste(scan, (528, top + 44))
            draw.text((1428, top + 6), "What the head would see now" if args.model in ONCE else "Its camera now" if paths else "What its camera shows now" if again else "What the head would see now", font=font(22, True), fill=(20, 20, 20))
            page.paste(Image.fromarray(views[t]), (1428, top + 44))
            if not paths:
                draw.text((1428, top + 536), "given to the planner; a new plan every second" if again else "never given to the model", font=font(20), fill=(70, 70, 70))
            page.save(work / "page" / f"{t:04d}.jpg", quality=92)
        video = args.out / "videos" / f"{tag}-{i}.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(RATE), "-i", str(work / "page" / "%04d.jpg"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(video)], check=True)
        print("wrote", video, flush=True)


if __name__ == "__main__":
    main()
