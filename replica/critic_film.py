"""The plan critic at work, as a video in a Replica scan: every second 8 plans are sampled, one is walked (torch env, Blender, ffmpeg).

    env/bin/python blind_steer.py --out runs/critic_film --run steerv2-expect80 --every 15 --seen 30 --choose 8 --by first     --plans 178 212
    env/bin/python blind_steer.py --out runs/critic_film --run steerv2-expect80 --every 15 --seen 30 --choose 8 --by criticmap --plans 178 212
    env/bin/python critic_film.py --out runs/critic_film --walks runs/blind --starts 178 212 [--keep]

Two walks from the same start side by side: left the first plan sampled is walked each second, right the plan the critic picks
(critic.py; it sees the plans and the view, never the map). In each half: the scan from above with the body (red while it is in
something, blind_score.py's rule) and the 8 sampled plans of the newest look on the floor, coloured by how many of their frames
the critic predicts a head cannot be at, the walked one thick; the camera's view with the same paths; and the critic's
prediction for each of the 8 as a bar. The walks are the stored ones of --walks (the --plans runs reproduce their paths and add
every sampled plan); <out>/videos/critic-<start>.mp4.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from blind_render import RATE, WALKED, font, from_above, path_on
from blind_score import DEEP, to_scan_track
from blind_starts import SIZE, Wide
from loop import VIEW, Scene, camera_of
from paths import LOCAL as L

D = L / "data"
STEM = "steerv2-expect80_every15_seen30_choose8"
HALVES = (("first", "Walks the first plan it samples", (110, 118, 130)), ("criticmap", "Walks the plan the critic picks", (31, 95, 174)))
BODY = (0.16, 0.47, 0.84)
PICK = (255, 176, 0)
WORST = 10.0  # predicted forbidden frames (of 45) at which a plan is drawn fully red


def shade(predicted: float) -> tuple[int, int, int]:
    """A sampled plan's colour: light blue where the critic predicts no forbidden frame, red from WORST on."""
    w = float(np.clip(predicted / WORST, 0, 1))
    return tuple(int(round(a + (b - a) * w)) for a, b in zip((120, 175, 235), (225, 55, 45)))


def body(walk, i: int, scene: Scene, count: int) -> tuple[np.ndarray, np.ndarray]:
    """The body's vertices and joints of start i in the scan's frame, 15 a second."""
    skin = walk["skin"][i, ::2][:count].astype(np.float64)
    rest, j4, w4 = walk["vertices"].astype(np.float64), walk["joints4"], walk["weights4"].astype(np.float64)
    verts = np.zeros((len(skin), len(rest), 3))
    for k in range(4):
        m = skin[:, j4[:, k]]
        verts += w4[None, :, k, None] * (np.einsum("tvab,vb->tva", m[..., :3], rest) + m[..., 3])
    return to_scan_track(verts, scene.floor), to_scan_track(walk["joints"][i, ::2][:count].astype(np.float64), scene.floor)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--walks", type=Path, required=True, help="the folder of the stored walks (the bodies)")
    parser.add_argument("--starts", type=int, nargs="+", required=True)
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--keep", action="store_true", help="use the pictures from above that an earlier call drew")
    args = parser.parse_args()
    starts = np.load(args.out / "starts.npz")
    walks = {by: np.load(args.walks / f"{STEM}{by}.npz") for by, _, _ in HALVES}
    plans = {by: np.load(args.out / f"{STEM}{by}_plans.npz") for by, _, _ in HALVES}
    count = int(args.seconds * RATE)
    focal_own = SIZE / 2 / math.tan(math.radians(VIEW) / 2)
    for i in args.starts:
        name = str(starts["scene"][i])
        scene = Scene(name)
        camera = camera_of(starts["pose"][i], scene.floor)
        depth = ndimage.distance_transform_edt(scene.blocked) * scene.cell
        on_floor = lambda poses: np.stack([poses[:, 0], -poses[:, 2], np.full(len(poses), scene.floor + 0.03)], axis=-1)  # noqa: E731
        made = {}
        for by, _, _ in HALVES:
            verts, joints = body(walks[by], i, scene, count)
            pelvis = joints[:, 0, :2]
            cells = np.floor((pelvis - scene.origin) / scene.cell).astype(int)
            ok = (cells[:, 1] >= 0) & (cells[:, 1] < depth.shape[0]) & (cells[:, 0] >= 0) & (cells[:, 0] < depth.shape[1])
            rows, cols = cells[:, 1].clip(0, depth.shape[0] - 1), cells[:, 0].clip(0, depth.shape[1] - 1)
            inside = ~ok | (depth[rows, cols] >= DEEP) | ~scene.inside[rows, cols]
            row = int(np.flatnonzero(plans[by]["start"] == i)[0])
            assert np.abs(plans[by]["track"][row][:, :3] - walks[by]["track"][i][:, :3]).max() < 0.02, "the --plans run is not the stored walk"
            made[by] = {"verts": verts, "pelvis": pelvis, "inside": inside, "row": row}
        # one camera from above for both halves
        both = np.concatenate([made[by]["pelvis"] for by, _, _ in HALVES])
        f = camera[:2, 2] / np.linalg.norm(camera[:2, 2])
        centre = (both.min(0) + both.max(0)) / 2
        reach = max(float(np.linalg.norm(both.max(0) - both.min(0))), 3.0)
        far = reach * 1.05 + 2.2
        eye = [float(centre[0] - f[0] * far * 0.42), float(centre[1] - f[1] * far * 0.42), scene.floor + far * 0.91]
        spec = {"mesh": str(D / "replica" / name / "mesh.ply"), "cut": scene.floor + 1.75, "size": [880, 800], "lens": 30, "gamma": 1.0,
                "keep_lo": (centre - reach - 5).tolist() + [0], "keep_hi": (centre + reach + 5).tolist() + [0],
                "eye": eye, "centre": [float(centre[0]), float(centre[1]), scene.floor + 0.6], "colour": BODY, "colour_in": (0.85, 0.05, 0.05)}
        above, focal_above = from_above(spec)
        renderer = Wide(name)
        for by, _, _ in HALVES:
            one, p = made[by], plans[by]
            work = args.out / "videos" / f"{by}-{i}"
            work.mkdir(parents=True, exist_ok=True)
            np.save(work / "verts.npy", one["verts"].astype(np.float32))
            np.save(work / "faces.npy", walks[by]["faces"])
            np.save(work / "inside.npy", one["inside"])
            (work / "scene.json").write_text(json.dumps(spec))
            if not (args.keep and len(list((work / "frames").glob("*.png"))) == count):
                subprocess.run(["blender", "-b", "-P", str(Path(__file__).with_name("blind_blender.py")), "--", str(work)], check=True, stdout=subprocess.DEVNULL)
            row = one["row"]
            made_at, track = p["made_at"][row], p["track"][row].astype(np.float64)
            tried, pick, predicted = p["tried"][row].astype(np.float64), p["tried_pick"][row], p["tried_predicted"][row]
            scans, views, looks = [], [], []
            for t in range(count):  # the picture of frame t is taken at track[t + 1]; a plan's step j is track[made_at + 1 + j]
                look = int(np.flatnonzero(made_at <= t)[-1])
                since = t - made_at[look]
                origin = track[made_at[look] : made_at[look] + 1]
                others = [(on_floor(np.concatenate([origin, tried[look, j]])), shade(predicted[look, j])) for j in range(tried.shape[1]) if j != pick[look]]
                ahead = on_floor(np.concatenate([track[t + 1 : t + 2], tried[look, pick[look], since + 1 :]]))
                faded = 1.0 if since < 6 else 0.5
                scan = Image.open(work / "frames" / f"{t:04d}.png").convert("RGB")
                scan = scan.resize((scan.width * 2, scan.height * 2), Image.LANCZOS)
                for path, colour in others:
                    path_on(scan, path, above, focal_above * 2, colour, 7, faded=faded)
                path_on(scan, on_floor(track[: t + 2]), above, focal_above * 2, WALKED, 6)
                path_on(scan, ahead, above, focal_above * 2, PICK, 11, end=True)
                scans.append(scan.resize((616, 560), Image.LANCZOS))
                own = camera_of(track[min(t + 1, len(track) - 1)], scene.floor)
                view = Image.fromarray(renderer(own))
                for path, colour in others:
                    path_on(view, path, own, focal_own, colour, 9, faded=faded)
                path_on(view, ahead, own, focal_own, PICK, 13, end=True)
                views.append(view.resize((300, 300), Image.LANCZOS))
                looks.append(look)
            one.update(scans=scans, views=views, looks=looks, pick=pick, predicted=predicted)
        renderer.close()

        pages = args.out / "videos" / f"critic-{i}"
        pages.mkdir(parents=True, exist_ok=True)
        W, H = 1920, 770
        sentence = "“" + str(starts["sentence"][i]) + "”"
        for t in range(count):
            page = Image.new("RGB", (W, H), "white")
            draw = ImageDraw.Draw(page)
            draw.text(((W - draw.textlength(sentence, font=font(34, True))) / 2, 8), sentence, font=font(34, True), fill=(20, 20, 20))
            draw.line([W // 2, 60, W // 2, H - 10], fill=(200, 200, 200), width=3)
            for half, (by, title, colour) in enumerate(HALVES):
                one, x = made[by], half * (W // 2) + 12
                draw.text((x, 58), title, font=font(30, True), fill=colour)
                draw.text((x, 100), "From above (ceiling removed)", font=font(19), fill=(60, 60, 60))
                page.paste(one["scans"][t], (x, 128))
                draw.text((x + 632, 100), "Its camera now", font=font(19), fill=(60, 60, 60))
                page.paste(one["views"][t], (x + 632, 128))
                look = one["looks"][t]
                draw.text((x + 632, 440), "The 8 plans sampled this second", font=font(19, True), fill=(20, 20, 20))
                draw.text((x + 632, 464), "critic: frames a head cannot be at, of 45", font=font(16), fill=(90, 90, 90))
                for j in range(8):
                    y = 492 + 24 * j
                    value = float(one["predicted"][look, j])
                    walked = j == one["pick"][look]
                    draw.rectangle([x + 632, y, x + 632 + 6 + int(170 * min(value / 20, 1)), y + 17], fill=PICK if walked else shade(value), outline=(20, 20, 20) if walked else None, width=2)
                    draw.text((x + 632 + 186, y - 3), f"{value:4.1f}", font=font(17, walked), fill=(20, 20, 20))
                    if walked:
                        draw.text((x + 632 + 236, y - 3), "walked", font=font(17, True), fill=(20, 20, 20))
                if one["inside"][t]:
                    draw.text((x, 696), "inside something", font=font(30, True), fill=(215, 15, 15))
            draw.text((W - 110, H - 44), f"{t / RATE:4.1f} s", font=font(30, True), fill=(20, 20, 20))
            page.save(pages / f"{t:04d}.jpg", quality=92)
        video = args.out / "videos" / f"critic-{i}.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(RATE), "-i", str(pages / "%04d.jpg"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(video)], check=True)
        print("wrote", video, flush=True)


if __name__ == "__main__":
    main()
