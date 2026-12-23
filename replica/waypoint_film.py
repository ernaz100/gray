"""Walks along waypoints (walk.py --sentences waypoint) as videos: the waypoint stands in the scan and moves ahead of the body (torch env, Blender, ffmpeg).

    env/bin/python waypoint_film.py --out runs/waypoint --starts 3 40 --walk steerv3_every15_seen30_waypoint15_16s [--seconds 16] [--keep]

Per start one MP4, <out>/videos/waypoint-<start>.mp4. Left the scan from above with the ceiling cut away: the body, the path its
head has walked (blue), the waypoint in force (an orange pin with a ring and an arrow on the floor: be here, looking that way; green once it says stop), the head
path the model planned to it (orange) and the named thing's box (green). Right what the model's camera sees, with the same
waypoint drawn in, or an arrow to the side where it is (the model gets the view without either). A new waypoint is set every second; it glides over in a quarter of one.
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

from paths import LOCAL as L
from scan import Flat, from_far
from scene import PHRASE, VIEW, Scene, camera_of
from starts import SIZE, Wide
from walk_film import BODY, body
from walk_render import RATE, font, from_above, path_on
from walk_score import DEEP

D = L / "data"
WALKED, POINT, STOP, THING = (31, 95, 214), (245, 130, 10), (20, 150, 60), (20, 150, 60)
GLIDE = 4  # frames a waypoint takes to its next place
W, H, LEFT = 1280, 720, 860


def markers(said: list, count: int) -> np.ndarray:
    """Per frame: x, y, the direction to look in (seen from above, anticlockwise from x), how far the pin hovers, stop."""
    spots = np.array([[*c["waypoint"], math.atan2(-math.cos(c["yaw"]), -math.sin(c["yaw"])), c["kind"] == "stop"] for c in said])
    spots[:, 2] = np.unwrap(spots[:, 2])
    out = np.zeros((count, 5))
    for t in range(count):
        k = max(j for j, c in enumerate(said) if c["frame"] <= t)
        u = min((t - said[k]["frame"] + 1) / GLIDE, 1.0) if k else 1.0
        u = u * u * (3 - 2 * u)
        at = spots[max(k - 1, 0)] * (1 - u) + spots[k] * u
        out[t] = *at[:3], 0.05 + 0.04 * math.sin(2 * math.pi * t / RATE) + 0.18 * math.sin(math.pi * u), spots[k, 3]
    return out


def into_view(picture: Image.Image, spot: np.ndarray, camera: np.ndarray, floor: float) -> None:
    """The waypoint drawn into the camera's own view: ring and arrow on the floor, pole and ball."""
    focal, colour = picture.width / 2 / math.tan(math.radians(VIEW) / 2), STOP if spot[4] > 0.5 else POINT
    x, y, points, hover, _ = spot
    if math.hypot(x - camera[0, 3], y - camera[1, 3]) < 0.35:
        return  # it stands where the camera is
    round_ = np.linspace(0, 2 * math.pi, 40)
    ring = np.stack([x + 0.24 * np.cos(round_), y + 0.24 * np.sin(round_), np.full(40, floor + 0.02)], axis=1)
    path_on(picture, ring, camera, focal, colour, 7)
    ahead, side = np.array([math.cos(points), math.sin(points)]), np.array([-math.sin(points), math.cos(points)])
    tip = np.array([np.array([x, y]) + 0.30 * ahead + 0.14 * side, np.array([x, y]) + 0.54 * ahead, np.array([x, y]) + 0.30 * ahead - 0.14 * side])
    path_on(picture, np.concatenate([tip, np.full((3, 1), floor + 0.02)], axis=1), camera, focal, colour, 7)
    path_on(picture, np.array([[x, y, floor + 0.02], [x, y, floor + 1.25 + hover]]), camera, focal, colour, 5, end=False)
    ball = (np.array([x, y, floor + 1.4 + hover]) - camera[:3, 3]) @ camera[:3, :3]
    if ball[2] < 0.2 or abs(ball[0] / ball[2]) > math.tan(math.radians(VIEW) / 2):  # out of view: an arrow at the edge says which way to turn
        w, h, left = picture.width, picture.height, ball[0] < 0
        edge, inner = (24, 104) if left else (w - 24, w - 104)
        ImageDraw.Draw(picture).polygon([(edge, h / 2), (inner, h / 2 - 62), (inner, h / 2 + 62)], fill=colour, outline=(20, 20, 20))
    else:
        u, v, r = picture.width / 2 + focal * ball[0] / ball[2], picture.height / 2 + focal * ball[1] / ball[2], focal * 0.11 / ball[2]
        ImageDraw.Draw(picture).ellipse([u - r, v - r, u + r, v + r], fill=colour, outline=(20, 20, 20), width=3)


def room_from_above(name: str, spec: dict, above: np.ndarray, focal: float, work: Path) -> Image.Image:
    """The house without its ceiling as Habitat draws it; leaves the triangles near the walk for Blender, which hide the body where they are in front of it."""
    raw = (D / "replica_hab" / f"{name}.ply").read_bytes()
    count = int(raw[: raw.index(b"end_header")].split(b"element vertex ")[1].split()[0])
    tri = np.frombuffer(raw, "<f4", count * 3, raw.index(b"end_header") + 11).reshape(-1, 3, 3)
    lo, hi = np.array(spec["keep_lo"][:2]) + 2, np.array(spec["keep_hi"][:2]) - 2
    middle = tri.mean(1)
    flat = tri[((middle[:, :2] > lo) & (middle[:, :2] < hi)).all(1) & (tri[..., 2].min(1) < spec["floor"] + 2.2) & (tri[..., 2].max(1) > spec["floor"] + 0.05)].reshape(-1, 3)
    face = np.empty(len(flat) // 3, dtype=[("n", "u1"), ("i", "<i4", 3)])
    face["n"], face["i"] = 3, np.arange(len(flat)).reshape(-1, 3)
    spec["mesh"] = str(work / "room.ply")
    with open(spec["mesh"], "wb") as out:
        out.write(f"ply\nformat binary_little_endian 1.0\nelement vertex {len(flat)}\nproperty float x\nproperty float y\nproperty float z\nelement face {len(face)}\nproperty list uchar int vertex_indices\nend_header\n".encode())
        out.write(flat.tobytes() + face.tobytes())
    picture = from_far(name, above, H, LEFT, math.degrees(2 * math.atan(LEFT / 2 / focal)), spec["near"]).astype(np.float32)
    shown = picture.sum(-1) > 0
    picture[shown] = np.clip(picture[shown] / max(np.quantile(picture[shown], 0.97), 1) , 0, 1) ** 0.7 * 235
    picture[~shown] = 226
    return Image.fromarray(picture.astype(np.uint8)).convert("RGBA")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--walk", default="steerv3_every15_seen30_waypoint15_16s")
    parser.add_argument("--starts", type=int, nargs="+", required=True)
    parser.add_argument("--seconds", type=float, default=16.0, help="at most; a walk told to stop ends 2 s after that")
    parser.add_argument("--keep", action="store_true", help="use the pictures from above that an earlier call drew")
    args = parser.parse_args()
    starts, walk = np.load(args.out / "starts.npz"), np.load(args.out / f"{args.walk}.npz")
    choices = json.loads((args.out / f"{args.walk}_said.json").read_text())
    for i in args.starts:
        name, kind, said = str(starts["scene"][i]), str(starts["object"][i]), choices[str(i)]
        scene = Scene(name)
        ends = next((c["frame"] for c in said if c["kind"] == "stop"), None)
        count = int(min(args.seconds * RATE, ends + 2 * RATE if ends is not None else 10**6))
        verts, joints = body(walk, i, scene, count)
        track, spots = walk["track"][i].astype(np.float64), markers(said, count)
        pelvis = joints[:, 0, :2]
        depth = ndimage.distance_transform_edt(scene.blocked) * scene.cell
        cells = np.floor((pelvis - scene.origin) / scene.cell).astype(int)
        rows, cols = cells[:, 1].clip(0, depth.shape[0] - 1), cells[:, 0].clip(0, depth.shape[1] - 1)
        inside = (depth[rows, cols] >= DEEP) | ~scene.inside[rows, cols]
        far = np.asarray(scene.to_object(pelvis, kind))
        boxes = []
        for centre, size, turn in zip(scene.centres[scene.names == kind], scene.sizes[scene.names == kind], scene.turns[scene.names == kind]):
            a = 2 * math.atan2(turn[2], turn[3])
            corners = [(centre[0] + sx * size[0] / 2, centre[1] + sy * size[1] / 2) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))]
            boxes.append(np.array([[math.cos(a) * x - math.sin(a) * y, math.sin(a) * x + math.cos(a) * y] for x, y in corners]))
        goal = np.array(said[-1]["way"][-1])
        thing = min(boxes, key=lambda b: np.linalg.norm(b[:4].mean(0) - goal))
        seen = np.concatenate([pelvis, spots[:, :2], thing])
        f = camera_of(track[0], scene.floor)[:2, 2]
        f = f / np.linalg.norm(f)
        centre = (seen.min(0) + seen.max(0)) / 2
        reach = max(float(np.linalg.norm(seen.max(0) - seen.min(0))), 3.0)
        away = reach * 1.0 + 2.4
        spec = {"mesh": str(D / "replica" / name / "mesh.ply"), "cut": scene.floor + 1.75, "size": [LEFT, H], "lens": 30, "gamma": 1.0, "sky": 0.6, "shine": 0.3, "sun": 1.3, "floor": float(scene.floor),
                "keep_lo": (centre - reach - 5).tolist() + [0], "keep_hi": (centre + reach + 5).tolist() + [0],
                "eye": [float(centre[0] - f[0] * away * 0.28), float(centre[1] - f[1] * away * 0.28), scene.floor + away * 0.96],
                "centre": [float(centre[0]), float(centre[1]), scene.floor + 0.5], "colour": BODY, "colour_in": (0.85, 0.05, 0.05)}
        house = name.startswith("hssd-")  # an HSSD house: drawn by Habitat from straight above, Blender adds the body and the waypoint
        if house:
            high = min(away * 0.96, 9.0)
            spec |= {"eye": [float(centre[0] - f[0] * 0.02 * high), float(centre[1] - f[1] * 0.02 * high), scene.floor + high], "near": high - 1.9, "only_body": True}
        above, focal = from_above(spec)
        work = args.out / "videos" / f"waypoint-{args.walk}-{i}"
        pages = work / "pages"
        pages.mkdir(parents=True, exist_ok=True)
        for key, value in (("verts", verts.astype(np.float32)), ("faces", walk["faces"]), ("inside", inside), ("marker", spots)):
            np.save(work / f"{key}.npy", value)
        if house:
            behind = room_from_above(name, spec, above, focal, work)
        (work / "scene.json").write_text(json.dumps(spec))
        if not (args.keep and len(list((work / "frames").glob("*.png"))) >= count):
            subprocess.run(["blender", "-b", "-P", str(Path(__file__).with_name("walk_blender.py")), "--", str(work)], check=True, stdout=subprocess.DEVNULL)
        floor = lambda xy: np.concatenate([xy, np.full((len(xy), 1), scene.floor + 0.03)], axis=1)  # noqa: E731
        head = np.stack([track[:, 0], -track[:, 2]], axis=-1)
        renderer = Flat(name, lit=True) if house else Wide(name)
        for t in range(count):
            k = max(j for j, c in enumerate(said) if c["frame"] <= t)
            choice, stop = said[k], said[k]["kind"] == "stop"
            clean = Image.open(work / "frames" / f"{t:04d}.png")
            clean = Image.alpha_composite(behind, clean.convert("RGBA")).convert("RGB") if house else clean.convert("RGB")
            scan = clean.resize((LEFT * 2, H * 2), Image.LANCZOS)
            drawn = scan.copy()
            path_on(drawn, floor(thing), above, focal * 2, THING, 6)
            if not stop:
                path_on(drawn, floor(np.array(choice["plan"][: choice["in"]])[max(t - choice["frame"], 0) :]), above, focal * 2, POINT, 7)
            path_on(drawn, floor(head[: t + 1]), above, focal * 2, WALKED, 9)
            page = Image.new("RGB", (W, H), "white")
            page.paste(drawn.resize((LEFT, H), Image.LANCZOS), (0, 0))
            camera = camera_of(track[t], scene.floor)
            own = Image.fromarray(renderer(camera))
            into_view(own, spots[t], camera, scene.floor)
            page.paste(own.resize((W - LEFT - 32, W - LEFT - 32), Image.LANCZOS), (LEFT + 16, 60))
            draw = ImageDraw.Draw(page)
            x, y = LEFT + 16, 60 + W - LEFT - 32 + 18
            draw.text((x, 18), "What it sees, and the waypoint", font=font(22, True), fill=(20, 20, 20))
            draw.text((x, y), f"To the {PHRASE[kind]}: {far[t]:.1f} m", font=font(28, True), fill=THING if far[t] <= 1.0 else (20, 20, 20))
            y += 52
            for colour, text in ((STOP if stop else POINT, "stop here" if stop else "waypoint: be here, look that way"), (WALKED, "where its head has been"), (THING, f"the {PHRASE[kind]}")):
                draw.rounded_rectangle([x, y + 7, x + 26, y + 19], radius=5, fill=colour)
                draw.text((x + 38, y), text, font=font(19), fill=(50, 50, 50))
                y += 32
            if inside[t]:
                draw.text((x, y + 4), "inside something", font=font(24, True), fill=(215, 15, 15))
            draw.text((W - 92, H - 44), f"{t / RATE:4.1f} s", font=font(24, True), fill=(20, 20, 20))
            page.save(pages / f"{t:04d}.jpg", quality=93)
        renderer.close()
        video = args.out / "videos" / f"waypoint-{i}.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(RATE), "-i", str(pages / "%04d.jpg"), "-frames:v", str(count), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-crf", "23", "-movflags", "+faststart", str(video)], check=True)
        print("wrote", video, f"{count / RATE:.1f} s, nearest {far.min():.2f} m", flush=True)


if __name__ == "__main__":
    main()
