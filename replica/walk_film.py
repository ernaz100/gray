"""Stored walks as a video in the scan: the body from above, its camera, the sentence in force (torch env, Blender, ffmpeg).

    # a chooser of sentences against one fixed sentence, 16 s, side by side (chooser.py; runs/agent)
    env/bin/python walk_film.py --out runs/agent --starts 9 11 --seconds 16 --name chooser \
        --panel "One sentence throughout;steer_every15_seen30_16s.npz" \
        --panel "A new sentence every 2 s, chosen from the map;steer_every15_seen30_oracle30_16s.npz;steer_every15_seen30_oracle30_16s_said.json"
    # the office scan (office/): one walk, with what the recorded person did from the same spot
    env/bin/python walk_film.py --out runs/office --starts 3 40 --name office --flat --person \
        --mesh <data>/ireplica/hab/1M.ply --panel "Our model, a new plan every second;steer_every15_seen30.npz"
    # a thing put in the way (blind_steer.py --box): the same start without it and with it
    env/bin/python walk_film.py --out runs/boxkind --starts 12 40 --name wardrobe --panel "Nothing in the way;steer_every15_seen30.npz" \
        --panel "A wardrobe appears after 2 s;steer_every15_seen30_box1.5at30_size0.6x1x2.npz;;steer_every15_seen30_box1.5at30_size0.6x1x2_boxes.npz"

Per start one MP4, <out>/videos/<name>-<start>.mp4, one half per --panel (title;walk file;choices;boxes). In a half: the scan
from above with the ceiling cut away and the body walking (red while it is in something, blind_score.py's rule), the path
walked so far in the colour of the sentence that was in force, the named thing's box in green and, with --person, the
recorded person's path in orange; the camera's view; the sentence in force, the distance to the named thing and, with
choices, a time line of them. With a boxes file the box stands in the scan and in the camera's view from its frame on, and
the body is red while its head is inside the box's footprint (box_kind.py's "through").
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

from blind_render import RATE, font, from_above, path_on
from blind_score import DEEP, to_scan_track
from blind_starts import SIZE
from loop import VIEW, Scene, camera_of
from paths import LOCAL as L

D = L / "data"
COLOUR = {"towards": (40, 100, 220), "left": (40, 160, 70), "right": (230, 140, 30), "around": (150, 60, 190), "stop": (210, 50, 50)}
SHORT = {"towards": "walk towards", "left": "turn left", "right": "turn right", "around": "turn around", "stop": "stop there"}
BODY = (0.16, 0.47, 0.84)
CARDBOARD = (0.62, 0.42, 0.22)
PERSON, THING = (240, 130, 20), (20, 150, 60)
TITLES = ((110, 118, 130), (31, 95, 174))


def body(walk, i: int, scene: Scene, count: int) -> tuple[np.ndarray, np.ndarray]:
    """The body's vertices and joints of start i in the scan's frame, 15 a second."""
    skin = walk["skin"][i, ::2][:count].astype(np.float64)
    rest, j4, w4 = walk["vertices"].astype(np.float64), walk["joints4"], walk["weights4"].astype(np.float64)
    verts = np.zeros((len(skin), len(rest), 3))
    for k in range(4):
        m = skin[:, j4[:, k]]
        verts += w4[None, :, k, None] * (np.einsum("tvab,vb->tva", m[..., :3], rest) + m[..., 3])
    return to_scan_track(verts, scene.floor), to_scan_track(walk["joints"][i, ::2][:count].astype(np.float64), scene.floor)


def wrapped(draw: ImageDraw.ImageDraw, text: str, face, width: int) -> list[str]:
    lines, line = [], ""
    for word in text.split():
        if line and draw.textlength(line + " " + word, font=face) > width:
            lines, line = lines + [line], word
        else:
            line = (line + " " + word).strip()
    return lines + [line]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--panel", action="append", required=True, help="title;walk file in --out;its choices (<file>_said.json), if any;its boxes (<file>_boxes.npz), if any")
    parser.add_argument("--starts", type=int, nargs="+", required=True)
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--name", default="walk")
    parser.add_argument("--mesh", default=None, help="the scan's mesh for the view from above; default: Replica's mesh.ply of the start's scene")
    parser.add_argument("--flat", action="store_true", help="the camera's views by Habitat with colours per vertex (the office scan)")
    parser.add_argument("--person", action="store_true", help="draw starts.npz's person: what the recorded person did from the start")
    parser.add_argument("--keep", action="store_true", help="use the pictures from above that an earlier call drew")
    args = parser.parse_args()
    starts = np.load(args.out / "starts.npz")
    panels = []
    for k, text in enumerate(args.panel):
        parts = text.split(";")
        panels.append({"title": parts[0], "walk": np.load(args.out / parts[1]), "said": json.loads((args.out / parts[2]).read_text()) if len(parts) > 2 and parts[2] else None,
                       "boxes": np.load(args.out / parts[3]) if len(parts) > 3 else None,
                       "tag": Path(parts[1]).stem, "colour": TITLES[min(k, 1)] if len(args.panel) > 1 else TITLES[1]})
    count = int(args.seconds * RATE)
    focal_own = SIZE / 2 / math.tan(math.radians(VIEW) / 2)
    for i in args.starts:
        name, kind = str(starts["scene"][i]), str(starts["object"][i])
        scene = Scene(name)
        camera = camera_of(starts["pose"][i], scene.floor)
        depth = ndimage.distance_transform_edt(scene.blocked) * scene.cell
        floor = lambda xy: np.concatenate([xy, np.full((len(xy), 1), scene.floor + 0.03)], axis=1)  # noqa: E731
        on_floor = lambda poses: floor(np.stack([poses[:, 0], -poses[:, 2]], axis=-1))  # noqa: E731
        for panel in panels:
            verts, joints = body(panel["walk"], i, scene, count)
            pelvis = joints[:, 0, :2]
            cells = np.floor((pelvis - scene.origin) / scene.cell).astype(int)
            ok = (cells[:, 1] >= 0) & (cells[:, 1] < depth.shape[0]) & (cells[:, 0] >= 0) & (cells[:, 0] < depth.shape[1])
            rows, cols = cells[:, 1].clip(0, depth.shape[0] - 1), cells[:, 0].clip(0, depth.shape[1] - 1)
            track = panel["walk"]["track"][i].astype(np.float64)
            inside, box, in_box = ~ok | (depth[rows, cols] >= DEEP) | ~scene.inside[rows, cols], None, np.zeros(count, dtype=bool)
            if panel["boxes"] is not None:
                b = panel["boxes"]
                row = int(np.flatnonzero(b["start"] == i)[0])
                assert bool(b["valid"][row]), f"start {i} has no box that counts"
                from scan import Box

                box = Box(b["centre"][row], b["size"][row], float(b["yaw"][row]), int(b["since"][row]))
                head = np.stack([track[1 : count + 1, 0], -track[1 : count + 1, 2]], axis=-1)
                in_box = (box.gap(head) <= 0) & (np.arange(1, count + 1) >= box.since)
            panel.update(verts=verts, pelvis=pelvis, inside=inside | in_box, in_box=in_box, box=box, track=track, far=np.asarray(scene.to_object(pelvis, kind)))
        # the named thing: the box of its class nearest to where the walks go
        boxes = []
        for centre, size, turn in zip(scene.centres[scene.names == kind], scene.sizes[scene.names == kind], scene.turns[scene.names == kind]):
            a = 2 * math.atan2(turn[2], turn[3])  # the boxes are turned about the vertical only (loop.Scene.to_object); the centre is in the box's own frame
            corners = [(centre[0] + sx * size[0] / 2, centre[1] + sy * size[1] / 2) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))]
            boxes.append(np.array([[math.cos(a) * x - math.sin(a) * y, math.sin(a) * x + math.cos(a) * y] for x, y in corners]))
        every = np.concatenate([panel["pelvis"] for panel in panels])
        thing = min(boxes, key=lambda b: np.linalg.norm(b[:4].mean(0)[None] - every, axis=1).min()) if boxes else None
        person = starts["person"][i].astype(np.float64) if args.person else None
        if person is not None:
            person = person[~np.isnan(person[:, 0])]
        # one camera from above for all halves, with the thing in the picture
        seen = np.concatenate([every] + ([thing] if thing is not None else []) + ([person] if person is not None and len(person) else [])
                              + [panel["box"].corners() for panel in panels if panel["box"] is not None])
        f = camera[:2, 2] / np.linalg.norm(camera[:2, 2])
        centre = (seen.min(0) + seen.max(0)) / 2
        reach = max(float(np.linalg.norm(seen.max(0) - seen.min(0))), 3.0)
        far = reach * 1.05 + 2.2
        eye = [float(centre[0] - f[0] * far * 0.42), float(centre[1] - f[1] * far * 0.42), scene.floor + far * 0.91]
        spec = {"mesh": args.mesh or str(D / "replica" / name / "mesh.ply"), "cut": scene.floor + 1.75, "size": [880, 800], "lens": 30, "gamma": 1.0,
                "keep_lo": (centre - reach - 5).tolist() + [0], "keep_hi": (centre + reach + 5).tolist() + [0],
                "eye": eye, "centre": [float(centre[0]), float(centre[1]), scene.floor + 0.6], "colour": BODY, "colour_in": (0.85, 0.05, 0.05)}
        above, focal_above = from_above(spec)
        with_box = any(panel["box"] is not None for panel in panels)
        if with_box:
            from scan import Scan

            renderer = Scan(name)  # draws the box into the view, as the walk saw it
        elif args.flat:
            from scan import Flat

            renderer = Flat(name, lit=True)
        else:
            from blind_starts import Wide

            renderer = Wide(name)
        for panel in panels:
            work = args.out / "videos" / f"{args.name}-{panel['tag']}-{i}"
            work.mkdir(parents=True, exist_ok=True)
            np.save(work / "verts.npy", panel["verts"].astype(np.float32))
            np.save(work / "faces.npy", panel["walk"]["faces"])
            np.save(work / "inside.npy", panel["inside"])
            box = panel["box"]
            things = [] if box is None else [{"centre": box.centre.tolist(), "size": box.size.tolist(), "yaw": box.yaw, "since": max(box.since - 1, 0), "floor": float(scene.floor), "colour": CARDBOARD}]
            (work / "scene.json").write_text(json.dumps({**spec, "boxes": things}))
            if with_box:
                renderer.boxes = [box] if box is not None else []
            if not (args.keep and len(list((work / "frames").glob("*.png"))) == count):
                subprocess.run(["blender", "-b", "-P", str(Path(__file__).with_name("blind_blender.py")), "--", str(work)], check=True, stdout=subprocess.DEVNULL)
            said = panel["said"][str(i)] if panel["said"] else [{"frame": 0, "kind": "towards", "sentence": str(starts["sentence"][i])}]
            track = panel["track"]
            scans, views, now = [], [], []
            for t in range(count):
                at = max(k for k, c in enumerate(said) if c["frame"] <= t)
                scan = Image.open(work / "frames" / f"{t:04d}.png").convert("RGB")
                scan = scan.resize((scan.width * 2, scan.height * 2), Image.LANCZOS)
                if thing is not None:
                    path_on(scan, floor(thing), above, focal_above * 2, THING, 6)
                if person is not None and len(person) > 1:
                    path_on(scan, floor(person), above, focal_above * 2, PERSON, 6, end=True)
                for k, c in enumerate(said[: at + 1]):  # the path walked so far, each stretch in its sentence's colour
                    until = min(said[k + 1]["frame"] if k < at else t + 1, t + 1)
                    path_on(scan, on_floor(track[c["frame"] : until + 1]), above, focal_above * 2, COLOUR[c["kind"]], 9, end=k == at)
                scans.append(scan.resize((616, 560), Image.LANCZOS))
                own = camera_of(track[min(t + 1, len(track) - 1)], scene.floor)
                views.append(Image.fromarray(renderer(own, t + 1) if with_box else renderer(own)).resize((300, 300), Image.LANCZOS))
                now.append(at)
            panel.update(scans=scans, views=views, now=now, choices=said)
        renderer.close()

        pages = args.out / "videos" / f"{args.name}-{i}"
        pages.mkdir(parents=True, exist_ok=True)
        half = 960
        W, H = half * len(panels), 770
        task = "“" + str(starts["sentence"][i]) + "”"
        for t in range(count):
            page = Image.new("RGB", (W, H), "white")
            draw = ImageDraw.Draw(page)
            draw.text(((W - draw.textlength(task, font=font(34, True))) / 2, 8), task, font=font(34, True), fill=(20, 20, 20))
            for k, panel in enumerate(panels):
                x = k * half + 12
                if k:
                    draw.line([k * half, 60, k * half, H - 10], fill=(200, 200, 200), width=3)
                draw.text((x, 58), panel["title"], font=font(30, True), fill=panel["colour"])
                draw.text((x, 100), "From above (ceiling removed)", font=font(19), fill=(60, 60, 60))
                page.paste(panel["scans"][t], (x, 128))
                draw.text((x + 632, 100), "Its camera now", font=font(19), fill=(60, 60, 60))
                page.paste(panel["views"][t], (x + 632, 128))
                choice = panel["choices"][panel["now"][t]]
                draw.text((x + 632, 440), "Sentence in force", font=font(19, True), fill=(20, 20, 20))
                lines = wrapped(draw, choice["sentence"], font(20, True), 284)
                draw.rounded_rectangle([x + 632, 468, x + 932, 468 + 14 + 26 * len(lines)], radius=8, fill=COLOUR[choice["kind"]])
                for row, line in enumerate(lines):
                    draw.text((x + 640, 474 + 26 * row), line, font=font(20, True), fill=(255, 255, 255))
                y = 468 + 14 + 26 * len(lines) + 14
                if len(panel["choices"]) > 1:  # the choices so far, one block each
                    span = 300 / max(len(panel["choices"]), 1)
                    for j, c in enumerate(panel["choices"]):
                        if c["frame"] <= t:
                            draw.rectangle([x + 632 + j * span, y, x + 632 + (j + 1) * span - 3, y + 16], fill=COLOUR[c["kind"]])
                        else:
                            draw.rectangle([x + 632 + j * span, y, x + 632 + (j + 1) * span - 3, y + 16], outline=(190, 190, 190))
                    draw.text((x + 632, y + 20), "one choice every 2 s", font=font(16), fill=(90, 90, 90))
                    y += 48
                distance = float(panel["far"][min(t, len(panel["far"]) - 1)])
                near = distance <= 1.0
                draw.text((x + 632, y), f"{distance:.1f} m from the {kind.replace('-', ' ')}" + (": within 1 m" if near else ""), font=font(20, near), fill=THING if near else (60, 60, 60))
                if panel["box"] is not None:
                    since = panel["box"].since / RATE
                    draw.text((x + 632, y + 34), f"the box stands there from {since:.1f} s on" if (t + 1) / RATE < since else "the box is there", font=font(20), fill=(60, 60, 60))
                if panel["inside"][t]:
                    draw.text((x, 696), "inside the box" if panel["in_box"][t] else "inside something", font=font(30, True), fill=(215, 15, 15))
                if person is not None and k == 0:
                    draw.line([x + 632, 690, x + 672, 690], fill=PERSON, width=6)
                    draw.text((x + 680, 678), "the recorded person, from here", font=font(17), fill=(60, 60, 60))
                    draw.line([x + 632, 716, x + 672, 716], fill=COLOUR["towards"], width=6)
                    draw.text((x + 680, 704), "the model", font=font(17), fill=(60, 60, 60))
            draw.text((W - 110, H - 44), f"{t / RATE:4.1f} s", font=font(30, True), fill=(20, 20, 20))
            page.save(pages / f"{t:04d}.jpg", quality=92)
        video = args.out / "videos" / f"{args.name}-{i}.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(RATE), "-i", str(pages / "%04d.jpg"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(video)], check=True)
        print("wrote", video, flush=True)


if __name__ == "__main__":
    main()
