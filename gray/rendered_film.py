#!/usr/bin/env python3
"""Videos of a head-path model that sees only the reconstructed scene: it plans from rendered clips, and the body walks the plan as a mesh in that scene.

    python -m gray.rendered_film --data ~/agent-workspace/gray/local/data --steer ~/agent-workspace/gray/local/steer \\
        --static ~/cursor-workspace/loc08 --out <folder> [--moments 3] [--seed 0]

Runs on a workstation with a GPU, Blender and ffmpeg. The moments are those of gray/rendered.py ``moments``: for each, the
2 s clip up to now was rendered from the painted mesh scene along the recorded camera path and encoded with V-JEPA 2
(<data>/runs/rendered-loc08-moments: features/ and the rendered frames moment-<n>-<frame>.png).

Per moment:

1. the head-path model (``--head-run``, trained on V-JEPA clips of real video) plans 5 s from the rendered clip, the head
   poses of the 2 s before and the recorded sentence, as the planner is used (4 steps, half the starting noise);
2. the body model (``--body-run``) generates the body along that plan, continuing the recorded body of the 2 s before. It is
   given what it was trained with, the DINOv3 features of the real frames of those 2 s: only the plan comes from the render;
3. gray/film.py renders the video: the rendered views the planner was given, the body as a mesh walking the plan in the
   scene (the plain mesh scene, walls see-through), and the painted reconstruction from the planned camera.

Moments are drawn at random (``--seed``) among those whose recorded body exists and whose plan goes ``--go`` metres or
further. The home (Loc_08) is one both models were trained on.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from gray import frames, head, motion
from gray.film import compose
from gray.ground import Ground
from gray.joint import to_device
from gray.moments import HISTORY, Moments, collate
from gray.scene_worker import HEAD_JOINT, Mesh, about_up
from gray.tracks import to_world

NOW = HISTORY - 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, required=True, help="the workstation's data folder: runs/, moments/, tracks/, cache/, pinhole/, grids/, body/, ground/")
    parser.add_argument("--steer", type=Path, required=True, help="the STEER repository, or a copy of the parts that decode the body")
    parser.add_argument("--static", type=Path, required=True, help="the folder with the scene files")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rendered", type=Path, default=None, help="output of gray/rendered.py moments; default <data>/runs/rendered-loc08-moments")
    parser.add_argument("--head-run", default="head-v8")
    parser.add_argument("--body-run", default="motion-v1")
    parser.add_argument("--location", default="Loc_08")
    parser.add_argument("--scene", default="scene.glb", help="the scene the body is shown in")
    parser.add_argument("--painted", default="scene_painted.glb", help="the reconstruction the clips were rendered from, for the view from the planned camera")
    parser.add_argument("--moments", type=int, default=3)
    parser.add_argument("--go", type=float, default=1.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--blender", default="blender")
    args = parser.parse_args()

    from PIL import Image

    data, static, out = args.data.expanduser(), args.static.expanduser(), args.out.expanduser()
    rendered = (args.rendered or data / "runs" / "rendered-loc08-moments").expanduser()
    sys.path.insert(0, str(args.steer.expanduser()))
    from data.nymeria import to_actionplan as ap
    from egoprimo import root
    from egoprimo.codec import MotionCodec

    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = device == "cuda"
    planner, head_mean, head_std, _config = head.load(data / "runs" / args.head_run, device)
    model, stats, _body_config = motion.load(data / "runs" / args.body_run, device)
    codec, mesh = MotionCodec().to(device), Mesh(ap.MODEL, ap.rodrigues)

    listing = dict(np.load(data / "moments" / "moments.npz"))
    drawn_rows = np.load(rendered / "features" / "moments.npy")  # rows of moments.npz, in the order of the rendered frames' numbers
    number = {int(row): n for n, row in enumerate(drawn_rows)}
    only = np.zeros(len(listing["now"]), dtype=bool)
    only[drawn_rows] = True
    common = dict(listing=data / "moments" / "moments.npz", tracks=data / "tracks", cache=data / "cache", held=False, only=only)
    fake = Moments(images=rendered / "features", patches=rendered / "features", **common)  # what the planner sees: the rendered clip
    real = Moments(images=data / "pinhole", patches=data / "grids", body=data / "body", **common)  # what the body model sees
    ground = Ground(data / "ground" / f"{args.location}.npz")
    generator = torch.Generator(device=device)
    made = 0
    notes = []
    for i in np.random.default_rng(args.seed).permutation(len(real)):
        if made == args.moments:
            break
        item = real[int(i)]
        if not bool(item["body_known"]):
            continue
        seen, own = to_device(collate([fake[int(i)]]), device), to_device(collate([item]), device)
        assert int(seen["row"]) == int(own["row"]) and int(seen["now"]) == int(own["now"])
        row, now = int(own["row"]), int(own["now"])
        generator.manual_seed(args.seed)
        path = head.sample(planner, seen, head_mean, head_std, 4, generator, amp, temperature=0.5, poses=True)  # (1, 75, 9), anchored at now
        reach = float(path[0, :, [0, 2]].norm(dim=-1).max())
        if reach < args.go:
            continue
        past = head.anchored(own)[:, :HISTORY]
        body = motion.sample(model, own, stats, 4, generator, amp, True, 0.3, head=torch.cat([past, path], dim=1))
        whole = torch.cat([motion.body_anchored(own)[:, :HISTORY], body], dim=1)  # the recorded 2 s in front, which the decoder needs as context
        with torch.no_grad():
            smpl = ap.streamer272_to_smpl(codec.decode_with_root(whole[..., :32].float(), whole[..., 32:].float()).cpu())
        channels = whole[..., 32:].float().cpu()
        joints = root.place(smpl["joints"], channels)[0].double().numpy()[2 * HISTORY :]  # (150, 22, 3), anchored at now
        here = own["pose"][0, NOW].double().cpu().numpy()
        yaw = float(frames.heading(own["pose"][:, NOW, 3:]))
        c, s = np.cos(yaw), np.sin(yaw)
        place = lambda p: np.stack([c * p[..., 0] - s * p[..., 2] + here[0], p[..., 1], s * p[..., 0] + c * p[..., 2] + here[2]], axis=-1)  # noqa: E731  anchored -> the track's ground frame
        start = channels[0, 0]
        skin = mesh.skin(smpl["poses"][0].double().numpy(), smpl["joints"][0, :, 0].double().numpy())
        skin = about_up(about_up(skin, float(torch.atan2(start[2], start[3])), *(start[:2] * root.POSITION_SCALE).tolist()), yaw, float(here[0]), float(here[2]))[2 * HISTORY :]
        world, camera = place(joints), place(path[0, :, :3].double().cpu().numpy())
        axes = np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]]) @ frames.matrix(path[0, :, 3:].float()).double().cpu().numpy()
        name = str(listing["sequence"][row])
        floor = float(np.load(data / "tracks" / f"{name}.npz")["floor"][now])
        sentence = json.loads((data / "cache" / name / "sentences.json").read_text())[int(listing["sentence"][row])]["text"]
        points = to_world(camera[::3], floor)
        moving = np.linalg.norm(np.diff(points[:, :2], axis=0, prepend=points[:1, :2]), axis=1) / 0.2 > 0.5
        through = bool((ground.flags(points)["blocked"] & moving).any())
        recorded = own["pose"][0, HISTORY:, :3].double().cpu().numpy()
        apart = float(np.linalg.norm(camera[:, [0, 2]] - recorded[:, [0, 2]], axis=1).mean() * 100)
        pelvis = world[:, 0, [0, 2]]
        reply = {"text": sentence, "frames": int(world.shape[0]), "fps": 30, "skin": skin.reshape(-1).tolist(), "head_mm": (camera * 1000).reshape(-1).tolist(),
                 "head_axes": axes.reshape(-1).tolist(), "floor_m": floor, "travel_m": round(float(np.linalg.norm(np.diff(pelvis, axis=0), axis=1).sum()), 2),
                 "head_to_camera_cm": round(float(np.linalg.norm(world[::2, HEAD_JOINT][: len(camera)] - camera, axis=1).mean() * 100), 1),
                 "sequence": name, "now": now, "through_something": through, "from_recorded_path_cm": round(apart, 1)}
        n = number[row]
        views = {back: Image.open(rendered / f"moment-{n:04d}-{frame:02d}.png").convert("RGB").resize((400, 400)) for back, frame in ((0, 15), (15, 8), (29, 0))}
        label = f"rendered-{args.head_run}-{made:02d}"
        compose(reply, mesh.static(), views, out / label, out / f"{label}.mp4", static / args.scene, args.blender,
                {"given": "Given to the planner", "now": "The reconstruction, rendered at now", "also": "rendered along the recorded camera path; plus its head poses",
                 "lines": (f"plan goes through something: {'yes' if through else 'no'}", f"plan is {apart:.0f} cm from the recorded path",
                           f"head path: {args.head_run} (V-JEPA 2), from the render", f"body: {args.body_run}, along the plan"),
                 "first": ("the reconstruction rendered from the planned", "camera poses: what the model would see next")}, first_scene=static / args.painted)
        notes.append({key: value for key, value in reply.items() if key not in ("skin", "head_mm", "head_axes")} | {"video": f"{label}.mp4", "moment": n})
        print(f"{label}: {sentence[:70]!r}  pelvis {reply['travel_m']} m, through something {through}, {apart:.0f} cm from the recorded path", flush=True)
        made += 1
    (out / f"rendered-{args.head_run}.json").write_text(json.dumps(notes, indent=1))


if __name__ == "__main__":
    main()
