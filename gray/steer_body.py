#!/usr/bin/env python3
"""The body of a steerv1 run (gray/steer.py) with the measures gray/chain.py uses for the body model, on the same held-out moments.

    python -m gray.steer_body --run <runs>/steerv1 [--data <folder>]

For each of the three tasks (N frames seen from the start of the sentence: 75 reconstruction, 30 forecasting, 1 generation)
and a few sampling settings, over the 5 s of the sample:

    pelvis, yaw, latent    against the recorded body (in reconstruction the head path is the recorded one; otherwise the
                           head path is generated, so these mostly measure the head path)
    head joint to camera   of the decoded body, along the head path the body was made for: does the body belong to it?
    facing                 degrees between where the body faces and where the camera looks
    toes slide, hover      as gray/chain.py ``feet``

The recorded body gives the reference for the last four. The moments are those gray/chain.py picks (the same seed and
number, and only moments whose body is known for the stretch its roll-forward needs), so the rows can be put next to
chain.json of a body run. The body model there generates frames now+1 .. now+75 given 2 s of past; steerv1 has frames
now .. now+74 and no past. Writes <run>/body.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from gray import steer
from gray.chain import HEAD_JOINT, SECOND, Decoder, facing_gap, feet
from gray.joint import to_device
from gray.moments import FUTURE, collate

TASKS = {"reconstruction": 75, "forecasting": 30, "generation": 1}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=None, help="read the inputs from this data folder instead of the paths the run was trained with")
    parser.add_argument("--moments", type=int, default=768)
    parser.add_argument("--rolls", type=int, default=5, help="as gray/chain.py, only to pick the same moments")
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = device == "cuda"
    model, stats, config = steer.load(args.run, device)
    if args.data is not None:
        there = {"moments": "moments/moments.npz", "tracks": "tracks", "images": "pinhole", "patches": "grids", "cache": "cache", "body": "body"}
        config = {**config, **{key: str(args.data / value) for key, value in there.items()}}
    decoder = Decoder(device)
    sets = {task: steer.Clips(Path(config["moments"]), Path(config["tracks"]), Path(config["images"]), Path(config["cache"]), held=True,
                              patches=Path(config["patches"]), body=Path(config["body"]), text=config.get("text", "tokens"), seen=seen) for task, seen in TASKS.items()}
    data = sets["reconstruction"]
    picked = np.random.default_rng(args.seed).permutation(len(data))[: args.moments].tolist()
    lengths = {str(n): len(np.load(Path(config["tracks"]) / f"{n}.npz")["valid"]) for n in {str(data.table["sequence"][data.rows[i]]) for i in picked}}
    reach = lambda i: int(data.table["now"][data.rows[i]]) + SECOND * (args.rolls - 1) + FUTURE < lengths[str(data.table["sequence"][data.rows[i]])]  # noqa: E731
    body = dict(np.load(config["moments"]))
    kept = []
    for i in picked:
        if not reach(i):
            continue
        row, name = int(data.rows[i]), str(data.table["sequence"][data.rows[i]])
        now = int(body["now"][row])
        known = data.item(i)["body_known"]
        track = data._open[name]
        span = slice(now - 30 + 1, now + SECOND * (args.rolls - 1) + FUTURE + 1)  # what gray/chain.py asks to be known: 2 s of past and the rolls
        if bool(known) and bool(track["body"]["valid"][span].all()) and bool(track["valid"][span].all()):
            kept.append(i)
    print(f"{len(kept)} of {len(picked)} held-out moments have a body for the whole stretch", flush=True)

    per_second = lambda values: " ".join(f"{values[:, s : s + SECOND].mean().item():6.1f}" for s in range(0, FUTURE, SECOND))  # noqa: E731
    results: dict[str, dict] = {"moments": len(kept)}
    settings = ((20, 20, 1.0, 1.0), (4, 4, 0.5, 1.0), (4, 4, 0.5, 0.5), (4, 4, 0.5, 0.3), (4, 4, 0.5, 0.0))  # head steps, body steps, head noise, body noise
    print("task            head: steps noise   body: steps noise | pelvis cm   yaw deg   latent   head joint to camera cm   facing deg   toes slide cm/s   lower toe above lowest cm")
    for task, clips in sets.items():
        batches = [to_device(collate([clips[i] for i in kept[start : start + args.batch]]), device) for start in range(0, len(kept), args.batch)]
        if task == "reconstruction":
            rows = [[], [], [], []]
            for batch in batches:
                head, truth = steer.anchored(batch)
                joints = decoder.joints(truth)
                slide, hover = feet(joints)
                rows[0].append((joints[:, :, HEAD_JOINT] - head[..., :3]).norm(dim=-1) * 100)
                rows[1].append(facing_gap(truth, head))
                rows[2].append(slide)
                rows[3].append(hover)
            gap, facing, slide, hover = (torch.cat(r) for r in rows)
            results["recorded"] = {"head_to_camera_cm": gap.mean().item(), "facing_deg": facing.mean().item(), "foot_slide_cm_s": slide.mean().item(), "foot_hover_cm": hover.mean().item(),
                                   "head_to_camera_cm_per_second": [gap[:, s : s + SECOND].mean().item() for s in range(0, FUTURE, SECOND)]}
            print(f"{'recorded body':15s} {'':38s} | {'':9s} {'':9s} {'':8s} {gap.mean().item():10.1f} {facing.mean().item():20.1f} {slide.mean().item():14.1f} {hover.mean().item():18.1f}", flush=True)
        for head_steps, body_steps, head_noise, body_noise in settings:
            generator = torch.Generator(device=device).manual_seed(args.seed)
            parts: dict[str, list] = {}
            for batch in batches:
                path, drawn = steer.sample(model, batch, stats, head_steps, body_steps, head_noise, body_noise, generator, amp)
                _true_head, truth = steer.anchored(batch)
                turn = torch.atan2(drawn[..., 34], drawn[..., 35]) - torch.atan2(truth[..., 34], truth[..., 35])
                joints = decoder.joints(drawn)
                slide, hover = feet(joints)
                for key, value in (("pelvis_cm", torch.hypot(drawn[..., 32] - truth[..., 32], drawn[..., 33] - truth[..., 33]) * 100),
                                   ("yaw_deg", torch.rad2deg(torch.atan2(torch.sin(turn), torch.cos(turn)).abs())),
                                   ("latent", (((drawn[..., :32] - truth[..., :32]) / stats["body_std"][:32]) ** 2).mean(-1)),
                                   ("head_to_camera_cm", (joints[:, :, HEAD_JOINT] - path[..., :3]).norm(dim=-1) * 100), ("facing_deg", facing_gap(drawn, path)),
                                   ("foot_slide_cm_s", slide), ("foot_hover_cm", hover)):
                    parts.setdefault(key, []).append(value)
            whole = {key: torch.cat(value) for key, value in parts.items()}
            row = {key: (value.mean().sqrt() if key == "latent" else value.mean()).item() for key, value in whole.items()}
            row |= {"pelvis_cm_per_second": [whole["pelvis_cm"][:, s : s + SECOND].mean().item() for s in range(0, FUTURE, SECOND)],
                    "head_to_camera_cm_per_second": [whole["head_to_camera_cm"][:, s : s + SECOND].mean().item() for s in range(0, FUTURE, SECOND)]}
            results[f"{task}: head {head_steps} steps noise {head_noise:g}, body {body_steps} steps noise {body_noise:g}"] = row
            print(f"{task:15s} {head_steps:11d} {head_noise:5.1f} {body_steps:13d} {body_noise:5.1f} | {row['pelvis_cm']:9.1f} {row['yaw_deg']:9.1f} {row['latent']:8.2f} {row['head_to_camera_cm']:10.1f} "
                  f"{row['facing_deg']:20.1f} {row['foot_slide_cm_s']:14.1f} {row['foot_hover_cm']:18.1f}     head joint to camera per second: {per_second(whole['head_to_camera_cm'])}", flush=True)
    (args.run / "body.json").write_text(json.dumps(results, indent=1))
    print(f"\nwrote {args.run / 'body.json'}", flush=True)


if __name__ == "__main__":
    main()
