"""Blind baselines in Replica, our chain on the same starts (torch env).

    env/bin/python blind_ours.py --out runs/blind --mode once     # one look: the first view and the sentence, 5 s, as the baselines
    env/bin/python blind_ours.py --out runs/blind --mode loop     # looks again: every second a new view and a new 5 s plan, 8 s

``once``: the planner (head-v5, 4 steps, half the noise) is given the frame at now and the sentence and nothing before; the
body model (motion-v1, 4 steps, noise 0.3) generates the body along that head path without a past body. 5 s, made once.

``loop``: as loop.py, but no step is refused: the first second of each plan is walked as planned, wherever it goes, so that
the result can be held against the scan by the same rule as the baselines'. The camera's view is drawn at every frame and
the planner sees up to 2 s of them. The body is then generated along the walked head path: 5 s without a past body, and
from 3 s on once more with its own 2 s before as the past.

Writes ours_once.npz / ours_loop.npz: joints (N, T, 22, 3) and skinning matrices (N, T, 22, 3, 4) at 30 per second in the
track's frame (x, height above the floor, z), and the head path.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from blind_starts import Wide
from loop import RATE, Scene, camera_of, heading, place
from paths import LOCAL as L, REPO

D = L / "data"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(L / "dinov3"))
sys.path.insert(0, str(L / "steer"))
from gray import frames, head, motion  # noqa: E402
from gray.moments import FUTURE, HISTORY  # noqa: E402
from gray.scene_worker import Mesh, Text, about_up  # noqa: E402

NOW = HISTORY - 1


def root_to_world(root: torch.Tensor, pose: torch.Tensor) -> torch.Tensor:
    """Root channels (B, T, 4) in the frame anchored at ``pose`` (B, 9) -> the track's frame: the inverse of frames.anchor_root."""
    yaw = frames.heading(pose[:, 3:])
    c, s = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
    return torch.stack([c * root[..., 0] - s * root[..., 1] + pose[:, None, 0], s * root[..., 0] + c * root[..., 1] + pose[:, None, 2],
                        root[..., 2] * c + root[..., 3] * s, root[..., 3] * c - root[..., 2] * s], dim=-1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=["once", "loop"], required=True)
    parser.add_argument("--seconds", type=int, default=8, help="loop: how long")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    from data.nymeria import to_actionplan as ap
    from dinov3.hub.backbones import dinov3_vits16
    from egoprimo.codec import MotionCodec

    device = "cuda"
    starts = np.load(args.out / "starts.npz")
    count = min(len(starts["scene"]), args.limit or 10**9)
    planner, head_mean, head_std, _ = head.load(D / "runs/head-v5", device)
    body_model, stats, _ = motion.load(D / "runs/motion-v1", device)
    codec, mesh = MotionCodec().to(device), Mesh(ap.MODEL, ap.rodrigues)
    backbone = dinov3_vits16(weights=str(D / "weights/dinov3_vits16.pth")).to(device).eval()
    words = Text(device, D / "clip")
    norm_mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    norm_std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def encode(pictures: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """(N, 224, 224, 3) 0..255 -> class token (N, 384), grid (N, 49, 384)."""
        f = backbone.forward_features((torch.from_numpy(np.asarray(pictures, dtype=np.float32)).to(device).permute(0, 3, 1, 2) / 255 - norm_mean) / norm_std)
        grid = torch.nn.functional.avg_pool2d(f["x_norm_patchtokens"].float().reshape(-1, 14, 14, 384).permute(0, 3, 1, 2), 2).flatten(2).permute(0, 2, 1)
        return f["x_norm_clstoken"].float(), grid

    def small(picture: np.ndarray) -> np.ndarray:
        return np.asarray(Image.fromarray(picture).resize((224, 224), Image.LANCZOS))

    def body_out(whole: torch.Tensor, pose: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """A body (T, 36) in the frame anchored at ``pose`` -> joints (2T, 22, 3) and skinning matrices (2T, 22, 3, 4) in the track's frame."""
        whole = whole[None].float()
        with torch.no_grad():
            smpl = ap.streamer272_to_smpl(codec.decode_with_root(whole[..., :32], whole[..., 32:]).cpu())
        start = whole[0, 0, 32:].cpu()
        skin = about_up(mesh.skin(smpl["poses"][0].double().numpy(), smpl["joints"][0, :, 0].double().numpy()), float(torch.atan2(start[2], start[3])), *start[:2].tolist())
        skin = about_up(skin, heading(pose), float(pose[0]), float(pose[2]))
        return np.einsum("tjab,jb->tja", skin[..., :3], mesh.rest) + skin[..., 3], skin

    length = 2 * FUTURE if args.mode == "once" else 2 * RATE * args.seconds
    joints_out, skin_out = np.zeros((count, length, 22, 3), np.float32), np.zeros((count, length, 22, 3, 4), np.float32)
    track_out = np.zeros((count, length // 2 + 1, 9), np.float32)
    checked = False
    scene, renderer = None, None
    for i in range(count):
        name, pose0 = str(starts["scene"][i]), starts["pose"][i].astype(np.float64)
        text = words(str(starts["sentence"][i]))
        generator = torch.Generator(device=device).manual_seed(args.seed * 100003 + i)
        token, grid = encode(small(starts["picture"][i])[None])
        valid = torch.ones(1, text.shape[0], dtype=torch.bool, device=device)
        still = torch.from_numpy(np.repeat(pose0[None], HISTORY + FUTURE, 0).astype(np.float32)).to(device)[None]
        nobody = {"body": torch.zeros(1, HISTORY + FUTURE, 36, device=device), "body_known": torch.zeros(1, dtype=torch.bool, device=device)}
        nobody["body"][..., 35] = 1.0
        first = {"pose": still, "image": token[:1].expand(HISTORY, -1)[None], "patches": grid[:1], "text": text[None], "text_valid": valid, **nobody}
        if args.mode == "once":
            path = head.sample(planner, first, head_mean, head_std, 4, generator, amp=True, history=1, temperature=0.5, poses=True)  # (1, 75, 9) anchored at now
            drawn = motion.sample(body_model, first, stats, 4, generator, True, False, 0.3, head=torch.cat([head.anchored(first)[:, :HISTORY], path], dim=1), history=1)
            joints_out[i], skin_out[i] = body_out(drawn[0], pose0)
            track_out[i] = np.concatenate([pose0[None], place(path[0].cpu().numpy().astype(np.float64), heading(pose0), pose0[0], pose0[2])])
        else:
            if scene is None or scene.name != name:
                if renderer:
                    renderer.close()
                scene, renderer = Scene(name), Wide(name)
            track, tokens, grids = [pose0], [token[0]], [grid[0]]
            for _second in range(args.seconds):
                known = min(len(track), HISTORY)
                past = np.stack(track[-known:])
                past = np.concatenate([np.repeat(past[:1], HISTORY - known, 0), past])
                image = torch.stack(tokens[-known:])
                image = torch.cat([image[:1].expand(HISTORY - known, -1), image])
                pose = torch.from_numpy(np.concatenate([past, np.repeat(past[-1:], FUTURE, 0)]).astype(np.float32)).to(device)
                batch = {"pose": pose[None], "image": image[None], "patches": grids[-1][None], "text": text[None], "text_valid": valid}
                plan = head.sample(planner, batch, head_mean, head_std, 4, generator, amp=True, history=known, temperature=0.5, poses=True)[0].cpu().numpy().astype(np.float64)
                plan = place(plan, heading(track[-1]), track[-1][0], track[-1][2])
                seen = []
                for step in range(RATE):
                    now = plan[step].copy()
                    now[1] = float(np.clip(now[1], 1.0, 2.0))
                    track.append(now)
                    seen.append(small(renderer(camera_of(now, scene.floor))))
                new_tokens, new_grids = encode(np.stack(seen))
                tokens += list(new_tokens)
                grids += list(new_grids)
            walked = torch.from_numpy(np.stack(track).astype(np.float32)).to(device)  # (1 + 15 s, 9)
            # the body along the walked head path: 5 s without a past body, then from 3 s on with its own 2 s before
            one = dict(first)
            one["pose"] = torch.cat([still[0, :HISTORY], walked[1 : FUTURE + 1]])[None]
            a = motion.sample(body_model, one, stats, 4, generator, True, False, 0.3, history=1)  # frames 1..75, anchored at the start
            start = torch.from_numpy(pose0.astype(np.float32)).to(device)[None]
            a_world = root_to_world(a[..., 32:], start)
            if not checked:
                back = frames.anchor_root(a_world, one["pose"], torch.full((1,), NOW, device=device))
                assert torch.allclose(back, a[..., 32:], atol=1e-3), float((back - a[..., 32:]).abs().max())
                checked = True
            whole = a
            at = 45  # the frame the second window is anchored at (3 s)
            if len(track) - 1 > FUTURE:
                ahead = walked[at + 1 : at + 1 + FUTURE]
                ahead = torch.cat([ahead, ahead[-1:].expand(FUTURE - len(ahead), -1)])
                two = {"pose": torch.cat([walked[at - HISTORY + 1 : at + 1], ahead])[None], "image": torch.stack(tokens[at - HISTORY + 1 : at + 1])[None], "patches": grids[at][None],
                       "text": text[None], "text_valid": valid, "body_known": torch.ones(1, dtype=torch.bool, device=device)}
                before = torch.cat([a[:, at - HISTORY : at, :32], a_world[:, at - HISTORY : at]], dim=-1)  # body of frames 16..45
                two["body"] = torch.cat([before, before[:, -1:].expand(-1, FUTURE, -1)], dim=1)
                b = motion.sample(body_model, two, stats, 4, generator, True, True, 0.3)  # frames 46..120, anchored at frame 45
                b_start = frames.anchor_root(root_to_world(b[..., 32:], walked[at][None]), one["pose"], torch.full((1,), NOW, device=device))
                whole = torch.cat([a[:, :at], torch.cat([b[..., :32], b_start], dim=-1)], dim=1)[:, : length // 2]
            joints_out[i], skin_out[i] = body_out(whole[0], pose0)
            track_out[i] = np.stack(track)[: length // 2 + 1]
        if (i + 1) % 24 == 0:
            print(f"{i + 1} of {count}", flush=True)
    if renderer:
        renderer.close()
    np.savez_compressed(args.out / f"ours_{args.mode}.npz", joints=joints_out, skin=skin_out, track=track_out, vertices=mesh.vertices.astype(np.float32), faces=mesh.faces,
                        joints4=mesh.joints4, weights4=mesh.weights4.astype(np.float32), fps=30)
    travel = np.linalg.norm(np.diff(joints_out[:, :, 0, [0, 2]], axis=1), axis=-1).sum(1)
    gap = np.linalg.norm(joints_out[:, 1::2, 15][:, :, [0, 2]] - track_out[:, 1:, [0, 2]], axis=-1).mean()
    print(f"wrote ours_{args.mode}.npz; pelvis travels {travel.mean():.2f} m on average in {length / 30:g} s; head joint to camera, seen from above {gap * 100:.0f} cm")


if __name__ == "__main__":
    main()
