"""Rendered Replica views with their DINOv3 class token: pairs for the view decoder, as gray/view_frames.py writes them for Nymeria.

    env/bin/python view_pairs.py --out <folder> [--per-scene 15000] [--test 600] [--scenes room_0 ...]

The decoder (gray/view_decoder.py) is to draw what steerv2 expects to see in the test apartments, so it has to know how a
rendered scan looks, and must not know the apartments themselves: a decoder that had seen them could draw their rooms from
memory, whatever the token says. So the nine scenes that are not test apartments (hotel_0, office_0 to 4, room_0 to 2) are
for training, and the nine test apartments are marked held out; their views are only scored and looked at.

Poses as free_probe.py: on walkable floor of the scene's main part, a real upright head pose with a random heading. The
view is drawn as the closed loop draws it (blind_starts.Wide, made 224 x 224). Per scene, in <out>/<scene>/:
latent.npy, token.npy, picture.npy (every ``--pictures``-th view of a training scene, every view of a test apartment),
pose.npy (n, 9; the head pose in the track's frame) and meta.json. A finished scene is skipped on a rerun.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from blind_starts import Wide
from free_probe import FIT
from loop import Scene, camera_of, place, upright_starts
from paths import LOCAL as L, REPO

D = L / "data"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-scene", type=int, default=15000, help="views per training scene")
    parser.add_argument("--test", type=int, default=600, help="views per test apartment, for scoring and looking only")
    parser.add_argument("--pictures", type=int, default=50, help="keep the picture itself for every so many views of a training scene")
    parser.add_argument("--scenes", nargs="*", default=None)
    parser.add_argument("--vae", type=Path, default=D / "weights/sd-vae-ft-mse")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    os.environ.setdefault("GRAY_DINOV3", str(L / "dinov3"))
    os.environ.setdefault("GRAY_DINOV3_WEIGHTS", str(D / "weights/dinov3_vits16.pth"))
    sys.path.insert(0, str(REPO))
    from gray.view_frames import autoencoder, class_token, dino, psnr, to_latent, to_picture, write

    device = "cuda"
    backbone, vae = dino(device), autoencoder(args.vae, device)
    real = upright_starts()
    tests = sorted(p.stem for p in (D / "replica_hab").glob("*apartment*.npz"))
    for name in args.scenes or FIT + tests:
        if (args.out / name / "meta.json").exists():
            continue
        began, held = time.time(), name in tests
        rng = np.random.default_rng([args.seed, sum(map(ord, name))])
        scene, renderer = Scene(name), Wide(name)
        spots = np.argwhere(scene.main & scene.free & (scene.clear >= 0.2))
        count, every = (args.test, 1) if held else (args.per_scene, args.pictures)
        latents, tokens, pictures, poses, back, batch = [], [], [], [], [], []

        def flush() -> None:
            view = torch.from_numpy(np.stack(batch)).to(device).permute(0, 3, 1, 2).float()
            first = len(poses) - len(batch)
            latent = to_latent(vae, view)
            latents.append(latent.cpu())
            tokens.append(class_token(backbone, view).cpu())
            shown = (torch.arange(first, len(poses), device=device) % every) == 0
            if shown.any():
                pictures.append(view[shown].byte().permute(0, 2, 3, 1).cpu())
                back.append(psnr(to_picture(vae, latent[shown], batch=16), view[shown]).cpu())  # 64 at once need 3 GB
            batch.clear()

        for row, col in spots[rng.integers(len(spots), size=count)]:
            xy = scene.origin + (np.array([col, row]) + rng.uniform(0, 1, 2)) * scene.cell
            pose = place(real[rng.integers(len(real))][None].astype(np.float64), rng.uniform(0, 2 * math.pi), xy[0], -xy[1])[0]
            batch.append(np.asarray(Image.fromarray(renderer(camera_of(pose, scene.floor))).resize((224, 224), Image.LANCZOS)))
            poses.append(pose)
            if len(batch) == 64:
                flush()
        if batch:
            flush()
        renderer.close()
        meta = {"scene": name, "location": name, "held": held, "kept": count, "pictures": every, "complete": True,
                "psnr_autoencoder": float(torch.cat(back).mean()), "seconds": round(time.time() - began)}
        write(args.out / name, torch.cat(latents), torch.cat(tokens), torch.cat(pictures), meta, pose=np.stack(poses).astype(np.float32))
        print(f"{name}: {count:,d} views in {meta['seconds']} s{', held out' if held else ''}; autoencoder {meta['psnr_autoencoder']:.1f} dB", flush=True)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
