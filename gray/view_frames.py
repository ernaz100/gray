#!/usr/bin/env python3
"""Nymeria's pinhole views with their DINOv3 class token: the pairs the view decoder (gray/view_decoder.py) is trained on.

    python -m gray.view_frames --part 0 --parts 16          # every 16th recording, starting at the first
    python -m gray.view_frames --limit 600 <sequence id>    # a test: the first 600 video features of one recording

gray/pinhole.py turned every video frame into the 224 x 224 pinhole view and kept only DINOv3's class token of it. The
decoder learns to draw the view from that token, so it needs the views as well. This keeps every ``--every``-th frame
(10: 1.5 per second), not as pixels but in the latent space of Stable Diffusion's autoencoder, in which the decoder works:

    <out>/<id>/latent.npy    (n, 4, 28, 28) f16    the autoencoder's mean for the view, not yet scaled
    <out>/<id>/token.npy     (n, 384) f16          DINOv3's class token of the same view
    <out>/<id>/frame.npy     (n,) i32              which row of gray/pinhole.py's dino.npy (which video feature) each one is
    <out>/<id>/picture.npy   (m, 224, 224, 3) u8   the view itself for every ``--pictures``-th kept frame, to look at and to score against
    <out>/<id>/meta.json     location, whether it is held out (gray.moments.held_locations), counts, and two checks

Checks: the token against gray/pinhole.py's for the same frame (cosine near 1: the same frames and the same encoder),
and how well the autoencoder alone gives the stored pictures back (PSNR; the decoder cannot be sharper than this).

The helpers that turn a picture into a token or a latent and a latent into a picture are here too, for the decoder and
for replica/view_pairs.py, which writes the same files for rendered views.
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

from gray.features import CACHE
from gray.pinhole import FINE, IMAGE, STEER, VIEW, frames_of
from gray.rectify import SEQUENCES, calibration, lookup, mounting, rectify

OUT = Path("/ptmp/enazaren/gray/views")
VAE = Path(os.environ.get("GRAY_VAE", "/ptmp/enazaren/gray/weights/sd-vae-ft-mse"))  # stabilityai/sd-vae-ft-mse: 8 times smaller, 4 channels
SIDE = IMAGE // 8  # of the latent


def dino(device: str) -> torch.nn.Module:
    """DINOv3 ViT-S/16 as the feature cache was made with. On the cluster through STEER's loader; where only the DINOv3
    checkout and the weights are, set GRAY_DINOV3 (the checkout) and GRAY_DINOV3_WEIGHTS."""
    checkout = os.environ.get("GRAY_DINOV3")
    if checkout:
        sys.path.insert(0, checkout)
        from dinov3.hub.backbones import dinov3_vits16

        return dinov3_vits16(weights=os.environ["GRAY_DINOV3_WEIGHTS"]).to(device).eval().requires_grad_(False)
    sys.path.insert(0, str(STEER))
    from data.nymeria.ego_encoder import DINOV3_REPO, DINOV3_WEIGHTS, _load_dinov3

    return _load_dinov3(DINOV3_REPO, DINOV3_WEIGHTS).to(device).eval().requires_grad_(False)


def autoencoder(folder: Path, device: str) -> torch.nn.Module:
    from gray.autoencoder import load

    return load(folder, device)


@torch.no_grad()
def class_token(backbone: torch.nn.Module, pictures: torch.Tensor) -> torch.Tensor:
    """Pictures (B, 3, 224, 224), values 0 to 255 -> DINOv3's class token (B, 384)."""
    mean = torch.tensor([0.485, 0.456, 0.406], device=pictures.device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=pictures.device).view(1, 3, 1, 1)
    return backbone.forward_features((pictures.float() / 255 - mean) / std)["x_norm_clstoken"].float()


@torch.no_grad()
def to_latent(vae: torch.nn.Module, pictures: torch.Tensor) -> torch.Tensor:
    """Pictures (B, 3, 224, 224), values 0 to 255 -> the autoencoder's mean (B, 4, 28, 28), not scaled."""
    return vae.encode(pictures.float() / 127.5 - 1)


@torch.no_grad()
def to_picture(vae: torch.nn.Module, latents: torch.Tensor, batch: int = 64) -> torch.Tensor:
    """Latents (B, 4, 28, 28), not scaled -> pictures (B, 3, 224, 224), values 0 to 255."""
    return torch.cat([(vae.decode(latents[a : a + batch].float()).clamp(-1, 1) + 1) * 127.5 for a in range(0, len(latents), batch)])


def psnr(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Per picture, for values 0 to 255."""
    return 10 * torch.log10(255.0**2 / ((a.float() - b.float()) ** 2).flatten(1).mean(1).clamp_min(1e-6))


def write(folder: Path, latents: torch.Tensor, tokens: torch.Tensor, pictures: torch.Tensor, meta: dict, **more: np.ndarray) -> None:
    """One recording's (or scene's) files; meta.json last, as the sign that the folder is finished."""
    folder.mkdir(parents=True, exist_ok=True)
    arrays = {"latent": latents.half().numpy(), "token": tokens.half().numpy(), "picture": pictures.numpy(), **more}
    for name, array in arrays.items():
        np.save(folder / f"{name}.tmp.npy", array)
        (folder / f"{name}.tmp.npy").rename(folder / f"{name}.npy")
    (folder / "meta.json").write_text(json.dumps(meta, indent=1))


@torch.no_grad()
def encode(name: str, args, backbone, vae, held: set[str], device: str) -> dict:
    began = time.time()
    stored = np.load(args.pinhole / name / "dino.npy", mmap_mode="r")
    meta = json.loads((args.cache / name / "meta.json").read_text())
    count = len(stored) if args.limit is None else min(args.limit, len(stored))
    kept = math.ceil(count / args.every)
    sequence = args.videos / name
    lens, on_glasses = calibration(sequence)
    clockwise = bool(mounting(sequence, on_glasses)[0] > 0)
    where, done = None, 0
    latents, tokens, pictures, back = [], [], [], []
    for frames in frames_of(sequence / "preview_rgb.mp4", round(meta["video_fps"] / 15) * args.every, kept, args.batch):
        frames = frames.to(device).float()
        if where is None:
            where = lookup(lens, frames.shape[-1], clockwise, view=VIEW, wide=IMAGE * FINE, high=IMAGE * FINE).to(device).float()
        view = torch.nn.functional.avg_pool2d(rectify(frames, where), FINE)
        latent = to_latent(vae, view)
        tokens.append(class_token(backbone, view).cpu())
        latents.append(latent.cpu())
        shown = (torch.arange(done, done + len(view), device=device) % args.pictures) == 0
        if shown.any():
            pictures.append(view[shown].round().clamp(0, 255).byte().permute(0, 2, 3, 1).cpu())
            back.append(psnr(to_picture(vae, latent[shown]), view[shown]).cpu())
        done += len(view)
    if done != kept:
        raise RuntimeError(f"{name}: wanted {kept} frames, decoded {done}")
    tokens, frame = torch.cat(tokens), np.arange(kept, dtype=np.int32) * args.every
    same = torch.nn.functional.cosine_similarity(tokens, torch.from_numpy(np.array(stored[frame], dtype=np.float32)), dim=-1)
    result = {"sequence_id": name, "location": meta["location"], "held": meta["location"] in held, "kept": kept, "every": args.every,
              "pictures": args.pictures, "complete": args.limit is None or count == len(stored), "cosine_token_to_pinhole": float(same.mean()),
              "psnr_autoencoder": float(torch.cat(back).mean()), "seconds": round(time.time() - began)}
    write(args.out / name, torch.cat(latents), tokens, torch.cat(pictures), result, frame=frame)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("sequences", nargs="*", help="default: every recording that has pinhole features")
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--pinhole", type=Path, default=Path("/ptmp/enazaren/gray/pinhole"))
    parser.add_argument("--videos", type=Path, default=SEQUENCES)
    parser.add_argument("--vae", type=Path, default=VAE)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--every", type=int, default=10, help="keep every so many of the 15 video features per second")
    parser.add_argument("--pictures", type=int, default=50, help="keep the picture itself for every so many kept frames")
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1, help="do recordings part, part + parts, ... of the sorted list")
    parser.add_argument("--limit", type=int, default=None, help="only the first video features of each recording (a test)")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--redo", action="store_true")
    args = parser.parse_args()

    from gray.moments import held_locations

    if torch.version.hip:
        torch.backends.cuda.preferred_blas_library("cublas")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    backbone, vae = dino(device), autoencoder(args.vae, device)
    held = held_locations(args.cache)
    names = args.sequences or sorted(p.parent.name for p in args.pinhole.glob("*/dino.npy"))[args.part :: args.parts]
    print(f"{len(names)} recordings on {device}", flush=True)
    for i, name in enumerate(names):
        finished = args.out / name / "meta.json"
        if finished.exists() and not args.redo and json.loads(finished.read_text())["complete"]:
            continue
        r = encode(name, args, backbone, vae, held, device)
        print(f"{i + 1}/{len(names)} {name}: {r['kept']:,d} views in {r['seconds']} s{', held out' if r['held'] else ''}; token against the pinhole "
              f"features {r['cosine_token_to_pinhole']:.4f}, autoencoder {r['psnr_autoencoder']:.1f} dB", flush=True)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
