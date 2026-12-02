"""Blind baselines in Replica, step 2a (torch env): the EgoPriMo reimplementation, given the first view and the sentence.

    env/bin/python blind_egoprimo.py --out runs/blind [--run data/runs/egoprimo] [--steps 50] [--seed 0]

Its generation task, as STEER's egoprimo/scene_worker.py prompts it: the DINOv3 class token of the first picture, the
sentence, no head path; the whole 8 s (240 frames at 30 per second) come out at once. Writes egoprimo.npz: per start the
22 joints (240, 22, 3) and the skinning matrices (240, 22, 3, 4) in the track's frame of loop.py (x, height above the
floor, z), and once the mesh they move (vertices, faces, joints4, weights4).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from gray_heading import heading  # the heading of loop.py without its models
from paths import LOCAL as L

D = L / "data"
sys.path.insert(0, str(L / "steer"))
sys.path.insert(0, str(L / "dinov3"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", type=Path, default=D / "runs/egoprimo")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch", type=int, default=72)
    args = parser.parse_args()
    import clip
    from dinov3.hub.backbones import dinov3_vits16
    from data.nymeria import to_actionplan as ap
    from egoprimo import root, train
    from egoprimo.model import EgoMotionDiT, ModelConfig
    from gray.scene_worker import Mesh, about_up

    device = "cuda"
    starts = np.load(args.out / "starts.npz")
    config = json.loads((args.run / "config.json").read_text())
    model_config = ModelConfig(**config["model"])
    model = EgoMotionDiT(model_config).to(device)
    model.load_state_dict(torch.load(args.run / "best.pt", map_location=device, weights_only=True)["model"])
    model.eval()
    decoder = train.Decoder(config["latent_mean"], config["latent_sigma"], device)
    body = Mesh(ap.MODEL, ap.rodrigues)
    backbone = dinov3_vits16(weights=str(D / "weights/dinov3_vits16.pth")).to(device).eval()
    words, _ = clip.load("ViT-L/14", device=device, download_root=str(D / "clip"))
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    pictures = np.stack([np.asarray(Image.fromarray(p).resize((224, 224), Image.LANCZOS)) for p in starts["picture"]])
    count = len(pictures)
    joints_out = np.zeros((count, 240, 22, 3), np.float32)
    skin_out = np.zeros((count, 240, 22, 3, 4), np.float32)
    for first in range(0, count, args.batch):
        rows = range(first, min(first + args.batch, count))
        size = len(rows)
        with torch.no_grad():
            images = torch.from_numpy(pictures[first : first + size]).to(device).permute(0, 3, 1, 2).float() / 255.0
            token = backbone.forward_features((images - mean) / std)["x_norm_clstoken"].float().half().float()
            image = torch.zeros(size, train.TOKENS, model_config.image_dim)
            image[:, 0] = token.cpu()
            text = torch.zeros(size, train.MAX_TEXT, model_config.text_dim)
            valid = torch.zeros(size, train.MAX_TEXT, dtype=torch.bool)
            said = torch.zeros(size, model_config.text_dim)
            for b, row in enumerate(rows):
                tokens = clip.tokenize([str(starts["sentence"][row])], truncate=True).to(device)
                x = words.token_embedding(tokens).type(words.dtype) + words.positional_embedding.type(words.dtype)
                x = words.ln_final(words.transformer(x.permute(1, 0, 2)).permute(1, 0, 2)).type(words.dtype)
                length = min(int(tokens.argmax(dim=-1)) + 1, train.MAX_TEXT)
                text[b, :length], valid[b, :length] = x[0, :length].float().cpu(), True
                said[b] = words.encode_text(tokens)[0].float().cpu()
        batch = train.to_device({"motion": torch.zeros(size, train.TOKENS, model_config.latent_dim + model_config.root_dim), "image": image,
                                 "head": torch.zeros(size, train.TOKENS, model_config.head_dim), "has_text": torch.ones(size, dtype=torch.bool),
                                 "text": text, "sentence": said, "text_valid": valid, "length": torch.full((size,), train.TOKENS), "image_ok": torch.ones(size, dtype=torch.bool),
                                 "head_ok": torch.ones(size, dtype=torch.bool), "alt": torch.zeros(size, dtype=torch.bool)}, device)
        sample = train.sample(model, batch, torch.ones(size, dtype=torch.long, device=device), args.steps, seed=args.seed + first, amp=True)
        channels = sample[..., -root.ROOT_DIM:]
        latents = sample[..., :-root.ROOT_DIM] * decoder.sigma + decoder.mean
        with torch.no_grad():
            smpl = decoder.to_smpl(decoder.codec.decode_with_root(latents, channels).cpu())
        for b, row in enumerate(rows):
            pose = starts["pose"][row]
            yaw = heading(pose)
            start = channels[b, 0].float().cpu()
            skin = body.skin(smpl["poses"][b].double().numpy(), smpl["joints"][b, :, 0].double().numpy())
            skin = about_up(skin, float(torch.atan2(start[2], start[3])), *(start[:2] * root.POSITION_SCALE).tolist())
            skin = about_up(skin, yaw, float(pose[0]), float(pose[2]))
            rest = body.rest  # (22, 3): a joint is where its own transform puts its rest position
            joints_out[row] = np.einsum("tjab,jb->tja", skin[..., :3], rest) + skin[..., 3]
            skin_out[row] = skin
        print(f"{first + size} of {count}", flush=True)
    np.savez_compressed(args.out / "egoprimo.npz", joints=joints_out, skin=skin_out, vertices=body.vertices.astype(np.float32), faces=body.faces,
                        joints4=body.joints4, weights4=body.weights4.astype(np.float32), fps=30)
    travel = np.linalg.norm(np.diff(joints_out[:, :, 0, [0, 2]], axis=1), axis=-1).sum(1)
    print(f"wrote egoprimo.npz; pelvis travels {travel.mean():.2f} m on average in 8 s, {np.median(travel):.2f} m median")


if __name__ == "__main__":
    main()
