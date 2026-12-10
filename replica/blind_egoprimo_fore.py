"""The EgoPriMo reimplementation in Replica with its forecasting task: it looks again (torch env).

    env/bin/python blind_egoprimo_fore.py --out runs/blind --every 30 [--seen 30] [--limit N]

blind_egoprimo.py runs its generation task: the first view and the sentence, 8 s at once. Here the model is also given what
it meets on the way, through the task it was trained on for that. Forecasting: the views and the head path of the first
part of an 8 s clip are shown (20 to 60 % of it in training), the body of the whole clip comes out.

    0 s          generation from the first view and the sentence; its first 2 s are walked
    then         every --every frames (15 per second): forecasting, shown the last --seen frames (default 30: 2 s) of the
                 walked camera path and the views rendered there; the frames after the shown part are walked

The model makes a body and no camera path. The camera rides on the head joint: at the start it is the start's camera; later
it keeps its offset from the head joint and turns with the hips (the line through the two hip joints). A forecast's body
is placed by its clip's frame (the camera pose at the clip's first frame, as in training) and then shifted on the floor so
that its head joint at the last shown frame is where the body walked so far has it: the model is not told the body it made
before, so without this the body would jump at every look.

Writes egoprimo_fore<every>[_seen<seen>].npz as blind_egoprimo.py does, with the camera's path as ``track`` (120 + 1 poses)
and ``made_at``, the frame each look was made at.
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

from blind_starts import Wide
from loop import Scene, camera_of, heading, place
from paths import LOCAL as L, REPO

D = L / "data"
sys.path.insert(0, str(L / "steer"))
sys.path.insert(0, str(L / "dinov3"))
sys.path.insert(0, str(REPO))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", type=Path, default=D / "runs/egoprimo")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--every", type=int, default=30, help="frames walked of each forecast (15 per second)")
    parser.add_argument("--seen", type=int, default=30, help="frames of the walked path shown to a forecast (training: 24 to 72)")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    import clip
    from dinov3.hub.backbones import dinov3_vits16
    from data.nymeria import to_actionplan as ap
    from egoprimo import root, train
    from egoprimo.model import EgoMotionDiT, ModelConfig
    from gray import frames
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
    T = train.TOKENS  # 120 tokens of 2 frames: 8 s
    assert 24 <= args.seen <= 72 and args.seen + args.every <= T

    @torch.no_grad()
    def token_of(pictures: np.ndarray) -> torch.Tensor:
        small = np.stack([np.asarray(Image.fromarray(p).resize((224, 224), Image.LANCZOS)) for p in pictures])
        images = torch.from_numpy(small).to(device).permute(0, 3, 1, 2).float() / 255.0
        return backbone.forward_features((images - mean) / std)["x_norm_clstoken"].float().half().float().cpu()

    @torch.no_grad()
    def sentence_of(sentence: str):
        tokens = clip.tokenize([sentence], truncate=True).to(device)
        x = words.token_embedding(tokens).type(words.dtype) + words.positional_embedding.type(words.dtype)
        x = words.ln_final(words.transformer(x.permute(1, 0, 2)).permute(1, 0, 2)).type(words.dtype)
        length = min(int(tokens.argmax(dim=-1)) + 1, train.MAX_TEXT)
        text, valid = torch.zeros(1, train.MAX_TEXT, model_config.text_dim), torch.zeros(1, train.MAX_TEXT, dtype=torch.bool)
        text[0, :length], valid[0, :length] = x[0, :length].float().cpu(), True
        return text, valid, words.encode_text(tokens).float().cpu()

    @torch.no_grad()
    def clip_of(image: torch.Tensor, head: torch.Tensor, shown: int, generation: bool, said, pose: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
        """One 8 s clip whose first frame has the camera at ``pose``: joints (240, 22, 3) and skinning matrices (240, 22, 3, 4) in the track's frame.
        ``shown``: how many leading frames of ``image`` (T, 384) and ``head`` (T, 9) the model is given (generation: the first image only)."""
        text, valid, vector = said
        batch = train.to_device({"motion": torch.zeros(1, T, model_config.latent_dim + model_config.root_dim), "image": image[None], "head": head[None],
                                 "has_text": torch.ones(1, dtype=torch.bool), "text": text, "sentence": vector, "text_valid": valid, "length": torch.full((1,), T),
                                 "image_ok": torch.ones(1, dtype=torch.bool), "head_ok": torch.ones(1, dtype=torch.bool), "alt": torch.zeros(1, dtype=torch.bool)}, device)
        position = torch.arange(T, device=device)[None]
        image_visible = position < (1 if generation else shown)
        head_visible = position < (0 if generation else shown)
        cond = train.conditions(batch, image_visible, head_visible, batch["has_text"])
        generator = torch.Generator(device=device).manual_seed(seed)
        x = torch.randn(batch["motion"].shape, generator=generator, device=device)
        for step in range(args.steps):  # as train.sample, with the shown part chosen here
            with torch.autocast("cuda", dtype=torch.bfloat16):
                velocity = model(x, torch.full((1,), step / args.steps, device=device), **cond)
            x = x + velocity.float() / args.steps
        channels = x[..., -root.ROOT_DIM:]
        smpl = decoder.to_smpl(decoder.codec.decode_with_root(x[..., :-root.ROOT_DIM] * decoder.sigma + decoder.mean, channels).cpu())
        start = channels[0, 0].float().cpu()
        skin = body.skin(smpl["poses"][0].double().numpy(), smpl["joints"][0, :, 0].double().numpy())
        skin = about_up(skin, float(torch.atan2(start[2], start[3])), *(start[:2] * root.POSITION_SCALE).tolist())
        skin = about_up(skin, heading(pose), float(pose[0]), float(pose[2]))
        return np.einsum("tjab,jb->tja", skin[..., :3], body.rest) + skin[..., 3], skin

    hips = lambda joints: math.atan2(joints[1, 2] - joints[2, 2], joints[1, 0] - joints[2, 0])  # noqa: E731  the direction of the line through the hips, about the vertical

    def camera_on(joints: np.ndarray, like: np.ndarray, like_joints: np.ndarray) -> np.ndarray:
        """The camera pose (9) on a body's joints (22, 3), keeping the offset and turn it has in ``like`` (9) on ``like_joints``."""
        turn = hips(joints) - hips(like_joints)
        offset = like.copy()
        offset[[0, 2]] -= like_joints[15, [0, 2]]
        pose = place(offset[None], turn, float(joints[15, 0]), float(joints[15, 2]))[0]
        pose[1] = float(np.clip(like[1] + joints[15, 1] - like_joints[15, 1], 1.0, 2.0))
        return pose

    count = min(len(starts["scene"]), args.limit or 10**9)
    joints_out, skin_out = np.zeros((count, 2 * T, 22, 3), np.float32), np.zeros((count, 2 * T, 22, 3, 4), np.float32)
    track_out, made_out = np.zeros((count, T + 1, 9), np.float32), []
    scene, renderer = None, None
    plans_out = []  # per start: every look's camera path over the rest of its clip (looks, T, 9), NaN past its end
    gaps, turns = [], []  # per forecast: head joint to the shown camera path, seen from above (per shown frame); the turn of the hips against the body before
    for i in range(count):
        name, pose0 = str(starts["scene"][i]), starts["pose"][i].astype(np.float64)
        if scene is None or scene.name != name:
            if renderer:
                renderer.close()
            scene, renderer = Scene(name), Wide(name)
        said = sentence_of(str(starts["sentence"][i]))
        first = token_of(starts["picture"][i][None])[0]
        image = torch.zeros(T, model_config.image_dim)
        image[0] = first
        joints, skin = clip_of(image, torch.zeros(T, model_config.head_dim), 1, True, said, pose0, args.seed * 100003 + i)
        track, tokens, made_at, plans = [pose0], [first], [0], []
        walked = 30  # tokens of the body kept so far; the camera of token k is track[k]
        fresh, ahead = list(range(1, walked)), joints[2::2]  # ``ahead``: the newest clip's body from the first token not yet walked, per token
        while True:
            plan, before, before_joints = [], track[-1], joints[2 * len(track) - 2]
            for now in ahead:  # the camera rides on the head joint, over all that this clip has left
                plan.append(camera_on(now, before, before_joints))
                before, before_joints = plan[-1], now
            plans.append(np.concatenate([np.stack(plan), np.full((T - len(plan), 9), np.nan)]))
            track += plan[: len(fresh)]
            tokens += list(token_of(np.stack([renderer(camera_of(track[k], scene.floor)) for k in fresh])))
            if walked >= T:
                break
            shown = min(args.seen, walked)  # at the first look only 2 s exist
            poses = np.stack(track[walked - shown : walked])
            head = torch.zeros(T, model_config.head_dim)
            head[:shown] = frames.anchor(torch.from_numpy(poses[None].astype(np.float32)), torch.zeros(1, dtype=torch.long))[0]
            image = torch.zeros(T, model_config.image_dim)
            image[:shown] = torch.stack(tokens[walked - shown : walked])
            new_joints, new_skin = clip_of(image, head, shown, False, said, poses[0], args.seed * 100003 + i + 7919 * len(made_at))
            gaps.append(np.linalg.norm(new_joints[: 2 * shown : 2, 15][:, [0, 2]] - poses[:, [0, 2]], axis=-1))  # does it follow the path it is shown?
            turns.append(abs((hips(new_joints[2 * shown - 2]) - hips(joints[2 * walked - 2]) + math.pi) % (2 * math.pi) - math.pi))
            shift = joints[2 * walked - 2, 15, [0, 2]] - new_joints[2 * shown - 2, 15, [0, 2]]  # head joint at the last shown token
            new_joints[..., 0] += shift[0]
            new_joints[..., 2] += shift[1]
            new_skin[..., 0, 3] += shift[0]
            new_skin[..., 2, 3] += shift[1]
            take = min(args.every, T - walked)
            ahead = new_joints[2 * shown :: 2]
            joints = np.concatenate([joints[: 2 * walked], new_joints[2 * shown : 2 * (shown + take)]])
            skin = np.concatenate([skin[: 2 * walked], new_skin[2 * shown : 2 * (shown + take)]])
            made_at.append(walked)
            fresh = list(range(walked, walked + take))
            walked += take
        joints_out[i], skin_out[i] = joints[: 2 * T], skin[: 2 * T]
        track_out[i] = np.stack(track + track[-1:])[: T + 1]
        made_out.append(made_at)
        plans_out.append(np.stack(plans))
        if (i + 1) % 24 == 0:
            print(f"{i + 1} of {count}", flush=True)
    if renderer:
        renderer.close()
    label = f"egoprimo_fore{args.every}" + (f"_seen{args.seen}" if args.seen != 30 else "")
    np.savez_compressed(args.out / f"{label}.npz", joints=joints_out, skin=skin_out, track=track_out, made_at=np.array(made_out), vertices=body.vertices.astype(np.float32),
                        faces=body.faces, joints4=body.joints4, weights4=body.weights4.astype(np.float32), fps=30)
    # for blind_render.py: plan p's step j is track[made_at[p] + 1 + j]
    np.savez_compressed(args.out / f"{label}_plans.npz", start=np.arange(count), made_at=np.maximum(np.array(made_out) - 1, 0), plans=np.stack(plans_out).astype(np.float32), track=track_out)
    travel = np.linalg.norm(np.diff(joints_out[:, :, 0, [0, 2]], axis=1), axis=-1).sum(1)
    step = np.linalg.norm(np.diff(joints_out[:, :, 0, [0, 2]], axis=1), axis=-1)
    joins = [2 * m - 1 for m in made_out[0][1:]]
    print(f"wrote {label}.npz; {len(made_out[0])} looks; pelvis travels {travel.mean():.2f} m on average in 8 s; pelvis step across a look {step[:, joins].mean() * 100:.1f} cm, elsewhere {np.median(step) * 100:.1f} cm (median); "
          f"head joint to the shown camera path {np.concatenate(gaps).mean() * 100:.0f} cm (first shown frame {np.mean([g[0] for g in gaps]) * 100:.0f}, last {np.mean([g[-1] for g in gaps]) * 100:.0f}); "
          f"hips turned against the body before, at the join: {np.degrees(np.median(turns)):.0f} degrees (median)")


if __name__ == "__main__":
    main()
