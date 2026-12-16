#!/usr/bin/env python3
"""steerv1's model on UniEgoMotion's data (EE4D-Motion, from Ego-Exo4D), without a sentence: a row on the paper's own clips.

    python -m gray.steer_ee train --ee4d <data>/ee4d --save-dir <runs>/steer-ee-v1 --amp
    python -m gray.steer_ee write --run <runs>/steer-ee-v1 --ee4d <data>/ee4d --uem <folder> --out <folder> [--shape recorded]
    python eval/compute_3d_metrics.py --DATA_DIR <folder with uniegomotion/ee_val_gt_for_evaluation.pkl> --EXP_PATH <out> --EVAL_TASK recon   # UniEgoMotion's repository; also gen, fore
    python -m gray.as_uem table <out> --whole --rest

The model is gray/steer.py's (one transformer, flow matching, a head step or a body step per training sample, the head
path sampled first and the body along it) and so are its sizes and its training settings. The data is gray/ee4d.py's:
EE4D-Motion in our form at 15 frames a second (the body as 36 numbers from the frozen autoencoder, the camera pose, and
the DINOv2 class token UniEgoMotion ships, one every 0.2 s). What differs from steerv1, and why:

    window     120 frames (8 s), the length of UniEgoMotion's clips, so that its three tasks are one window each and
               nothing is chained. A window that reaches past the end of its segment is shorter: its missing frames are
               kept out of the model's view (attention) and out of the loss (``exists``), as in gray/flex.py. A quarter of
               the paper's 4,405 validation clips are shorter than 8 s.
    seen       N = 1 (15 %), every frame of the window (15 %), otherwise 2 up to 1 s before the window's end, at most 96
               (steerv1: at most 60 of 75)
    text       none: the data has no captions. The model keeps its text input and always gets its "no sentence" token.
    picture    per seen frame the class token (``--images``: "image" is UniEgoMotion's DINOv2, 1024 numbers). steerv1's
               7 x 7 grid of the last seen frame does not exist for these features: the "grid" is one cell, the class
               token of the last seen frame. With ``--images pinhole_dino3 --grids pinhole_grid`` (gray/ee4d_images.py, on
               Viper) the model reads what steerv1 reads: DINOv3 of the pinhole view and its 7 x 7 grid.
    wrists     not given (EgoForce is given them); no hands, no body shape, as all our models.

Nothing of gray/steer.py is changed: the model here is a subclass that takes ``exists``, and the loss and the sampler are
steer.py's with that mask. Poses are anchored at the last seen frame and standardized, as there.

**write**: the run on UniEgoMotion's validation clips, one window from the clip's first frame, with what each task gives
(reconstruction: every frame seen; forecasting: the first 2 s; generation: the first frame), written as its prediction
files with gray/as_uem.py's ``in_clip_frame`` (``--shape recorded``: with the recorded person's body shape, as
UniEgoMotion's own code writes its predictions). With ``--clips`` only the first clips, and their truth goes to
<out>/truth for the metric script.

Every ``--eval-every`` steps, on held-out windows of full length: the same report as gray/steer.py's (head path from 1
frame and from 30 frames against staying; the pelvis along the generated path; pelvis and pose latent with all frames seen).
Saved in the run folder: config.json, log.jsonl, last.pt (also every 1,000 steps, for chains of 1-hour jobs).
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from gray import ee4d, frames, steer
from gray.features import RATE, time_embedding
from gray.joint import level_embedding, to_device
from gray.moments import collate

FRAMES = 120  # 8 s at 15 per second: one clip of UniEgoMotion
LEAST = 30  # a window has at least this many real frames (2 s), as gray/ee4d.py's EeWindows
MOST = 96  # the most frames seen in a forecasting sample (steerv1: 60 of 75)
TASKS = {"one": 1, "some": 30, "all": FRAMES}  # the N of the three tasks: generation, forecasting, reconstruction


def draw_seen(count: int) -> int:
    """N for a training window with ``count`` real frames: 1 (15 %), all of them (15 %), otherwise 2 up to 1 s before the end."""
    u = float(torch.rand(1))
    most = min(MOST, count - int(RATE))
    return 1 if u < steer.ONE or (u >= steer.ONE + steer.ALL and most < 2) else count if u < steer.ONE + steer.ALL else int(torch.randint(2, most + 1, (1,)))


class EeClips(torch.utils.data.Dataset):
    """Windows of EE4D-Motion shaped like the items of steer.Clips: "pose" (120, 9) and "body" (120, 36) in the segment's ground
    frame, "image" (120, D), "patches" (cells, G) for the last seen frame, "seen", "exists" (which frames the segment has;
    the others repeat its last frame), "body_known", an empty text, "row" (the item's index).

    ``seen``: the N of every item, capped at the window's real frames; None draws it as in training.
    ``starts``: (segment, first frame) pairs in place of the regular grid. ``whole``: only windows with all 120 frames.
    ``images``, ``grids``: names of the feature files, gray_<split>_<name>.npy; without ``grids`` the one cell is the class token.
    """

    def __init__(self, folder: Path, split: str, seen: int | None = None, every: int = 15, jitter: bool = True, starts: list[tuple[int, int]] | None = None,
                 images: str = "image", grids: str | None = None, whole: bool = False) -> None:
        self.latent, self.pose, self.pelvis, self.yaw, self.image, self.names, self.start = ee4d.arrays(folder, split)
        if images != "image":
            self.image = np.load(folder / f"gray_{split}_{images}.npy", mmap_mode="r")
        self.grid = np.load(folder / f"gray_{split}_{grids}.npy", mmap_mode="r") if grids else None
        self.seen, self.every, self.jitter = seen, every, jitter and starts is None
        self.least = FRAMES if whole else LEAST
        if starts is None:
            starts = [(i, s) for i, count in enumerate(np.diff(self.start)) for s in range(0, int(count) - self.least + 1, every)]
        self.samples = np.array(starts, dtype=np.int64).reshape(-1, 2)  # an array, not a list of tuples: loader processes then share it

    @property
    def sizes(self) -> dict[str, int]:
        """What the model has to be built for: numbers per class token, cells of the grid, numbers per cell."""
        cells, grid_dim = (int(self.grid.shape[1]), int(self.grid.shape[2])) if self.grid is not None else (1, int(self.image.shape[1]))
        return {"image_dim": int(self.image.shape[1]), "cells": cells, "grid_dim": grid_dim}

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        segment, s = (int(v) for v in self.samples[index])
        a, b = int(self.start[segment]), int(self.start[segment + 1])
        if self.jitter:
            s = min(s + int(torch.randint(0, self.every, (1,))), max(b - a - self.least, 0))
        rows = a + s + np.arange(FRAMES)
        exists, rows = rows < b, np.minimum(rows, b - 1)
        count = int(exists.sum())
        seen = draw_seen(count) if self.seen is None else min(self.seen, count)
        last = int(rows[seen - 1])
        cells = self.grid[last] if self.grid is not None else self.image[last][None]
        return {"pose": torch.from_numpy(self.pose[rows].copy()), "image": torch.from_numpy(np.array(self.image[rows], dtype=np.float32)),
                "patches": torch.from_numpy(np.array(cells, dtype=np.float32)), "body": ee4d.body_rows(self.latent, self.pelvis, self.yaw, rows),
                "body_known": torch.tensor(True), "seen": torch.tensor(seen), "exists": torch.from_numpy(exists), "row": torch.tensor(index),
                "segment": torch.tensor(segment), "first": torch.tensor(s), "text": torch.zeros(0, 768)}


class SteerEe(steer.Steer):
    """steerv1's transformer for windows whose last frames may not exist: those are kept out of the attention."""

    def forward(self, *given: torch.Tensor, exists: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.hidden(*given, exists=exists)
        return self.head_out(hidden), self.body_out(hidden)

    def hidden(self, head: torch.Tensor, head_level: torch.Tensor, body: torch.Tensor, body_level: torch.Tensor, image: torch.Tensor, shown: torch.Tensor,
               text: torch.Tensor, text_valid: torch.Tensor, patches: torch.Tensor, exists: torch.Tensor | None = None) -> torch.Tensor:
        """As steer.Steer.hidden; exists (B, L): the frames the window has (all of them if None)."""
        size, length, device = head.shape[0], head.shape[1], head.device
        clock = self.time_in(time_embedding(torch.arange(length, device=device)[None] / RATE, self.width))
        tokens = (self.head_in(head) + self.head_level(level_embedding(head_level)) + self.body_in(body) + self.body_level(level_embedding(body_level))
                  + torch.where(shown[..., None], self.image_in(image) if self.frame_images else self.was_seen, self.no_image) + clock + self.kind[0])
        has_text = text_valid.any(dim=1)
        words = torch.where(has_text[:, None, None], self.text_in(text) + self.kind[1], self.no_text)
        valid = torch.where(has_text[:, None], text_valid, torch.arange(text.shape[1], device=device)[None] == 0)  # one placeholder token without text
        cells = self.patch_in(patches) + self.patch_where + self.kind[2]
        missing = torch.zeros(size, length, dtype=torch.bool, device=device) if exists is None else ~exists
        padding = torch.cat([missing, ~valid, torch.zeros(size, cells.shape[1], dtype=torch.bool, device=device)], dim=1)
        return self.norm(self.blocks(torch.cat([tokens, words.to(tokens.dtype), cells.to(tokens.dtype)], dim=1), src_key_padding_mask=padding)[:, :length])


def flow_loss(model: SteerEe, batch: dict, stats: dict, levels: steer.FrameLevels, text_drop: float = 0.0, generator: torch.Generator | None = None,
              amp: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """steer.flow_loss with frames that may not exist: they are not in the model's view and not in the loss."""
    head, body, shown = steer.values(batch, stats)
    exists = batch["exists"]
    size, device = head.shape[0], head.device
    draw = lambda *shape: torch.rand(*shape, generator=generator, device=device)  # noqa: E731
    known = batch["body_known"]
    head_step = (batch["seen"] < exists.sum(1)) & ((draw(size) < steer.HEAD_SHARE) | ~known)
    body_step = ~head_step & known
    head_level = torch.where(shown | ~head_step[:, None], 1.0, draw(size, 1))
    body_level = torch.where(head_step[:, None], 0.0, levels.draw(size, device))
    noise = lambda x: torch.randn(x.shape, generator=generator, device=device)  # noqa: E731
    mixed_head = (1 - head_level[..., None]) * noise(head) + head_level[..., None] * head
    mixed_body = (1 - body_level[..., None]) * noise(body) + body_level[..., None] * body
    text_valid = batch["text_valid"] & (draw(size) >= text_drop)[:, None]
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        guess_head, guess_body = model(mixed_head, head_level, mixed_body, body_level, batch["image"], shown, batch["text"], text_valid, batch["patches"], exists=exists)
    made = (head_step[:, None] & ~shown & exists).float()
    head_loss = (((guess_head.float() - head) ** 2).mean(-1) * made).sum() / made.sum().clamp_min(1)
    counted = (body_step[:, None] & exists).float()
    body_loss = (((guess_body.float() - body) ** 2).mean(-1) * levels.weights(body_level) * counted).sum() / counted.sum().clamp_min(1)
    nan = torch.full((), float("nan"), device=device)
    return head_loss + body_loss, head_loss.detach() if head_step.any() else nan, body_loss.detach() if body_step.any() else nan


@torch.no_grad()
def sample(model: SteerEe, batch: dict, stats: dict, head_steps: int = 20, body_steps: int = 20, head_noise: float = 1.0, body_noise: float = 1.0,
           generator: torch.Generator | None = None, amp: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """steer.sample with ``batch["exists"]``: the head poses (B, L, 9) and the body (B, L, 36), anchored at the last seen frame, in
    metres. Frames the window does not have come back as whatever the sampler left there: not to be used."""
    head, body, shown = steer.values(batch, stats)
    exists = batch["exists"]
    noise = lambda x: torch.randn(x.shape, generator=generator, device=x.device)  # noqa: E731
    run = lambda *given: model(*given, batch["image"], shown, batch["text"], batch["text_valid"], batch["patches"], exists=exists)  # noqa: E731
    x, blank, nothing = torch.where(shown[..., None], head, noise(head) * head_noise), noise(body), torch.zeros_like(shown, dtype=torch.float32)
    if not (shown | ~exists).all():
        for step in range(head_steps):  # the head path, with the body at pure noise
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                guess = run(x, torch.where(shown, 1.0, step / head_steps), blank, nothing)[0].float()
            x = torch.where(shown[..., None], head, x + (guess - x) / (1 - step / head_steps) / head_steps)  # the last step lands on the prediction
    y, clean = noise(body) * body_noise, torch.ones_like(nothing)
    for step in range(body_steps):  # the body along the finished head path
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            guess = run(x, clean, y, torch.full_like(nothing, step / body_steps))[1].float()
        y = y + (guess - y) / (1 - step / body_steps) / body_steps
    return x * stats["head_std"] + stats["head_mean"], y * stats["body_std"] + stats["body_mean"]


def build(config: dict) -> SteerEe:
    return SteerEe(config["width"], config["layers"], config["heads"], image_dim=config["image_dim"], cells=config["cells"], grid_dim=config["grid_dim"])


def load(folder: Path, device: str) -> tuple[SteerEe, dict, dict]:
    """A trained model from its run folder, the statistics of its values, and its configuration."""
    saved = torch.load(folder / "last.pt", map_location=device)
    model = build(saved["config"]).to(device)
    model.load_state_dict(saved["model"])
    return model.eval(), {key: value.to(device) for key, value in saved["stats"].items()}, saved["config"]


def train(args) -> None:
    torch.manual_seed(args.seed)
    if torch.version.hip:
        torch.backends.cuda.preferred_blas_library("cublas")
    hard = resource.getrlimit(resource.RLIMIT_NOFILE)[1]
    resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = args.amp and device == "cuda"

    sees = dict(images=args.images, grids=args.grids)
    training = EeClips(args.ee4d, "train", **sees)
    if args.limit:  # a test on few windows
        training.samples = training.samples[np.random.default_rng(args.seed).permutation(len(training))[: args.limit]]
    tasks = {task: EeClips(args.ee4d, "val", seen=seen, jitter=False, whole=True, **sees) for task, seen in TASKS.items()}
    count = len(tasks["one"])
    print(f"{len(training):,d} training windows, {count:,d} held-out windows of full length, device {device}; picture input {training.sizes}", flush=True)
    options = dict(batch_size=args.batch_size, num_workers=args.workers, persistent_workers=args.workers > 0, collate_fn=collate)
    picked = np.random.default_rng(args.seed).permutation(count)[: args.val_windows]
    held = {task: list(DataLoader(torch.utils.data.Subset(clips, picked.tolist()), **options)) for task, clips in tasks.items()}
    one = tasks["one"]
    going = np.zeros(count, dtype=np.float32)  # per held-out window: does the camera get 1 m or further from where it starts?
    for i in picked:
        segment, s = (int(v) for v in one.samples[i])
        path = one.pose[int(one.start[segment]) + s : int(one.start[segment]) + s + FRAMES][:, [0, 2]]
        going[i] = float(np.linalg.norm(path - path[:1], axis=1).max() >= 1.0)
    levels = steer.FrameLevels(FRAMES)
    print(f"noise levels per frame: drawn between {levels.density.min():.2f} and {levels.density.max():.2f} times as often as on average", flush=True)

    last = args.save_dir / "last.pt" if args.save_dir else None
    saved = torch.load(last, map_location=device) if args.resume and last and last.is_file() else None
    if saved:
        stats = {key: value.to(device) for key, value in saved["stats"].items()}
    else:
        some = torch.utils.data.Subset(training, np.random.default_rng(args.seed).permutation(len(training))[:2048].tolist())
        head, body = [], []
        for batch in DataLoader(some, batch_size=256, collate_fn=collate, num_workers=args.workers):
            h, b = steer.anchored(batch)
            head.append(h[batch["exists"]])
            body.append(b[batch["exists"]])
        head, body = torch.cat(head), torch.cat(body)
        stats = {"head_mean": head.mean(0), "head_std": head.std(0).clamp_min(1e-2), "body_mean": body.mean(0), "body_std": body.std(0).clamp_min(1e-2)}
        stats = {key: value.to(device) for key, value in stats.items()}

    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "step"} | training.sizes | {"model": "steer-ee", "frames": FRAMES}
    model = build(config).to(device)
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f} M parameters", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / args.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps))))
    step = 0
    if saved:
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        schedule.load_state_dict(saved["schedule"])
        step = saved["step"]
        print(f"resumed at step {step}", flush=True)
    if args.save_dir:
        args.save_dir.mkdir(parents=True, exist_ok=True)
        (args.save_dir / "config.json").write_text(json.dumps(config, indent=1))

    def save() -> None:
        if args.save_dir:
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "schedule": schedule.state_dict(), "step": step, "config": config,
                        "stats": {key: value.cpu() for key, value in stats.items()}}, last)

    loader = DataLoader(training, shuffle=True, drop_last=True, **options)
    running: dict[str, list[float]] = {"loss": [], "head": [], "body": []}
    started = time.time()
    model.train()
    while step < args.steps:
        for batch in loader:
            loss, head_loss, body_loss = flow_loss(model, to_device(batch, device), stats, levels, amp=amp)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            step += 1
            for name, value in (("loss", loss), ("head", head_loss), ("body", body_loss)):
                running[name].append(value.item())
            if args.log_every and step % args.log_every == 0:
                print(f"step {step} | loss {np.nanmean(running['loss'][-args.log_every:]):.4f} | {time.time() - started:.0f} s", flush=True)
            if step % args.eval_every == 0 or step == args.steps:
                mean = {name: float(np.nanmean(values)) for name, values in running.items()}
                running = {name: [] for name in running}
                result = steer.evaluate(model, held, stats, levels, going, device, args.sample_steps, amp, flow_loss=flow_loss, sample=sample)
                print(f"step {step} | loss {mean['loss']:.4f} (head {mean['head']:.4f}, body {mean['body']:.4f}) | held-out, 30 frames seen: {result['loss']:.4f} "
                      f"(head {result.get('head_loss', float('nan')):.4f}, body {result.get('body_loss', float('nan')):.4f}) | {time.time() - started:.0f} s\n{steer.report(result)}", flush=True)
                if args.save_dir:
                    with (args.save_dir / "log.jsonl").open("a") as handle:
                        handle.write(json.dumps({"step": step, "train_loss": mean["loss"], "train_head_loss": mean["head"], "train_body_loss": mean["body"], **result}) + "\n")
                save()
            elif step % args.save_every == 0:
                save()
            if step >= args.steps:
                break


def write(args) -> None:
    import smplx

    from gray.as_uem import in_clip_frame
    from gray.chain import Decoder

    if getattr(torch.version, "hip", None):
        torch.backends.cuda.preferred_blas_library("cublas")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = device == "cuda"
    model, stats, config = load(args.run, device)
    with open(args.uem / "ee_val_gt_for_evaluation.pkl", "rb") as handle:
        truth = pickle.load(handle)
    index = {str(name): i for i, name in enumerate(ee4d.arrays(args.ee4d, "val")[5])}
    keys = list(truth)[: args.clips]
    missing = [key for key in keys if key.rsplit("_start_", 1)[0] not in index]
    if missing:
        sys.exit(f"{len(missing)} clips are from segments that are not in {args.ee4d} (python -m gray.ee4d convert --split val), such as {missing[0]}")
    starts = [(index[key.rsplit("_start_", 1)[0]], int(key.rsplit("_start_", 1)[1]) * 3 // 2) for key in keys]  # a clip's frame k is our frame 1.5 k
    sees = dict(images=config.get("images", "image"), grids=config.get("grids"))
    clips = {task: EeClips(args.ee4d, "val", seen=TASKS[n], starts=starts, **sees) for task, n in (("recon", "all"), ("gen", "one"), ("fore", "some")) if task in args.tasks}
    decoder = Decoder(device)
    layer = smplx.SMPLXLayer(str(args.uem / "smplx"), gender="NEUTRAL", use_pca=True, num_pca_comps=12)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    records: dict[str, dict] = {task: {} for task in clips}
    for begin in range(0, len(keys), args.batch):
        some = keys[begin : begin + args.batch]
        for task, data in clips.items():
            batch = to_device(collate([data[i] for i in range(begin, begin + len(some))]), device)
            head, body = sample(model, batch, stats, args.steps, args.steps, args.head_noise, args.body_noise, generator, amp)
            exists, zero = batch["exists"], torch.zeros(len(some), dtype=torch.long, device=device)
            held = torch.minimum(torch.arange(FRAMES, device=device)[None], exists.sum(1, keepdim=True) - 1)  # past the clip's end the last real frame is held: the decoder sees no noise
            head, body = head.gather(1, held[..., None].expand(-1, -1, steer.HEAD)), body.gather(1, held[..., None].expand(-1, -1, steer.BODY))
            records[task] |= in_clip_frame(torch.cat([body[..., :32], frames.anchor_root(body[..., 32:], head, zero)], dim=-1), frames.anchor(head, zero), exists, some, truth,
                                           decoder, layer, recorded_shape=args.shape == "recorded")
        print(f"{begin + len(some):,d} of {len(keys):,d} clips", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    for task, record in records.items():
        with open(args.out / f"preds_ee4d_{task}.pkl", "wb") as handle:
            pickle.dump(record, handle)
    if args.clips:  # the metric script scores every clip of the truth it is given
        (args.out / "truth" / "uniegomotion").mkdir(parents=True, exist_ok=True)
        with open(args.out / "truth" / "uniegomotion" / "ee_val_gt_for_evaluation.pkl", "wb") as handle:
            pickle.dump({key: truth[key] for key in keys}, handle)
    print(f"wrote {args.out}: {len(keys):,d} clips; body shape: {args.shape}; sampling: {args.steps} steps, starting noise {args.head_noise:g} (head path) and {args.body_noise:g} (body)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    steps = parser.add_subparsers(dest="step", required=True)
    t = steps.add_parser("train")
    t.add_argument("--ee4d", type=Path, default=Path("/ptmp/enazaren/gray/ee4d"), help="folder of gray/ee4d.py: gray_train/, gray_val/ and the feature files")
    t.add_argument("--images", default="image", help="the class token per frame: image (UniEgoMotion's DINOv2), or pinhole_dino3, fisheye_dino3 (gray/ee4d_images.py)")
    t.add_argument("--grids", default=None, help="the grid of the last seen frame: pinhole_grid or fisheye_grid; without it the one cell is the class token")
    t.add_argument("--save-dir", type=Path)
    t.add_argument("--resume", action="store_true")
    t.add_argument("--steps", type=int, default=80000)
    t.add_argument("--batch-size", type=int, default=128)
    t.add_argument("--lr", type=float, default=2e-4)
    t.add_argument("--warmup", type=int, default=2000)
    t.add_argument("--width", type=int, default=512)
    t.add_argument("--layers", type=int, default=8)
    t.add_argument("--heads", type=int, default=8)
    t.add_argument("--eval-every", type=int, default=5000)
    t.add_argument("--save-every", type=int, default=1000)
    t.add_argument("--log-every", type=int, default=0, help="also print the running loss every so many steps (for a test)")
    t.add_argument("--val-windows", type=int, default=1024)
    t.add_argument("--sample-steps", type=int, default=20)
    t.add_argument("--limit", type=int, default=None, help="train on this many windows only (for a test)")
    t.add_argument("--amp", action="store_true")
    t.add_argument("--workers", type=int, default=16)
    t.add_argument("--seed", type=int, default=0)
    w = steps.add_parser("write")
    w.add_argument("--run", type=Path, required=True)
    w.add_argument("--ee4d", type=Path, required=True)
    w.add_argument("--uem", type=Path, required=True, help="ee_val_gt_for_evaluation.pkl and smplx/, as gray/as_uem.py")
    w.add_argument("--out", type=Path, required=True)
    w.add_argument("--tasks", nargs="+", default=["recon", "gen", "fore"], choices=("recon", "gen", "fore"))
    w.add_argument("--shape", choices=("average", "recorded"), default="average", help="the body shape the predictions are written with: the average one, or the clip's "
                   "recorded one, as UniEgoMotion's code writes its own predictions")
    w.add_argument("--steps", type=int, default=20)
    w.add_argument("--head-noise", type=float, default=1.0, help="starting noise of the head path (1: a full sample)")
    w.add_argument("--body-noise", type=float, default=1.0)
    w.add_argument("--clips", type=int, default=None, help="only the first clips (a test); their truth is written to <out>/truth")
    w.add_argument("--batch", type=int, default=128)
    w.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    {"train": train, "write": write}[args.step](args)


if __name__ == "__main__":
    main()
