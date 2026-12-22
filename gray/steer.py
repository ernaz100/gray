#!/usr/bin/env python3
"""steerv1: one model for the head path and the body, over the 5 s a sentence describes.

    python -m gray.steer --patches <data>/grids --save-dir <runs>/steerv1 --amp

A sample is the 75 frames (5 s at 15 per second) that begin where a narration sentence begins (a moment of gray/moments.py).
The model has seen the first N of them and produces the rest:

    N = 1          generation        one frame is seen                                15 % of the training samples
    N = 2 to 60    forecasting       the first frames are seen                        70 %
    N = 75         reconstruction    every frame is seen, only the body is produced   15 %

A seen frame has its head pose (clean) and its image (the DINOv3 class token); the 7 x 7 image grid is given once, for the
last seen frame. The body is never given: a robot's own past body is left for a later version.

One transformer reads one token per frame, the text tokens and the 49 grid tokens. A frame token is the sum of its head
pose (9), its body (36: the pose latent and the root path), the noise level of each, its image or a learned "no image", and its
time since the first frame. The model predicts the clean head pose and the clean body of every frame (flow matching with a
clean-value target; level 1 is clean, 0 is pure noise).

A training sample trains one part, so that the head path can never be read off a body that is cleaner than it:

    head step   the head poses that were not seen are noised, all at one level; the body is pure noise on every frame;
                the loss is on those head poses
                (--head-levels frames, steerv3: each of those head poses at its own level, as the body in the body step, so
                that a head pose given somewhere ahead, a waypoint, is something the model has been near; gray/waypoints.py)
    body step   every head pose is clean; the body is noised on every frame, each frame at its own level; the loss is on
                the body of all frames

Half of all samples are head steps (N = 75 is always a body step; a sample without motion capture is always a head step).
The body's levels per frame come from the sampler of ActionPlan (taken there from SRM, github.com/Chrixtar/SRM): a mean
level per sample, split at random over the frames, and loss weights that make every level count equally (``FrameLevels``).

Sampling runs the two parts in that order (``sample``): the head path with the body at pure noise, then the body along the
finished head path. All poses are in the frame anchored at the last seen frame (gray/frames.py) and standardized.

Every ``--eval-every`` steps, on held-out homes, one generated sample per moment:

    from 1 frame, from 30 frames    the head path against the recorded one on the frames not seen (cm on the ground), next to
                                    staying where the last seen frame is; the same on the moments that go 1 m or further; and
                                    the pelvis of the body generated along the generated head path (cm, all frames)
    all frames seen                 the pelvis (cm) and the pose latent (1.0 is what the average pose scores) of the generated
                                    body; for comparison the pelvis placed straight under the camera

Saved in the run folder: config.json, log.jsonl, last.pt (also every 1,000 steps, so a chain of 1-hour jobs loses little).
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import resource
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from gray import frames
from gray.common import CACHE, RATE, level_embedding, time_embedding, to_device
from gray.moments import EARLY, LATE, Moments, collate

FRAMES = 75
HEAD, BODY = 9, 36
ONE, ALL, MOST = 0.15, 0.15, 60  # shares of N = 1 and of N = all frames; otherwise N is 2 to MOST
HEAD_SHARE = 0.5 / (1 - ALL)  # of the samples that have a head path to produce, so that half of all samples are head steps
TASKS = {"one": 1, "some": 30, "all": FRAMES}  # the N the evaluation uses


class Clips(Moments):
    """The 75 frames from the start of a sentence on: poses, image features, body, and the image grid of the last seen frame.

    An item has "pose" (75, 9) and "body" (75, 36) in the track's ground frame, "image" (75, 384), "patches" (49, 384) the grid
    of frame ``seen`` - 1, "seen" (the N of this sample: drawn as in training if ``seen`` is None), "body_known", the text.
    """

    def __init__(self, *args, seen: int | None = None, vjepa: Path | None = None, **keywords) -> None:
        super().__init__(*args, **keywords)
        self.seen, self.vjepa = seen, vjepa
        if (self.patches is None and vjepa is None) or self.body is None:
            raise ValueError("steerv1 needs the image grids (gray/patches.py, or V-JEPA grids) and the body tracks (gray/body.py)")

    def item(self, index: int, shift: int = 0) -> dict[str, torch.Tensor]:
        row = int(self.rows[index])
        name, sentence, now = str(self.table["sequence"][row]), int(self.table["sentence"][row]), int(self.table["now"][row])
        if self.jitter:
            now += int(torch.randint(-EARLY, LATE + 1, (1,)))
        return self.window(name, sentence, now + shift, self.seen if self.seen is not None else draw_seen(), row)

    def window(self, name: str, sentence: int, now: int, seen: int, row: int = -1) -> dict[str, torch.Tensor]:
        """The 75 frames from frame ``now`` of recording ``name`` with the text of its sentence ``sentence`` and ``seen`` frames seen:
        an item for any window, also one that is not a moment of the list."""
        if name not in self._open:
            track = np.load(self.tracks / f"{name}.npz")
            text = (self.t5 if self.text == "t5" else self.cache) / name
            self._open[name] = {"pose": track["pose"], "valid": track["valid"], "image": np.load(self.images / name / "dino.npy", mmap_mode="r"),
                                "text": np.load(text / ("text_sentence.npy" if self.text == "sentence" else "text_tokens.npy"), mmap_mode="r"),
                                "length": np.load(text / "text_lengths.npy"), "body": dict(np.load(self.body / f"{name}.npz"))}
            if self.vjepa is not None:  # per moment a grid for each number of seen frames (V-JEPA grids)
                self._open[name] |= {"nows": np.load(self.vjepa / name / "nows.npy"), "grid": np.load(self.vjepa / name / "grids.npy", mmap_mode="r")}
            else:
                self._open[name] |= {"rows": np.load(self.patches / name / "rows.npy"), "grid": np.load(self.patches / name / "patches.npy", mmap_mode="r")}
        a = self._open[name]
        if self.vjepa is not None:
            moment = int(np.searchsorted(a["nows"], now))
            if moment >= len(a["nows"]) or a["nows"][moment] != now:
                raise KeyError(f"{name}, frame {now}: no moment starts here in {self.vjepa}")
            clips = a["grid"].shape[1]
            grid = a["grid"][moment, 0 if seen == 1 else min(seen // 2, clips - 1)]  # clip k: the first 2k frames; clip 0: one frame
        else:
            at = int(a["rows"][now + seen - 1])
            if at < 0:
                raise KeyError(f"{name}, frame {now + seen - 1}: no image grid in {self.patches}")
            grid = a["grid"][at]
        span, b = slice(now, now + FRAMES), a["body"]
        tensor = lambda values: torch.from_numpy(np.array(values, dtype=np.float32))  # noqa: E731
        body = np.concatenate([b["latent"][span], b["pelvis"][span][:, [0, 2]], np.sin(b["yaw"][span])[:, None], np.cos(b["yaw"][span])[:, None]], axis=1)
        known = len(body) == FRAMES and bool(b["valid"][span].all()) and bool(a["valid"][span].all())
        if len(body) < FRAMES:  # the motion capture ends before the track does
            body = np.concatenate([body, np.zeros((FRAMES - len(body), BODY), dtype=body.dtype)])
        return {"pose": tensor(a["pose"][span]), "image": tensor(a["image"][span]), "patches": tensor(grid), "body": tensor(np.nan_to_num(body)),
                "body_known": torch.tensor(known), "seen": torch.tensor(seen), "row": torch.tensor(row), "now": torch.tensor(now),
                "text": tensor(a["text"][sentence][None] if self.text == "sentence" else a["text"][sentence, : a["length"][sentence]])}


def draw_seen() -> int:
    """N for a training sample: 1 (15 %), all frames (15 %), otherwise 2 to 60."""
    u = float(torch.rand(1))
    return 1 if u < ONE else FRAMES if u < ONE + ALL else int(torch.randint(2, MOST + 1, (1,)))


class FrameLevels:
    """A noise level per frame, as ActionPlan draws them for its motion (its MotionTimeSampler, from SRM's time sampler).

    A mean level is drawn per sample, uniform in [0, 1]. Its sum over the frames is split between the two halves of the clip
    at random (a Beta that is narrow for long stretches and uniform for the last pairs), each half again, down to single
    frames; then the frames are shuffled. Every level stays in [0, 1] and their mean is the drawn one. Single levels are
    not uniform this way, so ``weights`` gives each the inverse of how often it is drawn (measured once from many draws).
    """

    def __init__(self, count: int = FRAMES, sharpness: float = 1.0, bins: int = 1000, draws: int = 20000) -> None:
        self.count, self.bins, self.betas = count, bins, {}
        self._prepare(count, sharpness)
        density = torch.histc(self.draw(draws, "cpu").flatten(), bins, min=0, max=1)
        self.density = density / density.mean()
        if self.density.min() < 1e-3:
            raise RuntimeError("some noise levels are hardly ever drawn; the loss weights would explode")

    def _prepare(self, count: int, sharpness: float) -> None:
        if count > 1 and count not in self.betas:
            a = float((count - 1 - count % 2) ** 1.05 * sharpness)
            self.betas[count] = torch.distributions.Beta(a, a)
            self._prepare(count // 2, sharpness)
            self._prepare(count - count // 2, sharpness)

    def _split(self, total: torch.Tensor, count: int) -> list[torch.Tensor]:
        if count == 1:
            return [total]
        half = count // 2
        most_first, most_second = total.clamp(max=half), total.clamp(max=count - half)
        least_first = (total - most_second).clamp(min=0)
        first = least_first + (most_first - least_first) * self.betas[count].sample((len(total),))
        return self._split(first, half) + self._split(total - first, count - half)

    def draw(self, size: int, device: str | torch.device) -> torch.Tensor:
        """(size, frames) levels in [0, 1]."""
        levels = torch.stack(self._split(torch.rand(size) * self.count, self.count), dim=1).clamp(0, 1)
        return levels.gather(1, torch.rand_like(levels).argsort(dim=1)).to(device)

    def weights(self, levels: torch.Tensor) -> torch.Tensor:
        return 1.0 / self.density.to(levels.device)[(levels * self.bins).long().clamp(0, self.bins - 1)]


class Steer(nn.Module):
    """A transformer over 75 frame tokens, the text tokens and the 49 cells of the image grid of the last seen frame."""

    def __init__(self, width: int = 512, layers: int = 8, heads: int = 8, text_dim: int = 768, image_dim: int = 384, cells: int = 49,
                 grid_dim: int | None = None, frame_images: bool = True) -> None:
        """``frame_images`` False (steerv1-vjepa): a seen frame has no image vector of its own, only a mark that it was seen;
        the grid (``cells`` of ``grid_dim`` numbers) is then the only picture input."""
        super().__init__()
        self.width, self.frame_images = width, frame_images
        grid_dim = grid_dim or image_dim
        self.head_in, self.body_in = nn.Linear(HEAD, width), nn.Linear(BODY, width)
        self.head_level = nn.Sequential(nn.Linear(256, width), nn.SiLU(), nn.Linear(width, width))
        self.body_level = nn.Sequential(nn.Linear(256, width), nn.SiLU(), nn.Linear(width, width))
        if frame_images:
            self.image_in = nn.Sequential(nn.LayerNorm(image_dim), nn.Linear(image_dim, width))
        else:
            self.was_seen = nn.Parameter(torch.randn(width) * 0.02)
        self.no_image = nn.Parameter(torch.randn(width) * 0.02)
        self.time_in = nn.Linear(width, width)
        self.kind = nn.Parameter(torch.randn(3, width) * 0.02)  # frame, text, image grid
        self.text_in = nn.Sequential(nn.LayerNorm(text_dim), nn.Linear(text_dim, width))
        self.no_text = nn.Parameter(torch.randn(width) * 0.02)
        self.patch_in = nn.Sequential(nn.LayerNorm(grid_dim), nn.Linear(grid_dim, width))
        self.patch_where = nn.Parameter(torch.randn(cells, width) * 0.02)
        layer = nn.TransformerEncoderLayer(width, heads, 4 * width, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.head_out, self.body_out = nn.Linear(width, HEAD), nn.Linear(width, BODY)

    def forward(self, *given: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """As ``hidden`` -> the clean head (B, L, 9) and body (B, L, 36)."""
        hidden = self.hidden(*given)
        return self.head_out(hidden), self.body_out(hidden)

    def hidden(self, head: torch.Tensor, head_level: torch.Tensor, body: torch.Tensor, body_level: torch.Tensor, image: torch.Tensor, shown: torch.Tensor,
               text: torch.Tensor, text_valid: torch.Tensor, patches: torch.Tensor) -> torch.Tensor:
        """head (B, L, 9) and body (B, L, 36), each mixed with noise at its level (B, L); image (B, L, 384) and shown (B, L), the
        frames that were seen; text (B, S, 768), text_valid (B, S); patches (B, 49, 384) -> what the frame tokens end as (B, L, width)."""
        size, length, device = head.shape[0], head.shape[1], head.device
        clock = self.time_in(time_embedding(torch.arange(length, device=device)[None] / RATE, self.width))
        tokens = (self.head_in(head) + self.head_level(level_embedding(head_level)) + self.body_in(body) + self.body_level(level_embedding(body_level))
                  + torch.where(shown[..., None], self.image_in(image) if self.frame_images else self.was_seen, self.no_image) + clock + self.kind[0])
        has_text = text_valid.any(dim=1)
        words = torch.where(has_text[:, None, None], self.text_in(text) + self.kind[1], self.no_text)
        valid = torch.where(has_text[:, None], text_valid, torch.arange(text.shape[1], device=device)[None] == 0)  # one placeholder token without text
        cells = self.patch_in(patches) + self.patch_where + self.kind[2]
        padding = torch.cat([torch.zeros(size, length, dtype=torch.bool, device=device), ~valid, torch.zeros(size, cells.shape[1], dtype=torch.bool, device=device)], dim=1)
        return self.norm(self.blocks(torch.cat([tokens, words.to(tokens.dtype), cells.to(tokens.dtype)], dim=1), src_key_padding_mask=padding)[:, :length])


def anchored(batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Head poses (B, L, 9) and body (B, L, 36) in the frame anchored at the last seen frame, in metres."""
    last = batch["seen"] - 1
    return frames.anchor(batch["pose"], last), torch.cat([batch["body"][..., :32], frames.anchor_root(batch["body"][..., 32:], batch["pose"], last)], dim=-1)


def values(batch: dict, stats: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The standardized head and body, and which frames were seen (B, L)."""
    head, body = anchored(batch)
    shown = torch.arange(head.shape[1], device=head.device)[None] < batch["seen"][:, None]
    return (head - stats["head_mean"]) / stats["head_std"], (body - stats["body_mean"]) / stats["body_std"], shown


def flow_loss(model: Steer, batch: dict, stats: dict, levels: FrameLevels, text_drop: float = 0.0, generator: torch.Generator | None = None,
              amp: bool = False, head_levels: str = "shared") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The loss of a batch, and its two parts: the head steps' and the body steps' (nan if the batch has none).

    ``head_levels``: in a head step the head poses not seen are noised all at one level ("shared") or each at its own ("frames")."""
    head, body, shown = values(batch, stats)
    size, device = head.shape[0], head.device
    draw = lambda *shape: torch.rand(*shape, generator=generator, device=device)  # noqa: E731
    known = batch["body_known"]
    head_step = (batch["seen"] < head.shape[1]) & ((draw(size) < HEAD_SHARE) | ~known)
    body_step = ~head_step & known
    ahead = levels.draw(size, device) if head_levels == "frames" else draw(size, 1)
    head_level = torch.where(shown | ~head_step[:, None], 1.0, ahead)
    body_level = torch.where(head_step[:, None], 0.0, levels.draw(size, device))
    noise = lambda x: torch.randn(x.shape, generator=generator, device=device)  # noqa: E731
    mixed_head = (1 - head_level[..., None]) * noise(head) + head_level[..., None] * head
    mixed_body = (1 - body_level[..., None]) * noise(body) + body_level[..., None] * body
    text_valid = batch["text_valid"] & (draw(size) >= text_drop)[:, None]
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        guess_head, guess_body = model(mixed_head, head_level, mixed_body, body_level, batch["image"], shown, batch["text"], text_valid, batch["patches"])
    made = (head_step[:, None] & ~shown).float()
    even = levels.weights(ahead) if head_levels == "frames" else 1.0  # every level counts equally, as for the body
    head_loss = (((guess_head.float() - head) ** 2).mean(-1) * made * even).sum() / made.sum().clamp_min(1)
    weight = levels.weights(body_level) * body_step[:, None]
    body_loss = (((guess_body.float() - body) ** 2).mean(-1) * weight).sum() / (body_step.sum() * body.shape[1]).clamp_min(1)
    nan = torch.full((), float("nan"), device=device)
    return head_loss + body_loss, head_loss.detach() if head_step.any() else nan, body_loss.detach() if body_step.any() else nan


@torch.no_grad()
def sample(model: Steer, batch: dict, stats: dict, head_steps: int = 20, body_steps: int = 20, head_noise: float = 1.0, body_noise: float = 1.0,
           generator: torch.Generator | None = None, amp: bool = False, text: tuple[torch.Tensor, torch.Tensor] | None = None,
           known_body: tuple[torch.Tensor, torch.Tensor] | None = None, known_head: tuple[torch.Tensor, torch.Tensor] | None = None,
           known_as: str = "clean") -> tuple[torch.Tensor, torch.Tensor]:
    """One generated sample each: the head poses (B, L, 9) and the body (B, L, 36), anchored at the last seen frame, in metres.

    ``known_body``: a body (B, L, 36) in the track's ground frame, as ``batch["body"]``, and the frames (B, L) on which it is
    kept: those stay clean at level 1 while the others are generated (training noises every frame at a level of its own, so
    clean frames among noisy ones are nothing new to the model). For handing a body over from the window before.

    ``known_head``: waypoints: head poses (B, L, 9) in the track's ground frame and the frames (B, L) on which they are given; the
    rest of the path is generated around them. ``known_as`` "clean": they stay as given, at level 1, while the others are
    generated. "shared": they are noised to the level the others are at in each step, for a model trained with one level for
    all; such a path need not go through them.

    The frames that were seen (``batch["seen"]``) keep their head poses; with every frame seen only the body is generated.
    ``head_noise``, ``body_noise``: the starting noise of each part is multiplied by this. ``text``: other text features and
    their mask in place of the batch's own.
    """
    if hasattr(model, "view_out"):  # steerv2: the same call, its views left out
        from gray import steer2

        if known_head is not None:
            raise NotImplementedError("waypoints are for gray/steer.py's models")
        return steer2.sample(model, batch, stats, head_steps, body_steps, head_noise, body_noise, generator, amp, text, known_body)[:2]
    head, body, shown = values(batch, stats)
    words, valid = (batch["text"], batch["text_valid"]) if text is None else text
    noise = lambda x: torch.randn(x.shape, generator=generator, device=x.device)  # noqa: E731
    run = lambda *given: model(*given, batch["image"], shown, words, valid, batch["patches"])  # noqa: E731
    x, blank, nothing = torch.where(shown[..., None], head, noise(head) * head_noise), noise(body), torch.zeros_like(shown, dtype=torch.float32)
    fixed, way = shown, torch.zeros_like(shown)
    if known_head is not None:
        way = known_head[1] & ~shown
        point = (frames.anchor(torch.cat([batch["pose"], known_head[0]], dim=1), batch["seen"] - 1)[:, head.shape[1]:] - stats["head_mean"]) / stats["head_std"]
        if known_as == "clean":
            head, fixed = torch.where(way[..., None], point, head), shown | way
            x, way = torch.where(fixed[..., None], head, x), torch.zeros_like(shown)
    start = x
    if not shown.all():
        for step in range(head_steps):  # the head path, with the body at pure noise
            level = step / head_steps
            if way.any():
                x = torch.where(way[..., None], (1 - level) * start + level * point, x)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                guess = run(x, torch.where(fixed, 1.0, level), blank, nothing)[0].float()
            x = torch.where(fixed[..., None], head, x + (guess - x) / (1 - level) / head_steps)  # the last step lands on the prediction
    y, clean = noise(body) * body_noise, torch.ones_like(nothing)
    kept = torch.zeros_like(shown) if known_body is None else known_body[1]
    if known_body is not None:
        given = torch.cat([known_body[0][..., :32], frames.anchor_root(known_body[0][..., 32:], batch["pose"], batch["seen"] - 1)], dim=-1)
        given = (given - stats["body_mean"]) / stats["body_std"]
        y = torch.where(kept[..., None], given, y)
    for step in range(body_steps):  # the body along the finished head path
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            guess = run(x, clean, y, torch.where(kept, 1.0, step / body_steps))[1].float()
        y = torch.where(kept[..., None], y, y + (guess - y) / (1 - step / body_steps) / body_steps)
    return x * stats["head_std"] + stats["head_mean"], y * stats["body_std"] + stats["body_mean"]


@torch.no_grad()
def evaluate(model: Steer, held: dict[str, list], stats: dict, levels: FrameLevels, going: np.ndarray, device: str, steps: int, amp: bool,
             flow_loss=None, sample=None) -> dict[str, float]:
    """``held``: per task of TASKS the same held-out moments as batches; ``going``: per row of the list of moments, whether it goes 1 m or further.
    ``flow_loss``, ``sample``: another model's (gray/steer2.py), with the same arguments and first results as this module's."""
    flow_loss, sample = flow_loss or globals()["flow_loss"], sample or globals()["sample"]
    model.eval()
    generator = torch.Generator(device=device).manual_seed(0)
    sums: dict[str, list[float]] = {}

    def add(name: str, per_frame: torch.Tensor, counted: torch.Tensor) -> None:
        total = sums.setdefault(name, [0.0, 0.0])
        total[0] += float((per_frame * counted).sum())
        total[1] += float(counted.sum())

    for task, batches in held.items():
        for batch in batches:
            moves = torch.from_numpy(going[batch["row"].numpy()])
            batch = to_device(batch, device)
            if task == "some":
                loss, head_loss, body_loss = flow_loss(model, batch, stats, levels, generator=generator, amp=amp)
                for name, value in (("loss", loss), ("head_loss", head_loss), ("body_loss", body_loss)):
                    if torch.isfinite(value):
                        add(name, value, torch.ones((), device=device))
            head, body = sample(model, batch, stats, steps, steps, generator=generator, amp=amp)
            true_head, true_body = anchored(batch)
            shown = torch.arange(head.shape[1], device=device)[None] < batch["seen"][:, None]
            known = batch["body_known"][:, None].expand_as(shown).float()
            pelvis = (body[..., 32:34] - true_body[..., 32:34]).norm(dim=-1) * 100
            if task == "all":
                add("all_pelvis_cm", pelvis, known)
                add("all_under_camera_cm", (true_head[..., [0, 2]] - true_body[..., 32:34]).norm(dim=-1) * 100, known)
                latent = ((body[..., :32] - true_body[..., :32]) / stats["body_std"][:32]) ** 2
                add("all_latent", latent.mean(-1), known)
                continue
            made, off = (~shown).float(), (head[..., [0, 2]] - true_head[..., [0, 2]]).norm(dim=-1) * 100
            stay = true_head[..., [0, 2]].norm(dim=-1) * 100  # the last seen frame is the origin
            add(f"{task}_head_cm", off, made)
            add(f"{task}_stay_cm", stay, made)
            add(f"{task}_going_head_cm", off, made * moves.to(device)[:, None])
            add(f"{task}_going_stay_cm", stay, made * moves.to(device)[:, None])
            add(f"{task}_pelvis_cm", pelvis, known)
    model.train()
    result = {name: total / max(count, 1e-9) for name, (total, count) in sums.items()}
    result["all_latent"] = math.sqrt(result["all_latent"])
    return result


def report(r: dict[str, float]) -> str:
    lines = [f"    from {TASKS[task]:2d} frame(s): head {r[f'{task}_head_cm']:.1f} cm (staying {r[f'{task}_stay_cm']:.1f}), moments that go {r[f'{task}_going_head_cm']:.1f} cm "
             f"(staying {r[f'{task}_going_stay_cm']:.1f}), pelvis along the generated path {r[f'{task}_pelvis_cm']:.1f} cm" for task in ("one", "some")]
    lines.append(f"    all frames seen: pelvis {r['all_pelvis_cm']:.1f} cm (under the camera {r['all_under_camera_cm']:.1f}), pose latent {r['all_latent']:.3f}")
    return "\n".join(lines)


def build(config: dict) -> Steer:
    """The model of a configuration: with ``vjepa`` set, an 8 x 8 grid of 1024 numbers and no image vector per frame."""
    if config.get("vjepa") not in (None, "None"):
        return Steer(config["width"], config["layers"], config["heads"], cells=64, grid_dim=1024, frame_images=False)
    return Steer(config["width"], config["layers"], config["heads"])


def load(folder: Path, device: str) -> tuple[Steer, dict, dict]:
    """A trained model from its run folder, the statistics of its values, and its configuration."""
    saved = torch.load(folder / "last.pt", map_location=device)
    config = saved["config"]
    if config.get("model") == "steer2":  # steerv2 (gray/steer2.py): its own class; ``sample`` here hands over to its sampler
        from gray import steer2

        return steer2.load(folder, device)
    model = build(config).to(device)
    model.load_state_dict(saved["model"])
    return model.eval(), {key: value.to(device) for key, value in saved["stats"].items()}, config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--moments", type=Path, default=Path("/ptmp/enazaren/gray/moments/moments.npz"))
    parser.add_argument("--tracks", type=Path, default=Path("/ptmp/enazaren/gray/tracks"))
    parser.add_argument("--images", type=Path, default=Path("/ptmp/enazaren/gray/pinhole"))
    parser.add_argument("--body", type=Path, default=Path("/ptmp/enazaren/gray/body"))
    parser.add_argument("--patches", type=Path, default=None, help="folder of gray/patches.py --all: the image grid of every frame")
    parser.add_argument("--vjepa", type=Path, default=None, help="folder of V-JEPA grids: steerv1-vjepa, whose only picture input is the V-JEPA 2 grid "
                        "of the clip of the seen frames (no DINOv3; the starts are not shifted)")
    parser.add_argument("--fixed-starts", action="store_true", help="do not shift the start of a training window by -5 to +15 frames (the control for --vjepa)")
    parser.add_argument("--text", choices=("tokens", "sentence", "t5"), default="tokens", help="the sentence as CLIP's output per word piece, as CLIP's one sentence vector, or as T5's output per word piece (needs --t5)")
    parser.add_argument("--t5", type=Path, default=None, help="folder of T5 features, for --text t5")
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--save-dir", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--steps", type=int, default=80000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--warmup", type=int, default=2000)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--text-drop", type=float, default=0.1)
    parser.add_argument("--head-levels", choices=("shared", "frames"), default="shared", help="the noise on the head poses to be produced: one level for all of them, or one per frame as on the body (steerv3)")
    parser.add_argument("--eval-every", type=int, default=5000)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--val-moments", type=int, default=1024)
    parser.add_argument("--sample-steps", type=int, default=20)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    if torch.version.hip:
        torch.backends.cuda.preferred_blas_library("cublas")
    hard = resource.getrlimit(resource.RLIMIT_NOFILE)[1]
    resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = args.amp and device == "cuda"

    data = dict(listing=args.moments, tracks=args.tracks, images=args.images, cache=args.cache, patches=args.patches, body=args.body, text=args.text, t5=args.t5, vjepa=args.vjepa)
    training = Clips(**data, held=False, jitter=not (args.fixed_starts or args.vjepa))
    tasks = {task: Clips(**data, held=True, seen=seen) for task, seen in TASKS.items()}
    count = len(tasks["one"])
    print(f"{len(training):,d} training moments, {count:,d} held-out moments, device {device}", flush=True)
    options = dict(batch_size=args.batch_size, num_workers=args.workers, persistent_workers=args.workers > 0, collate_fn=collate)
    picked = np.random.default_rng(args.seed).permutation(count)[: args.val_moments].tolist()
    held = {task: list(DataLoader(torch.utils.data.Subset(clips, picked), **options)) for task, clips in tasks.items()}
    going = np.asarray(training.table["going"], dtype=np.float32)
    levels = FrameLevels()
    print(f"noise levels per frame: drawn between {levels.density.min():.2f} and {levels.density.max():.2f} times as often as on average", flush=True)

    last = args.save_dir / "last.pt" if args.save_dir else None
    saved = torch.load(last, map_location=device) if args.resume and last and last.is_file() else None
    if saved:
        stats = {key: value.to(device) for key, value in saved["stats"].items()}
    else:
        some = torch.utils.data.Subset(training, np.random.default_rng(args.seed).permutation(len(training))[:2048].tolist())
        head, body = [], []
        for batch in DataLoader(some, batch_size=256, collate_fn=collate, num_workers=args.workers):
            h, b = anchored(batch)
            head.append(h)
            body.append(b[batch["body_known"]])
        head, body = torch.cat(head), torch.cat(body)
        stats = {"head_mean": head.mean((0, 1)), "head_std": head.std((0, 1)).clamp_min(1e-2), "body_mean": body.mean((0, 1)), "body_std": body.std((0, 1)).clamp_min(1e-2)}
        stats = {key: value.to(device) for key, value in stats.items()}

    loss_of = functools.partial(flow_loss, head_levels=args.head_levels)
    model = build(vars(args)).to(device)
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
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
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
            loss, head_loss, body_loss = loss_of(model, to_device(batch, device), stats, levels, args.text_drop, amp=amp)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            step += 1
            for name, value in (("loss", loss), ("head", head_loss), ("body", body_loss)):
                running[name].append(value.item())
            if step % args.eval_every == 0 or step == args.steps:
                mean = {name: float(np.nanmean(values)) for name, values in running.items()}
                running = {name: [] for name in running}
                result = evaluate(model, held, stats, levels, going, device, args.sample_steps, amp, flow_loss=loss_of)
                print(f"step {step} | loss {mean['loss']:.4f} (head {mean['head']:.4f}, body {mean['body']:.4f}) | held-out, 30 frames seen: {result['loss']:.4f} "
                      f"(head {result.get('head_loss', float('nan')):.4f}, body {result.get('body_loss', float('nan')):.4f}) | {time.time() - started:.0f} s\n{report(result)}", flush=True)
                if args.save_dir:
                    with (args.save_dir / "log.jsonl").open("a") as handle:
                        handle.write(json.dumps({"step": step, "train_loss": mean["loss"], "train_head_loss": mean["head"], "train_body_loss": mean["body"], **result}) + "\n")
                save()
            elif step % args.save_every == 0:
                save()
            if step >= args.steps:
                break


if __name__ == "__main__":
    main()
