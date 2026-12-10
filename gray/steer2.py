#!/usr/bin/env python3
"""steerv2: steerv1 whose frames also hold the view, the DINOv3 class token the camera shows there, generated with the body.

    python -m gray.steer2 --like <run folder of steerv1> --save-dir <run folder> --resume      # the training, as steerv1's
    python -m gray.steer2 --like <run folder of steerv1> --tiny 64 --steps 4000 --eval-every 1000 --batch-size 64 --workers 0 --warmup 200   # can it fit 64 moments?

The idea (Gray's comparator): the model expects a view for every frame of its plan; when the camera then shows something
else, that is the mismatch on which to plan again. Design agreed 9 Dec 2026:

    a frame token   head pose (9), body (36) and view (384, standardized), each mixed with noise at a level of its own.
                    A seen frame has its head pose and its view clean; its body is noised like every frame's (the body is
                    never given as known, as in steerv1). Pure noise at level 0 stands for "no view".
    head step       steerv1's: the unseen head poses noised at one level; body and unseen views pure noise; loss on the head.
    second step     head path clean on all frames; the body noised on all frames with a level per frame, the view of an
                    unseen frame noised at that frame's body level; loss on the body of all frames and the view of the unseen.
    sampling        the head path, then body and views together along it. One pass from pure noise gives the average view
                    to expect at each frame, without sampling.
    not there       a stated uncertainty: a view that is hard to foresee (round a corner) is where new information arrives.

Text, the grid of the last seen frame, the transformer, the data and the schedule are steerv1's (80,000 steps of 128, shifted
window starts). Every ``--eval-every`` steps: steerv1's report on its 1,024 held-out moments, and the views.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from gray import frames, steer
from gray.features import RATE, time_embedding
from gray.joint import level_embedding, to_device
from gray.moments import collate

VIEW = 384
FLOOR = [row * 7 + column for row in (4, 5, 6) for column in (2, 3, 4)]  # of the 7 x 7 image grid: the lower middle, where the floor ahead is


def floor_of(grid: torch.Tensor) -> torch.Tensor:
    """An image grid (..., 49, 384) -> the mean of its lower-middle cells (..., 384): the view of steerv2-floor (gray/floor_views.py)."""
    return grid[..., FLOOR, :].mean(-2)


class Steer2(steer.Steer):
    def __init__(self, *args, **keywords) -> None:
        super().__init__(*args, **keywords)
        del self.image_in, self.no_image
        self.view_in, self.view_out = nn.Linear(VIEW, self.width), nn.Linear(self.width, VIEW)
        self.view_level = nn.Sequential(nn.Linear(256, self.width), nn.SiLU(), nn.Linear(self.width, self.width))

    def forward(self, head: torch.Tensor, head_level: torch.Tensor, body: torch.Tensor, body_level: torch.Tensor, view: torch.Tensor, view_level: torch.Tensor,
                text: torch.Tensor, text_valid: torch.Tensor, patches: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """head (B, L, 9), body (B, L, 36) and view (B, L, 384), each mixed with noise at its level (B, L); the rest as steerv1
        -> the clean head, body and view."""
        size, length, device = head.shape[0], head.shape[1], head.device
        clock = self.time_in(time_embedding(torch.arange(length, device=device)[None] / RATE, self.width))
        tokens = (self.head_in(head) + self.head_level(level_embedding(head_level)) + self.body_in(body) + self.body_level(level_embedding(body_level))
                  + self.view_in(view) + self.view_level(level_embedding(view_level)) + clock + self.kind[0])
        has_text = text_valid.any(dim=1)
        words = torch.where(has_text[:, None, None], self.text_in(text) + self.kind[1], self.no_text)
        valid = torch.where(has_text[:, None], text_valid, torch.arange(text.shape[1], device=device)[None] == 0)
        cells = self.patch_in(patches) + self.patch_where + self.kind[2]
        padding = torch.cat([torch.zeros(size, length, dtype=torch.bool, device=device), ~valid, torch.zeros(size, cells.shape[1], dtype=torch.bool, device=device)], dim=1)
        hidden = self.norm(self.blocks(torch.cat([tokens, words.to(tokens.dtype), cells.to(tokens.dtype)], dim=1), src_key_padding_mask=padding)[:, :length])
        self.states = hidden  # what the frame tokens end as, for a head read off them afterwards (gray/steer2_error.py)
        return self.head_out(hidden), self.body_out(hidden), self.view_out(hidden)


def views_of(batch: dict, stats: dict) -> torch.Tensor:
    return (batch["image"] - stats["image_mean"]) / stats["image_std"]


def flow_loss(model: Steer2, batch: dict, stats: dict, levels: steer.FrameLevels, text_drop: float = 0.0, generator: torch.Generator | None = None,
              amp: bool = False, weight: float = 1.0, expect: float = 0.0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The loss of a batch and its parts: the head steps', and the second steps' body and view (nan if the batch has none)."""
    head, body, shown = steer.values(batch, stats)
    view = views_of(batch, stats)
    size, device = head.shape[0], head.device
    draw = lambda *shape: torch.rand(*shape, generator=generator, device=device)  # noqa: E731
    noise = lambda x: torch.randn(x.shape, generator=generator, device=device)  # noqa: E731
    known = batch["body_known"]
    head_step = (batch["seen"] < head.shape[1]) & ((draw(size) < steer.HEAD_SHARE) | ~known)
    second = ~head_step & known
    head_level = torch.where(shown | ~head_step[:, None], 1.0, draw(size, 1))
    plain = second & (draw(size) < expect)  # the one-pass read, trained as such: body and unseen views at pure noise
    body_level = torch.where((head_step | plain)[:, None], 0.0, levels.draw(size, device))
    view_level = torch.where(shown, 1.0, body_level)  # a seen view is clean; an unseen one shares its frame's body level
    mix = lambda x, level: (1 - level[..., None]) * noise(x) + level[..., None] * x  # noqa: E731
    text_valid = batch["text_valid"] & (draw(size) >= text_drop)[:, None]
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        guess_head, guess_body, guess_view = model(mix(head, head_level), head_level, mix(body, body_level), body_level, mix(view, view_level), view_level,
                                                   batch["text"], text_valid, batch["patches"])
    made = (head_step[:, None] & ~shown).float()
    head_loss = (((guess_head.float() - head) ** 2).mean(-1) * made).sum() / made.sum().clamp_min(1)
    weights = torch.where(plain[:, None], 1.0, levels.weights(body_level)) * second[:, None]
    body_loss = (((guess_body.float() - body) ** 2).mean(-1) * weights).sum() / (second.sum() * body.shape[1]).clamp_min(1)
    ahead = (second[:, None] & ~shown).float()
    view_loss = (((guess_view.float() - view) ** 2).mean(-1) * weights * ahead).sum() / ahead.sum().clamp_min(1)
    nan = torch.full((), float("nan"), device=device)
    return (head_loss + body_loss + weight * view_loss, head_loss.detach() if head_step.any() else nan, body_loss.detach() if second.any() else nan,
            view_loss.detach() if ahead.any() else nan)


@torch.no_grad()
def sample(model: Steer2, batch: dict, stats: dict, head_steps: int = 20, body_steps: int = 20, head_noise: float = 1.0, body_noise: float = 1.0,
           generator: torch.Generator | None = None, amp: bool = False, text: tuple[torch.Tensor, torch.Tensor] | None = None,
           known_body: tuple[torch.Tensor, torch.Tensor] | None = None, states: bool = False) -> tuple[torch.Tensor, ...]:
    """One generated sample each, as gray.steer.sample: head poses and body in metres, anchored at the last seen frame; then the
    views (B, L, 384) as DINOv3 class tokens (the seen frames keep theirs), and the average view to expect per frame along the
    generated head path (one pass from pure noise)."""
    head, body, shown = steer.values(batch, stats)
    view = views_of(batch, stats)
    words, valid = (batch["text"], batch["text_valid"]) if text is None else text
    noise = lambda x: torch.randn(x.shape, generator=generator, device=x.device)  # noqa: E731
    seen = shown.float()

    def run(*given):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            return [g.float() for g in model(*given, words, valid, batch["patches"])]

    x, blank, hidden_view = torch.where(shown[..., None], head, noise(head) * head_noise), noise(body), torch.where(shown[..., None], view, noise(view))
    nothing, clean = torch.zeros_like(seen), torch.ones_like(seen)
    if not shown.all():
        for step in range(head_steps):  # the head path; body and unseen views are pure noise
            guess = run(x, torch.where(shown, 1.0, step / head_steps), blank, nothing, hidden_view, seen)[0]
            x = torch.where(shown[..., None], head, x + (guess - x) / (1 - step / head_steps) / head_steps)
    expected = torch.where(shown[..., None], view, run(x, clean, blank, nothing, hidden_view, seen)[2])
    ended = model.states.float()  # of the one pass that gave the expected views
    y, v = noise(body) * body_noise, torch.where(shown[..., None], view, noise(view) * body_noise)
    kept = torch.zeros_like(shown) if known_body is None else known_body[1]
    if known_body is not None:  # as gray.steer.sample: these frames of the body stay clean at level 1
        given = torch.cat([known_body[0][..., :32], frames.anchor_root(known_body[0][..., 32:], batch["pose"], batch["seen"] - 1)], dim=-1)
        y = torch.where(kept[..., None], (given - stats["body_mean"]) / stats["body_std"], y)
    for step in range(body_steps):  # body and views along the finished head path
        level = torch.full_like(seen, step / body_steps)
        _, guess_body, guess_view = run(x, clean, y, torch.where(kept, 1.0, level), v, torch.where(shown, 1.0, level))
        y = torch.where(kept[..., None], y, y + (guess_body - y) / (1 - step / body_steps) / body_steps)
        v = torch.where(shown[..., None], view, v + (guess_view - v) / (1 - step / body_steps) / body_steps)
    back = lambda value: value * stats["image_std"] + stats["image_mean"]  # noqa: E731
    out = (x * stats["head_std"] + stats["head_mean"], y * stats["body_std"] + stats["body_mean"], back(v), back(expected))
    return out + (ended,) if states else out


@torch.no_grad()
def views_report(model: Steer2, batches: list, stats: dict, device: str, recorded_path: bool) -> dict[str, float]:
    """The views on the unseen frames against the camera's: squared error per number in standardized units (always saying the
    average view gives 1.0). ``recorded_path``: along the recorded head path (the head is given), else along the generated one."""
    model.eval()
    generator, sums = torch.Generator(device=device).manual_seed(0), np.zeros(6)
    for batch in batches:
        batch = to_device(batch, device)
        given = dict(batch, seen=batch["seen"])
        shown = torch.arange(batch["pose"].shape[1], device=device)[None] < batch["seen"][:, None]
        if recorded_path:  # every head pose known: the first stage is skipped by marking all frames seen for it
            head, body, _ = steer.values(batch, stats)
            view, noise = views_of(batch, stats), lambda x: torch.randn(x.shape, generator=generator, device=device)  # noqa: E731
            seen, clean = shown.float(), torch.ones_like(shown, dtype=torch.float32)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                expected = model(head, clean, noise(body), clean * 0, torch.where(shown[..., None], view, noise(view)), seen, batch["text"], batch["text_valid"], batch["patches"])[2].float()
            sampled = None
        else:
            sampled, expected = sample(model, given, stats, 20, 20, generator=generator, amp=True)[2:]
            expected = (expected - stats["image_mean"]) / stats["image_std"]
            sampled = (sampled - stats["image_mean"]) / stats["image_std"]
        target = views_of(batch, stats)
        last = target[torch.arange(len(target)), batch["seen"] - 1][:, None]
        ahead = (~shown).float()
        error = lambda value: float((((value - target) ** 2).mean(-1) * ahead).sum())  # noqa: E731
        cosine = torch.nn.functional.cosine_similarity(expected * stats["image_std"] + stats["image_mean"], batch["image"], dim=-1)
        sums += [error(expected), error(last), error(sampled) if sampled is not None else 0.0, float((cosine * ahead).sum()), float(ahead.sum()), 0]
    model.train()
    return {"one pass": sums[0] / sums[4], "last seen view": sums[1] / sums[4], "sampled": sums[2] / sums[4], "cosine": sums[3] / sums[4]}


def load(folder: Path, device: str) -> tuple[Steer2, dict, dict]:
    """A trained steerv2 from its run folder, the statistics of its values, and its configuration."""
    saved = torch.load(folder / "last.pt", map_location=device)
    config = saved["config"]
    model = Steer2(config["width"], config["layers"], config["heads"]).to(device)
    model.load_state_dict(saved["model"])
    return model.eval(), {key: value.to(device) for key, value in saved["stats"].items()}, config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--like", type=Path, required=True, help="a steerv1 run folder: its config.json names the data")
    parser.add_argument("--images", type=Path, default=None, help="another folder of per-frame views in place of the class tokens (gray/floor_views.py: steerv2-floor)")
    parser.add_argument("--tiny", type=int, default=None, help="a fit test: train on this many training moments (window at the sentence start) and score on the same")
    parser.add_argument("--save-dir", type=Path, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--steps", type=int, default=80000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--warmup", type=int, default=2000)
    parser.add_argument("--weight", type=float, default=1.0, help="of the view's loss")
    parser.add_argument("--expect", type=float, default=0.0, help="share of the second steps with body and unseen views at pure noise: the one-pass read, trained directly")
    parser.add_argument("--eval-every", type=int, default=5000)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--val-moments", type=int, default=1024)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    device = "cuda"
    like = json.loads((args.like / "config.json").read_text())
    data = dict(listing=Path(like["moments"]), tracks=Path(like["tracks"]), images=args.images or Path(like["images"]), cache=Path(like["cache"]),
                patches=Path(like["patches"]), body=Path(like["body"]), text=like["text"])
    training = steer.Clips(**data, held=False, jitter=args.tiny is None)
    going = np.asarray(training.table["going"], dtype=np.float32)
    options = dict(batch_size=args.batch_size, num_workers=args.workers, persistent_workers=args.workers > 0, collate_fn=collate)
    if args.tiny:
        rows = np.random.default_rng(args.seed).permutation(len(training))
        picked = [int(r) for r in rows if bool(training[int(r)]["body_known"])][: args.tiny]
        tasks = {task: steer.Clips(**data, held=False, seen=seen) for task, seen in steer.TASKS.items()}
        train_set = Subset(training, picked)
    else:  # the held-out moments steerv1's training reported on
        tasks = {task: steer.Clips(**data, held=True, seen=seen) for task, seen in steer.TASKS.items()}
        picked = np.random.default_rng(args.seed).permutation(len(tasks["one"]))[: args.val_moments].tolist()
        train_set = training
    held = {task: list(DataLoader(Subset(clips, picked), **options)) for task, clips in tasks.items()}
    levels = steer.FrameLevels()

    last = args.save_dir / "last.pt" if args.save_dir else None
    saved = torch.load(last, map_location=device) if args.resume and last and last.is_file() else None
    if saved:
        stats = saved["stats"]
    else:  # head and body as steerv1 (the same 2,048 training samples), and the class token's over the same
        some = Subset(training, np.random.default_rng(args.seed).permutation(len(training))[:2048].tolist()) if not args.tiny else train_set
        head, body, image = [], [], []
        for batch in DataLoader(some, batch_size=256, collate_fn=collate, num_workers=args.workers):
            h, b = steer.anchored(batch)
            head.append(h)
            body.append(b[batch["body_known"]])
            image.append(batch["image"].flatten(0, 1))
        head, body, image = torch.cat(head), torch.cat(body), torch.cat(image)
        stats = {"head_mean": head.mean((0, 1)), "head_std": head.std((0, 1)).clamp_min(1e-2), "body_mean": body.mean((0, 1)), "body_std": body.std((0, 1)).clamp_min(1e-2),
                 "image_mean": image.mean(0), "image_std": image.std(0).clamp_min(1e-3)}
    stats = {key: value.to(device) for key, value in stats.items()}
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()} | {"model": "steer2", "sample_steps": 20} | {k: like[k] for k in ("width", "layers", "heads", "moments", "tracks", "images", "cache", "patches", "body", "text")} | ({"images": str(args.images), "view": "floor"} if args.images else {})
    model = Steer2(config["width"], config["layers"], config["heads"]).to(device)
    print(f"{len(train_set):,d} training moments, scored on {len(picked):,d} {'of them' if args.tiny else 'held-out moments'}; {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M parameters", flush=True)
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
                        "stats": {key: value.cpu() for key, value in stats.items()}}, str(last) + ".tmp")
            Path(str(last) + ".tmp").rename(last)

    loader = DataLoader(train_set, shuffle=True, drop_last=True, **(options | {"batch_size": min(args.batch_size, len(train_set))}))
    began, started, running = step, time.time(), {}
    model.train()
    while step < args.steps:
        for batch in loader:
            parts = dict(zip(("loss", "head", "body", "view"), flow_loss(model, to_device(batch, device), stats, levels, 0.1, amp=True, weight=args.weight, expect=args.expect)))
            optimizer.zero_grad(set_to_none=True)
            parts["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            step += 1
            for name, value in parts.items():
                running.setdefault(name, []).append(value.item())
            if step % 200 == 0 and step % args.eval_every:
                print(f"step {step} | {(step - began) / (time.time() - started):.2f} steps per second, evaluation included", flush=True)
            if step % args.eval_every == 0 or step == args.steps:
                mean = {name: float(np.nanmean(values)) for name, values in running.items()}
                running = {}
                result = steer.evaluate(model, held, stats, levels, going, device, 20, True, flow_loss=lambda *a, **k: flow_loss(*a, **k)[:3], sample=lambda *a, **k: sample(*a, **k)[:2])
                print(f"step {step} | loss head {mean['head']:.4f}, body {mean['body']:.4f}, view {mean['view']:.4f} | 30 frames seen: head {result.get('head_loss', float('nan')):.4f}, "
                      f"body {result.get('body_loss', float('nan')):.4f} | {time.time() - started:.0f} s\n{steer.report(result)}", flush=True)
                entry = {"step": step, **{f"train_{k}": v for k, v in mean.items()}, **result}
                for task in ("one", "some"):
                    for recorded in (True, False):
                        r = views_report(model, held[task], stats, device, recorded)
                        entry |= {f"view_{task}_{'recorded' if recorded else 'generated'}_{k}": v for k, v in r.items()}
                        print(f"    views from {steer.TASKS[task]:2d} frame(s), along the {'recorded' if recorded else 'generated'} head path: one pass {r['one pass']:.3f}"
                              + ("" if recorded else f", sampled with the body {r['sampled']:.3f}") + f" (repeating the last seen view {r['last seen view']:.3f}, the average view 1.0), cosine {r['cosine']:.3f}", flush=True)
                if args.save_dir:
                    with (args.save_dir / "log.jsonl").open("a") as handle:
                        handle.write(json.dumps(entry) + "\n")
                save()
            elif step % args.save_every == 0:
                save()
            if step >= args.steps:
                break


if __name__ == "__main__":
    main()
