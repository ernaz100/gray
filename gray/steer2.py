#!/usr/bin/env python3
"""steerv2: steerv1 whose frames also hold the view, the DINOv3 class token the camera shows there, generated with the body.

    python -m gray.steer2 --like <run folder of steerv1> --tiny 64 --steps 4000     # can it fit 64 moments?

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

Text, the grid of the last seen frame and the transformer are steerv1's. ``--tiny K`` trains on K training moments (window at
the sentence start) and scores on the same K.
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

from gray import steer
from gray.features import RATE, time_embedding
from gray.joint import level_embedding, to_device
from gray.moments import collate

VIEW = 384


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
        return self.head_out(hidden), self.body_out(hidden), self.view_out(hidden)


def views_of(batch: dict, stats: dict) -> torch.Tensor:
    return (batch["image"] - stats["image_mean"]) / stats["image_std"]


def flow_loss(model: Steer2, batch: dict, stats: dict, levels: steer.FrameLevels, text_drop: float = 0.0, generator: torch.Generator | None = None,
              amp: bool = False, weight: float = 1.0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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
    body_level = torch.where(head_step[:, None], 0.0, levels.draw(size, device))
    view_level = torch.where(shown, 1.0, body_level)  # a seen view is clean; an unseen one shares its frame's body level
    mix = lambda x, level: (1 - level[..., None]) * noise(x) + level[..., None] * x  # noqa: E731
    text_valid = batch["text_valid"] & (draw(size) >= text_drop)[:, None]
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        guess_head, guess_body, guess_view = model(mix(head, head_level), head_level, mix(body, body_level), body_level, mix(view, view_level), view_level,
                                                   batch["text"], text_valid, batch["patches"])
    made = (head_step[:, None] & ~shown).float()
    head_loss = (((guess_head.float() - head) ** 2).mean(-1) * made).sum() / made.sum().clamp_min(1)
    weights = levels.weights(body_level) * second[:, None]
    body_loss = (((guess_body.float() - body) ** 2).mean(-1) * weights).sum() / (second.sum() * body.shape[1]).clamp_min(1)
    ahead = (second[:, None] & ~shown).float()
    view_loss = (((guess_view.float() - view) ** 2).mean(-1) * weights * ahead).sum() / ahead.sum().clamp_min(1)
    nan = torch.full((), float("nan"), device=device)
    return (head_loss + body_loss + weight * view_loss, head_loss.detach() if head_step.any() else nan, body_loss.detach() if second.any() else nan,
            view_loss.detach() if ahead.any() else nan)


@torch.no_grad()
def sample(model: Steer2, batch: dict, stats: dict, head_steps: int = 20, body_steps: int = 20, head_noise: float = 1.0, body_noise: float = 1.0,
           generator: torch.Generator | None = None, amp: bool = False, text: tuple[torch.Tensor, torch.Tensor] | None = None) -> tuple[torch.Tensor, ...]:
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
    y, v = noise(body) * body_noise, torch.where(shown[..., None], view, noise(view) * body_noise)
    for step in range(body_steps):  # body and views along the finished head path
        level = torch.full_like(seen, step / body_steps)
        _, guess_body, guess_view = run(x, clean, y, level, v, torch.where(shown, 1.0, level))
        y = y + (guess_body - y) / (1 - step / body_steps) / body_steps
        v = torch.where(shown[..., None], view, v + (guess_view - v) / (1 - step / body_steps) / body_steps)
    back = lambda value: value * stats["image_std"] + stats["image_mean"]  # noqa: E731
    return x * stats["head_std"] + stats["head_mean"], y * stats["body_std"] + stats["body_mean"], back(v), back(expected)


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--like", type=Path, required=True, help="a steerv1 run folder: its config.json names the data")
    parser.add_argument("--tiny", type=int, default=64, help="train on this many training moments and score on the same")
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight", type=float, default=1.0, help="of the view's loss")
    parser.add_argument("--report-every", type=int, default=1000)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    device = "cuda"
    config = json.loads((args.like / "config.json").read_text())
    data = dict(listing=Path(config["moments"]), tracks=Path(config["tracks"]), images=Path(config["images"]), cache=Path(config["cache"]),
                patches=Path(config["patches"]), body=Path(config["body"]), text=config["text"])
    training = steer.Clips(**data, held=False)
    rows = np.random.default_rng(args.seed).permutation(len(training))
    rows = [int(r) for r in rows if bool(training[int(r)]["body_known"])][: args.tiny]
    fixed = {task: list(DataLoader(Subset(steer.Clips(**data, held=False, seen=seen), rows), batch_size=128, collate_fn=collate)) for task, seen in steer.TASKS.items()}
    going = np.asarray(training.table["going"], dtype=np.float32)
    levels = steer.FrameLevels()
    stats = {key: value.to(device) for key, value in torch.load(args.like / "last.pt", map_location="cpu")["stats"].items()}  # steerv1's, of the whole training set
    images = torch.cat([b["image"] for b in fixed["all"]]).flatten(0, 1)
    stats |= {"image_mean": images.mean(0).to(device), "image_std": images.std(0).clamp_min(1e-3).to(device)}
    model = Steer2(config["width"], config["layers"], config["heads"]).to(device)
    print(f"{len(rows)} moments, {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M parameters", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps))))
    loader = DataLoader(Subset(training, rows), batch_size=min(args.batch_size, len(rows)), shuffle=True, drop_last=True, collate_fn=collate)
    step, started, running, log = 0, time.time(), {}, []
    while step < args.steps:
        for batch in loader:
            parts = dict(zip(("loss", "head", "body", "view"), flow_loss(model, to_device(batch, device), stats, levels, 0.1, amp=True, weight=args.weight)))
            optimizer.zero_grad(set_to_none=True)
            parts["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            step += 1
            for name, value in parts.items():
                running.setdefault(name, []).append(value.item())
            if step % args.report_every == 0 or step == args.steps:
                mean = {name: float(np.nanmean(values)) for name, values in running.items()}
                running = {}
                result = steer.evaluate(model, fixed, stats, levels, going, device, 20, True, flow_loss=lambda *a, **k: flow_loss(*a, **k)[:3], sample=lambda *a, **k: sample(*a, **k)[:2])
                print(f"step {step} | loss head {mean['head']:.4f}, body {mean['body']:.4f}, view {mean['view']:.4f} | {time.time() - started:.0f} s\n{steer.report(result)}", flush=True)
                entry = {"step": step, **mean, **result}
                for task in ("one", "some"):
                    for recorded in (True, False):
                        r = views_report(model, fixed[task], stats, device, recorded)
                        entry |= {f"view_{task}_{'recorded' if recorded else 'generated'}_{k}": v for k, v in r.items()}
                        print(f"    views from {steer.TASKS[task]:2d} frame(s), along the {'recorded' if recorded else 'generated'} head path: one pass {r['one pass']:.3f}"
                              + ("" if recorded else f", sampled with the body {r['sampled']:.3f}") + f" (repeating the last seen view {r['last seen view']:.3f}, the average view 1.0), cosine {r['cosine']:.3f}", flush=True)
                log.append(entry)
            if step >= args.steps:
                break
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "log.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
