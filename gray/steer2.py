#!/usr/bin/env python3
"""steerv2, a first test: steerv1 that also says what the camera will show along a head path (DINOv3 class token per frame).

    python -m gray.steer2 --like <run folder of steerv1> --tiny 64 --steps 3000     # can it fit 64 moments?

The idea (Gray's comparator): the model expects a view for every frame of its plan; when the camera then shows something
else, the plan was wrong. Here the expectation is one more output of steerv1's transformer:

    output   per frame the class token it expects (384, standardized) and how sure it is (a log variance per number)
    trained  in the body steps, where the head path is clean on every frame: Gaussian likelihood of the real class token
             on the frames that were not seen. Head steps and the body loss are steerv1's, unchanged.
    read     in one pass: head path clean, body at pure noise (a level the body steps contain), no sampling

``--tiny K`` trains on K training moments (window at the sentence start) and scores on the same K: a model that can carry
the task drives the head path from one frame, the body and the expectation to near zero error there.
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
from gray.joint import to_device
from gray.moments import collate


class Steer2(steer.Steer):
    def __init__(self, *args, image_dim: int = 384, **keywords) -> None:
        super().__init__(*args, image_dim=image_dim, **keywords)
        self.expect_out = nn.Linear(self.width, 2 * image_dim)

    def expect(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """-> the expected class token, standardized (B, L, 384), and the log variance of each number."""
        mean, spread = self.expect_out(hidden).float().chunk(2, dim=-1)
        return mean, spread.clamp(-6, 4)


def loss_of(model: Steer2, batch: dict, stats: dict, levels: steer.FrameLevels, text_drop: float = 0.0, weight: float = 1.0, amp: bool = False) -> dict[str, torch.Tensor]:
    """steerv1's loss (gray.steer.flow_loss) plus the expectation's on the unseen frames of the body steps."""
    head, body, shown = steer.values(batch, stats)
    size, device = head.shape[0], head.device
    known = batch["body_known"]
    head_step = (batch["seen"] < head.shape[1]) & ((torch.rand(size, device=device) < steer.HEAD_SHARE) | ~known)
    body_step = ~head_step & known
    head_level = torch.where(shown | ~head_step[:, None], 1.0, torch.rand(size, 1, device=device))
    body_level = torch.where(head_step[:, None], 0.0, levels.draw(size, device))
    mixed_head = (1 - head_level[..., None]) * torch.randn_like(head) + head_level[..., None] * head
    mixed_body = (1 - body_level[..., None]) * torch.randn_like(body) + body_level[..., None] * body
    text_valid = batch["text_valid"] & (torch.rand(size, device=device) >= text_drop)[:, None]
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        hidden = model.hidden(mixed_head, head_level, mixed_body, body_level, batch["image"], shown, batch["text"], text_valid, batch["patches"])
        guess_head, guess_body = model.head_out(hidden).float(), model.body_out(hidden).float()
    made = (head_step[:, None] & ~shown).float()
    head_loss = (((guess_head - head) ** 2).mean(-1) * made).sum() / made.sum().clamp_min(1)
    body_loss = (((guess_body - body) ** 2).mean(-1) * levels.weights(body_level) * body_step[:, None]).sum() / (body_step.sum() * body.shape[1]).clamp_min(1)
    mean, spread = model.expect(hidden)
    target = (batch["image"] - stats["image_mean"]) / stats["image_std"]
    ahead = (body_step[:, None] & ~shown).float()
    expect_loss = ((0.5 * (spread + (target - mean) ** 2 / spread.exp())).mean(-1) * ahead).sum() / ahead.sum().clamp_min(1)
    return {"loss": head_loss + body_loss + weight * expect_loss, "head": head_loss.detach(), "body": body_loss.detach(), "expect": expect_loss.detach()}


@torch.no_grad()
def expectation(model: Steer2, batches: list, stats: dict, device: str) -> dict[str, float]:
    """The expectation along the recorded head path, on the unseen frames: squared error per number in standardized units
    (1.0 is what always saying the average view gives), the same for repeating the last seen view, and error over variance."""
    model.eval()
    sums = np.zeros(5)
    for batch in batches:
        batch = to_device(batch, device)
        head, body, shown = steer.values(batch, stats)
        nothing = torch.zeros_like(shown, dtype=torch.float32)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hidden = model.hidden(head, nothing + 1, torch.randn_like(body), nothing, batch["image"], shown, batch["text"], batch["text_valid"], batch["patches"])
        mean, spread = model.expect(hidden)
        target = (batch["image"] - stats["image_mean"]) / stats["image_std"]
        last = target[torch.arange(len(target)), batch["seen"] - 1][:, None]
        ahead = (~shown).float()
        cosine = torch.nn.functional.cosine_similarity(mean * stats["image_std"] + stats["image_mean"], batch["image"], dim=-1)
        for k, value in enumerate((((mean - target) ** 2).mean(-1), ((last - target) ** 2).mean(-1), ((mean - target) ** 2 / spread.exp()).mean(-1), cosine)):
            sums[k] += float((value * ahead).sum())
        sums[4] += float(ahead.sum())
    model.train()
    return {"expected": sums[0] / sums[4], "last seen view": sums[1] / sums[4], "error over variance": sums[2] / sums[4], "cosine": sums[3] / sums[4]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--like", type=Path, required=True, help="a steerv1 run folder: its config.json names the data")
    parser.add_argument("--tiny", type=int, default=64, help="train on this many training moments and score on the same")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight", type=float, default=1.0, help="of the expectation's loss")
    parser.add_argument("--report-every", type=int, default=500)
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
            parts = loss_of(model, to_device(batch, device), stats, levels, 0.1, args.weight, amp=True)
            optimizer.zero_grad(set_to_none=True)
            parts["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            step += 1
            for name, value in parts.items():
                running.setdefault(name, []).append(value.item())
            if step % args.report_every == 0 or step == args.steps:
                mean = {name: float(np.mean(values)) for name, values in running.items()}
                running = {}
                result = steer.evaluate(model, fixed, stats, levels, going, device, 20, True)
                seen = {task: expectation(model, fixed[task], stats, device) for task in ("one", "some")}
                print(f"step {step} | loss head {mean['head']:.4f}, body {mean['body']:.4f}, expectation {mean['expect']:.4f} | {time.time() - started:.0f} s\n{steer.report(result)}", flush=True)
                for task, r in seen.items():
                    print(f"    expectation from {steer.TASKS[task]:2d} frame(s): error {r['expected']:.3f} (repeating the last seen view {r['last seen view']:.3f}, the average view 1.0), "
                          f"cosine {r['cosine']:.3f}, error over its own variance {r['error over variance']:.2f}", flush=True)
                log.append({"step": step, **mean, **result, **{f"expect_{task}_{k}": v for task, r in seen.items() for k, v in r.items()}})
            if step >= args.steps:
                break
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "log.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
