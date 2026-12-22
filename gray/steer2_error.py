#!/usr/bin/env python3
"""How far off steerv2 expects its own expected view to be: a small head on the frozen model.

    python -m gray.steer2_error --run <steerv2 run> [--steps 3000]

The expected view of a frame is one pass from pure noise. Its squared error against the camera's view differs from frame to
frame: small where the view can be foreseen, large where it cannot (round a corner). The head reads what the frame token
ends as in that same pass and gives the logarithm of the squared error per number to expect there. A mismatch divided by it
says how much further off the view is than it should be. The model is not changed. Trained along the recorded head path on
the training moments (N seen frames drawn as in training); scored on the 1,024 held-out moments. Writes <run>/error_head.pt
and <run>/error_head.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from gray import steer, steer2
from gray.common import to_device
from gray.moments import collate


def head_of(width: int) -> nn.Module:
    return nn.Sequential(nn.Linear(width, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 1))


def load(folder: Path, device: str) -> nn.Module:
    saved = torch.load(folder / "error_head.pt", map_location=device)
    head = head_of(saved["width"]).to(device)
    head.load_state_dict(saved["head"])
    return head.eval()


@torch.no_grad()
def one_pass(model, batch: dict, stats: dict, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Along the recorded head path: what the frame tokens end as, the squared error per number of the expected view, the unseen frames."""
    head, body, shown = steer.values(batch, stats)
    view = steer2.views_of(batch, stats)
    noise = lambda x: torch.randn(x.shape, generator=generator, device=x.device)  # noqa: E731
    clean = torch.ones_like(shown, dtype=torch.float32)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        expected = model(head, clean, noise(body), clean * 0, torch.where(shown[..., None], view, noise(view)), shown.float(), batch["text"], batch["text_valid"], batch["patches"])[2].float()
    return model.states.float(), ((expected - view) ** 2).mean(-1), ~shown


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    device = "cuda"
    model, stats, config = steer2.load(args.run, device)
    data = dict(listing=Path(config["moments"]), tracks=Path(config["tracks"]), images=Path(config["images"]), cache=Path(config["cache"]),
                patches=Path(config["patches"]), body=Path(config["body"]), text=config["text"])
    training = steer.Clips(**data, held=False, jitter=True)
    tasks = {task: steer.Clips(**data, held=True, seen=seen) for task, seen in steer.TASKS.items() if task in ("one", "some")}
    picked = np.random.default_rng(args.seed).permutation(len(tasks["one"]))[:1024].tolist()
    options = dict(batch_size=args.batch_size, num_workers=args.workers, collate_fn=collate)
    held = {task: list(DataLoader(Subset(clips, picked), **options)) for task, clips in tasks.items()}
    head = head_of(config["width"]).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 1e-3, total_steps=args.steps)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    step, losses = 0, []
    loader = DataLoader(training, shuffle=True, drop_last=True, persistent_workers=True, **options)
    while step < args.steps:
        for batch in loader:
            batch = to_device(batch, device)
            if not (batch["seen"] < steer.FRAMES).any():
                continue
            states, error, ahead = one_pass(model, batch, stats, generator)
            loss = ((head(states)[..., 0] - error.clamp_min(1e-4).log()) ** 2)[ahead].mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            schedule.step()
            losses.append(loss.item())
            step += 1
            if step % 500 == 0:
                print(f"step {step} | loss {np.mean(losses[-500:]):.4f}", flush=True)
            if step >= args.steps:
                break
    head.eval()
    result = {}
    for task, batches in held.items():
        said, was, far = [], [], []
        for batch in batches:
            batch = to_device(batch, device)
            states, error, ahead = one_pass(model, batch, stats, generator)
            with torch.no_grad():
                guess = head(states)[..., 0]
            distance = (torch.arange(steer.FRAMES, device=device)[None] - batch["seen"][:, None] + 1).expand_as(ahead)
            said.append(guess[ahead].cpu().numpy()), was.append(error.clamp_min(1e-4).log()[ahead].cpu().numpy()), far.append(distance[ahead].cpu().numpy())
        said, was, far = np.concatenate(said), np.concatenate(was), np.concatenate(far)
        by_frame = np.array([was[far == d].mean() for d in range(1, far.max() + 1)])  # what a clock would say: the mean at this distance ahead
        clock = by_frame[far - 1]
        explained = lambda guess: float(1 - ((was - guess) ** 2).mean() / was.var())  # noqa: E731
        within = float(np.corrcoef(said - clock, was - clock)[0, 1])
        result[task] = {"frames": int(len(was)), "explained_by_head": explained(said), "explained_by_distance_ahead": explained(clock), "correlation_beyond_distance": within,
                        "error_mean": float(np.exp(was).mean()), "error_after_dividing_spread": float(np.std(was - said)), "error_log_spread": float(was.std())}
        print(f"{steer.TASKS[task]:2d} frame(s) seen, held out: the head explains {explained(said):.2f} of the spread of the log error (the distance ahead alone {explained(clock):.2f}); "
              f"correlation with it at a given distance ahead {within:.2f}", flush=True)
    torch.save({"head": head.state_dict(), "width": config["width"]}, args.run / "error_head.pt")
    (args.run / "error_head.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
