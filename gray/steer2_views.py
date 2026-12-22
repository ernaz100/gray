#!/usr/bin/env python3
"""steerv2's views by how far ahead they are, on training and on held-out moments.

    python -m gray.steer2_views --run <steerv2 run> [--moments 1024]

Per moment and number of seen frames (1 and 30): the view of every unseen frame along the recorded head path, as one pass
from pure noise (the average view to expect) and as a sample (20 steps, the body generated with it), against the camera's.
Squared error per number in standardized units (always saying the average view gives 1.0), averaged over the frames
0 to 1 s, 1 to 2 s, 2 to 3 s and more than 3 s after the last seen one. Writes <run>/views.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from gray import steer, steer2
from gray.common import to_device

EDGES = (0, 15, 30, 45, 75)


@torch.no_grad()
def by_distance(model, batches: list, stats: dict, device: str) -> dict[str, list[float]]:
    generator = torch.Generator(device=device).manual_seed(0)
    sums, counts = np.zeros((3, len(EDGES) - 1)), np.zeros(len(EDGES) - 1)
    for batch in batches:
        batch = to_device(batch, device)
        head, body, shown = steer.values(batch, stats)
        target = steer2.views_of(batch, stats)
        noise = lambda x: torch.randn(x.shape, generator=generator, device=device)  # noqa: E731
        seen, clean = shown.float(), torch.ones_like(shown, dtype=torch.float32)
        run = lambda *given: model(*given, batch["text"], batch["text_valid"], batch["patches"])[2].float()  # noqa: E731
        with torch.autocast("cuda", dtype=torch.bfloat16):
            expected = run(head, clean, noise(body), clean * 0, torch.where(shown[..., None], target, noise(target)), seen)
            y, v, steps = noise(body), torch.where(shown[..., None], target, noise(target)), 20
            for step in range(steps):
                level = torch.full_like(seen, step / steps)
                _, guess_body, guess_view = [g.float() for g in model(head, clean, y, level, v, torch.where(shown, 1.0, level), batch["text"], batch["text_valid"], batch["patches"])]
                y = y + (guess_body - y) / (1 - step / steps) / steps
                v = torch.where(shown[..., None], target, v + (guess_view - v) / (1 - step / steps) / steps)
        last = target[torch.arange(len(target)), batch["seen"] - 1][:, None].expand_as(target)
        ahead = torch.arange(target.shape[1], device=device)[None] - (batch["seen"][:, None] - 1)  # frames after the last seen one
        for b in range(len(EDGES) - 1):
            inside = ((ahead > EDGES[b]) & (ahead <= EDGES[b + 1])).float()
            counts[b] += float(inside.sum())
            for row, value in enumerate((expected, v, last)):
                sums[row, b] += float((((value - target) ** 2).mean(-1) * inside).sum())
    rows = sums / np.maximum(counts, 1)
    return {"one pass": rows[0].tolist(), "sampled": rows[1].tolist(), "last seen view": rows[2].tolist()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--moments", type=int, default=1024)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    device = "cuda"
    model, stats, config = steer2.load(args.run, device)
    data = dict(listing=Path(config["moments"]), tracks=Path(config["tracks"]), images=Path(config["images"]), cache=Path(config["cache"]),
                patches=Path(config["patches"]) if config.get("patches") else None, body=Path(config["body"]), text=config["text"], t5=config.get("t5"))
    out = {"seconds ahead": ["0 to 1", "1 to 2", "2 to 3", "3 to 5"]}
    for label, is_held in (("training", False), ("held out", True)):
        for task, seen in (("one", 1), ("some", 30)):
            clips = steer.Clips(**data, held=is_held, seen=seen)
            picked = np.random.default_rng(0).permutation(len(clips))[: args.moments].tolist()
            batches = DataLoader(Subset(clips, picked), batch_size=128, num_workers=args.workers, collate_fn=steer.collate)
            out[f"{label}, {seen} seen"] = result = by_distance(model, batches, stats, device)
            print(f"{label}, {seen} frame(s) seen, by seconds ahead {out['seconds ahead']}:", flush=True)
            for name, values in result.items():
                print(f"    {name:15s}" + "  ".join(f"{v:.3f}" for v in values), flush=True)
    (args.run / "views.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
