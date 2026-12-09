#!/usr/bin/env python3
"""Is steerv1's head path error ambiguity or a poor fit? Several draws per moment, on training moments and on held-out ones.

    python -m gray.steer_draws --run <run folder> [--draws 8] [--moments 1024]

Per moment and number of seen frames (1 and 30) ``--draws`` head paths, 20 steps from full noise. Error of a path: the
distance to the recorded one seen from above, averaged over the unseen frames, in cm. Reported per set:

    one draw            the average draw (what the training report gives)
    best of the draws   the closest one: small if the recorded path lies within what the model draws
    mean of the draws   the error of their average path
    between two draws   how far two draws of the same moment are apart. A model whose draws are spread like the real
                        futures has "one draw" equal to this.

Writes <run>/draws.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from gray import steer
from gray.joint import to_device


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=8)
    parser.add_argument("--moments", type=int, default=1024)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    device = "cuda"
    model, stats, config = steer.load(args.run, device)
    data = dict(listing=Path(config["moments"]), tracks=Path(config["tracks"]), images=Path(config["images"]), cache=Path(config["cache"]),
                patches=Path(config["patches"]), body=Path(config["body"]), text=config["text"], t5=config.get("t5"))
    out = {}
    for label, is_held in (("training", False), ("held out", True)):
        for task in ("one", "some"):
            clips = steer.Clips(**data, held=is_held, seen=steer.TASKS[task])
            picked = np.random.default_rng(args.seed).permutation(len(clips))[: args.moments].tolist()
            going = np.asarray(clips.table["going"], dtype=bool)
            generator = torch.Generator(device=device).manual_seed(args.seed)
            rows = {"one draw": [], "best of the draws": [], "mean of the draws": [], "between two draws": [], "staying": [], "goes": []}
            for batch in DataLoader(Subset(clips, picked), batch_size=128, num_workers=args.workers, collate_fn=steer.collate):
                goes = torch.from_numpy(going[batch["row"].numpy()])
                batch = to_device(batch, device)
                true = steer.anchored(batch)[0][..., [0, 2]]
                made = (torch.arange(true.shape[1], device=device)[None] >= batch["seen"][:, None]).float()
                paths = torch.stack([steer.sample(model, batch, stats, 20, 1, generator=generator, amp=True)[0][..., [0, 2]] for _ in range(args.draws)])  # (D, B, L, 2)
                off = lambda a, b: ((a - b).norm(dim=-1) * made).sum(-1) / made.sum(-1) * 100  # noqa: E731
                each = torch.stack([off(p, true) for p in paths])  # (D, B)
                apart = torch.stack([off(paths[i], paths[j]) for i in range(args.draws) for j in range(i + 1, args.draws)])
                for name, value in (("one draw", each.mean(0)), ("best of the draws", each.min(0).values), ("mean of the draws", off(paths.mean(0), true)),
                                    ("between two draws", apart.mean(0)), ("staying", off(torch.zeros_like(true), true)), ("goes", goes.float())):
                    rows[name].append(value.cpu())
            rows = {name: torch.cat(values).numpy() for name, values in rows.items()}
            moving = rows.pop("goes") > 0
            out[f"{label}, from {steer.TASKS[task]} frame(s)"] = r = {name: [float(values.mean()), float(values[moving].mean())] for name, values in rows.items()}
            print(f"{label}, from {steer.TASKS[task]:2d} frame(s), {len(moving):,d} moments ({int(moving.sum())} go 1 m or further), cm, all / those that go:\n    "
                  + "; ".join(f"{name} {a:.1f} / {b:.1f}" for name, (a, b) in r.items()), flush=True)
    (args.run / "draws.json").write_text(json.dumps(out | {"draws": args.draws}, indent=1))


if __name__ == "__main__":
    main()
