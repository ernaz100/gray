#!/usr/bin/env python3
"""How well a steer model fits its training data: the report of training (gray/steer.py, ``evaluate``) on training moments and on held-out ones.

    python -m gray.steer_fit --run /ptmp/enazaren/gray/runs/steerv1 [--moments 1024]

Both sets are scored the same way: windows at the start of the sentence (no shifted start), one generated sample per
moment, 20 steps from full noise, the same seed. Writes <run>/fit.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from gray import steer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--moments", type=int, default=1024)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    device = "cuda"
    model, stats, config = steer.load(args.run, device)
    data = dict(listing=Path(config["moments"]), tracks=Path(config["tracks"]), images=Path(config["images"]), cache=Path(config["cache"]),
                patches=Path(config["patches"]) if config.get("patches") else None, body=Path(config["body"]), text=config["text"], t5=config.get("t5"),
                vjepa=Path(config["vjepa"]) if config.get("vjepa") else None)
    levels, out = steer.FrameLevels(), {}
    for label, is_held in (("training", False), ("held out", True)):
        tasks = {task: steer.Clips(**data, held=is_held, seen=seen) for task, seen in steer.TASKS.items()}
        count = len(tasks["one"])
        picked = np.random.default_rng(args.seed).permutation(count)[: args.moments].tolist()
        batches = {task: list(DataLoader(torch.utils.data.Subset(clips, picked), batch_size=128, num_workers=args.workers, collate_fn=steer.collate)) for task, clips in tasks.items()}
        going = np.asarray(tasks["one"].table["going"], dtype=np.float32)
        out[label] = steer.evaluate(model, batches, stats, levels, going, device, config["sample_steps"], True)
        print(f"{label}: {len(picked):,d} of {count:,d} moments; loss {out[label]['loss']:.4f} (head {out[label]['head_loss']:.4f}, body {out[label]['body_loss']:.4f})\n" + steer.report(out[label]), flush=True)
    (args.run / "fit.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
