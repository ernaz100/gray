"""Small things every model and script here shares."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import torch

CACHE = Path(os.environ.get("GRAY_CACHE", "/ptmp/enazaren/nymeria/egoprimo_cache_all"))
RATE = 15.0  # tokens per second


def split(cache: Path, holdout: float, min_clock: float) -> tuple[list[tuple[str, int]], list[tuple[str, int]]]:
    """Training and held-out windows; every k-th location by name is held out, as in STEER's train.py."""
    sequences = json.loads((cache / "index.json").read_text())["sequences"]
    locations = sorted({m["location"] for m in sequences})
    every = max(2, round(1 / holdout))
    held = set(locations[every - 1 :: every])
    usable = [m for m in sequences if m["clock_gyro_correlation"] >= min_clock]
    train = [(m["sequence_id"], w) for m in usable if m["location"] not in held for w in range(m["windows"])]
    val = [(m["sequence_id"], w) for m in usable if m["location"] in held for w in range(m["windows"])]
    return train, val


def time_embedding(seconds: torch.Tensor, width: int) -> torch.Tensor:
    """(B, L) seconds from now -> (B, L, width) sines and cosines, periods from 16 s down to 1/8 s."""
    frequency = 2 * math.pi * 2 ** torch.linspace(-4, 3, width // 2, device=seconds.device)
    angle = seconds[..., None] * frequency
    return torch.cat([angle.sin(), angle.cos()], dim=-1)


def level_embedding(level: torch.Tensor, dim: int = 256) -> torch.Tensor:
    frequency = torch.exp(-math.log(10000.0) * torch.arange(dim // 2, device=level.device) / (dim // 2))
    angle = level[..., None].float() * 1000.0 * frequency
    return torch.cat([angle.cos(), angle.sin()], dim=-1)


def to_device(batch: dict[str, torch.Tensor], device: str) -> dict[str, torch.Tensor]:
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}
