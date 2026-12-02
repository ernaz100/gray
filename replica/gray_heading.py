"""The heading of a head pose as gray.frames.heading gives it, importable without loop.py's models."""
import sys

import numpy as np
import torch

from paths import REPO

sys.path.insert(0, str(REPO))
from gray import frames  # noqa: E402


def heading(pose: np.ndarray) -> float:
    return float(frames.heading(torch.from_numpy(np.asarray(pose)[None, 3:].astype(np.float32))))
