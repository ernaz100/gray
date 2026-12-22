"""The body as a mesh: SMPL-H skinning, and turning things about the vertical."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch


def about_up(matrices: np.ndarray, angle: float, x: float, z: float) -> np.ndarray:
    """Turn (..., 3, 4) transforms about the vertical (x' = c x - s z, z' = s x + c z), then shift. As STEER's scene worker."""
    cosine, sine = math.cos(angle), math.sin(angle)
    out = np.array([[cosine, 0.0, -sine], [0.0, 1.0, 0.0], [sine, 0.0, cosine]]) @ matrices
    out[..., 0, 3] += x
    out[..., 2, 3] += z
    return out


class Mesh:
    """The neutral SMPL-H mesh, posed by linear blend skinning with the 22 body joints. As ``Body`` in STEER's scene worker."""

    def __init__(self, model_path: Path, rodrigues) -> None:
        self.rodrigues = rodrigues
        with np.load(model_path, allow_pickle=True) as model:
            self.vertices = np.asarray(model["v_template"], dtype=np.float64)
            self.faces = np.asarray(model["f"], dtype=np.int64)
            weights = np.asarray(model["weights"], dtype=np.float64)
            regressor = model["J_regressor"]
            regressor = regressor.item().toarray() if regressor.shape == () else np.asarray(regressor)
            parents = np.asarray(model["kintree_table"][0], dtype=np.int64)
        self.rest = (regressor @ self.vertices)[:22]
        self.parents = [-1] + [int(p) for p in parents[1:22]]
        folded = weights[:, :22].copy()  # the fingers move with the wrists
        folded[:, 20] += weights[:, 22:37].sum(axis=1)
        folded[:, 21] += weights[:, 37:52].sum(axis=1)
        self.joints4 = np.argsort(-folded, axis=1)[:, :4]
        kept = np.take_along_axis(folded, self.joints4, axis=1)
        self.weights4 = kept / kept.sum(axis=1, keepdims=True)

    def static(self) -> dict:
        return {"vertices_mm": np.round(self.vertices * 1000).astype(int).reshape(-1).tolist(), "faces": self.faces.reshape(-1).tolist(),
                "joints4": self.joints4.reshape(-1).tolist(), "weights4": np.round(self.weights4, 3).reshape(-1).tolist()}

    def skin(self, poses: np.ndarray, pelvis: np.ndarray) -> np.ndarray:
        """Axis-angle poses (T, 66) and pelvis positions (T, 3) -> skinning matrices (T, 22, 3, 4)."""
        count = poses.shape[0]
        local = self.rodrigues(torch.from_numpy(poses).double().reshape(-1, 3)).reshape(count, 22, 3, 3).numpy()
        turn, place = np.zeros((count, 22, 3, 3)), np.zeros((count, 22, 3))
        for joint, parent in enumerate(self.parents):
            if parent < 0:
                turn[:, joint], place[:, joint] = local[:, joint], pelvis
            else:
                turn[:, joint] = turn[:, parent] @ local[:, joint]
                place[:, joint] = place[:, parent] + turn[:, parent] @ (self.rest[joint] - self.rest[parent])
        shift = place - np.einsum("tjab,jb->tja", turn, self.rest)
        return np.concatenate([turn, shift[..., None]], axis=-1)
