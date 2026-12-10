"""A readout of the free distance ahead from a view's features, fitted in the nine Replica scenes that are not test apartments.

    env/bin/python free_probe.py [--per-scene 1200] [--test 150]

For poses on walkable floor (real upright head poses with a random heading, as the starts) the view is drawn and turned
into the two kinds of view steerv2 can hold: the DINOv3 class token, and the mean of the lower-middle cells of the 7 x 7
grid (steerv2-floor). The value to read off: metres from the head along its heading to the first place a head may not be
(the smallest of three rays, straight and 15 degrees to either side, at most 6 m), from the scene's map. A ridge regression
per kind of view on hotel_0, office_0 to 4 and room_0 to 2; the penalty is chosen by leaving scenes out. The nine test
apartments are used only to say how good the readout is there. Writes <replica_env>/free_probe.npz.
"""
from __future__ import annotations

import argparse
import math
import sys

import numpy as np
import torch
from PIL import Image

from blind_starts import Wide
from loop import Scene, camera_of, place, upright_starts
from paths import LOCAL as L, REPO, WORK

D = L / "data"
FAR = 6.0
FIT = ["hotel_0", "office_0", "office_1", "office_2", "office_3", "office_4", "room_0", "room_1", "room_2"]


def free_ahead(scene: Scene, eye: np.ndarray, forward: np.ndarray) -> float:
    """Metres from ``eye`` (x, y of the scan) along ``forward`` to the first place a head may not be: the nearest of three rays."""
    forward = forward / max(float(np.linalg.norm(forward)), 1e-9)
    best = FAR
    for angle in (-15.0, 0.0, 15.0):
        c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        ray = np.array([c * forward[0] - s * forward[1], s * forward[0] + c * forward[1]])
        for far in np.arange(scene.cell / 2, best, scene.cell / 2):
            if not scene.at(scene.free, eye + ray * far):
                best = float(far)
                break
    return best


def free_of_pose(scene: Scene, pose: np.ndarray) -> float:
    camera = camera_of(pose, scene.floor)
    return free_ahead(scene, camera[:2, 3], camera[:2, 2])


class Readout:
    """free distance ahead (metres) from views (..., 384) of one kind ("class" or "floor"), as fitted here."""

    def __init__(self, kind: str, device: str) -> None:
        d = np.load(WORK / "free_probe.npz")
        self.mean, self.std, self.weight = (torch.from_numpy(d[f"{kind}_{k}"]).float().to(device) for k in ("mean", "std", "weight"))
        self.offset = float(d[f"{kind}_offset"])

    def __call__(self, views: torch.Tensor) -> torch.Tensor:
        return (((views.float() - self.mean) / self.std) @ self.weight + self.offset).clamp(0, FAR)


def ridge(x: np.ndarray, y: np.ndarray, penalty: float) -> tuple[np.ndarray, float]:
    offset = float(y.mean())
    weight = np.linalg.solve(x.T @ x + penalty * len(x) * np.eye(x.shape[1]), x.T @ (y - offset))
    return weight, offset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--per-scene", type=int, default=1200)
    parser.add_argument("--test", type=int, default=150, help="poses per test apartment, for scoring only")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(L / "dinov3"))
    from dinov3.hub.backbones import dinov3_vits16
    from gray.steer2 import floor_of

    device = "cuda"
    backbone = dinov3_vits16(weights=str(D / "weights/dinov3_vits16.pth")).to(device).eval()
    norm_mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    norm_std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def encode(pictures: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        f = backbone.forward_features((torch.from_numpy(np.asarray(pictures, dtype=np.float32)).to(device).permute(0, 3, 1, 2) / 255 - norm_mean) / norm_std)
        grid = torch.nn.functional.avg_pool2d(f["x_norm_patchtokens"].float().reshape(-1, 14, 14, 384).permute(0, 3, 1, 2), 2).flatten(2).permute(0, 2, 1)
        return f["x_norm_clstoken"].float().cpu().numpy(), floor_of(grid).cpu().numpy()

    real, rng = upright_starts(), np.random.default_rng(args.seed)
    tests = sorted(p.stem for p in (D / "replica_hab").glob("*apartment*.npz"))
    rows = {k: [] for k in ("scene", "test", "class", "floor", "free")}
    for name in FIT + tests:
        scene, renderer = Scene(name), Wide(name)
        spots = np.argwhere(scene.main & scene.free & (scene.clear >= 0.2))
        count = args.test if name in tests else args.per_scene
        pictures, free = [], []
        for row, col in spots[rng.integers(len(spots), size=count)]:
            xy = scene.origin + (np.array([col, row]) + rng.uniform(0, 1, 2)) * scene.cell
            pose = place(real[rng.integers(len(real))][None].astype(np.float64), rng.uniform(0, 2 * math.pi), xy[0], -xy[1])[0]
            pictures.append(np.asarray(Image.fromarray(renderer(camera_of(pose, scene.floor))).resize((224, 224), Image.LANCZOS)))
            free.append(free_of_pose(scene, pose))
        renderer.close()
        tokens = [encode(np.stack(pictures[a : a + 64])) for a in range(0, count, 64)]
        rows["class"].append(np.concatenate([t[0] for t in tokens]))
        rows["floor"].append(np.concatenate([t[1] for t in tokens]))
        rows["free"].append(np.array(free))
        rows["scene"] += [name] * count
        rows["test"] += [name in tests] * count
        print(f"{name}: {count} views, free distance ahead {np.mean(free):.2f} m on average", flush=True)
    scene_of, test, free = np.array(rows["scene"]), np.array(rows["test"]), np.concatenate(rows["free"])
    out = {"scene": scene_of, "test": test, "free": free}
    for kind in ("class", "floor"):
        views = np.concatenate(rows[kind]).astype(np.float64)
        mean, std = views[~test].mean(0), views[~test].std(0).clip(1e-6)
        x = (views - mean) / std
        folds = [np.isin(scene_of, FIT[a::3]) for a in range(3)]
        errors = {}
        for penalty in (0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0):  # leaving three scenes out at a time
            off = []
            for fold in folds:
                weight, offset = ridge(x[~test & ~fold], free[~test & ~fold], penalty)
                off.append(np.abs(x[fold] @ weight + offset - free[fold]).mean())
            errors[penalty] = float(np.mean(off))
        penalty = min(errors, key=errors.get)
        weight, offset = ridge(x[~test], free[~test], penalty)
        guess = np.clip(x[test] @ weight + offset, 0, FAR)
        result = {"penalty": penalty, "left_out_error_m": errors[penalty], "test_error_m": float(np.abs(guess - free[test]).mean()),
                  "test_error_of_the_mean_m": float(np.abs(free[~test].mean() - free[test]).mean()), "test_correlation": float(np.corrcoef(guess, free[test])[0, 1])}
        print(kind, result, flush=True)
        out |= {f"{kind}_mean": mean, f"{kind}_std": std, f"{kind}_weight": weight, f"{kind}_offset": offset, f"{kind}_result": np.array(str(result)), f"{kind}_views": views.astype(np.float32)}
    np.savez_compressed(WORK / "free_probe.npz", **out)


if __name__ == "__main__":
    main()
