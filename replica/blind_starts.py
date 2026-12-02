"""Blind baselines in Replica, step 1 (torch env): where each clip starts and what the camera shows there.

    env/bin/python blind_starts.py --out runs/blind [--episodes 24] [--scenes frl_apartment_0 ...]

The starts are those of loop.py (the same seed gives the same episodes): a spot on walkable floor with a random heading,
2 to 6 m of walking from an object, and "C walks towards the <object>." The first view is drawn by Replica's renderer
as in loop.py. EgoPriMo (blind_egoprimo.py) and UniEgoMotion (blind_uem.py) are then each given this one picture, as in
their generation task, and make their whole clip from it; blind_score.py holds the bodies against the scan.

Writes starts.npz: scene, object, sentence, pose (9, the track's frame), floor, picture (448, for showing; 224 and 336 are made from it).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from loop import BRIGHT, EXPOSURE, PHRASE, VIEW, Scene, camera_of, episodes_of, upright_starts
from paths import LOCAL as L, WORK

D = L / "data"
SIZE = 896


class Wide:
    """Replica's renderer as in loop.Renderer, at any field of view, giving the picture at ``SIZE``."""

    def __init__(self, scene: str, view: float = VIEW) -> None:
        folder = D / "replica" / scene
        self.pipe = Path(tempfile.mkdtemp(prefix="gray-replica-")) / "frames"
        os.mkfifo(self.pipe)
        glass = folder / "glass.sur"
        self.process = subprocess.Popen([str(L / "replica-sdk/build/ReplicaSDK/render_poses"), str(folder / "mesh.ply"), str(folder / "textures"),
                                         str(glass) if glass.exists() else "-", "-", str(self.pipe), str(SIZE), str(view), str(EXPOSURE)],
                                        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.frames = open(self.pipe, "rb")

    def __call__(self, camera: np.ndarray) -> np.ndarray:
        """World-from-camera (4, 4; right, down, forward) -> (SIZE, SIZE, 3) u8, brought to Nymeria's mean brightness."""
        self.process.stdin.write(np.ascontiguousarray(camera, dtype="<f8").tobytes())
        self.process.stdin.flush()
        raw = self.frames.read(SIZE * SIZE * 3)
        if len(raw) != SIZE * SIZE * 3:
            raise RuntimeError("the renderer stopped")
        picture = np.frombuffer(raw, np.uint8).reshape(SIZE, SIZE, 3).astype(np.float32)
        return np.clip(picture * BRIGHT / max(float(picture.mean()), 1.0), 0, 255).astype(np.uint8)

    def close(self) -> None:
        self.process.stdin.close()
        self.process.wait(timeout=30)
        self.frames.close()
        os.unlink(self.pipe)
        os.rmdir(self.pipe.parent)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--scenes", nargs="*", default=None)
    parser.add_argument("--episodes", type=int, default=24)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    real = upright_starts()
    scenes = args.scenes or sorted(p.stem for p in (D / "replica_hab").glob("*apartment*.npz"))
    out = {k: [] for k in ("scene", "object", "sentence", "pose", "floor", "picture", "bearing")}
    for name in scenes:
        scene, renderer = Scene(name), None
        for task in episodes_of(scene, args.seed, args.episodes, real):
            renderer = renderer or Wide(name)
            picture = renderer(camera_of(task["pose"], scene.floor))
            out["scene"].append(name)
            out["object"].append(task["object"])
            out["sentence"].append(f"C walks towards the {PHRASE[task['object']]}.")
            out["pose"].append(task["pose"])
            out["floor"].append(scene.floor)
            out["bearing"].append(task["bearing"])
            out["picture"].append(np.asarray(Image.fromarray(picture).resize((448, 448), Image.LANCZOS)))
        if renderer:
            renderer.close()
        print(name, len(out["scene"]), flush=True)
    np.savez_compressed(args.out / "starts.npz", **{k: np.array(v) for k, v in out.items()})
    print(f"wrote {args.out / 'starts.npz'}: {len(out['scene'])} starts")


if __name__ == "__main__":
    main()
