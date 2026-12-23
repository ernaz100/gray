"""Starts for walks in HSSD houses, the same way as replica/starts.py draws them in Replica (torch env).

    env/bin/python scenes/hssd_starts.py --out runs/hssd --houses houses.txt --per 9

A spot on walkable floor with a random heading, 2 to 6 m of walking from an object, and "C walks towards the <object>.". Writes <out>/starts.npz.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "replica"))
from scan import Flat  # noqa: E402
from scene import PHRASE, Scene, camera_of, episodes_of, upright_starts  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--houses", type=Path, required=True)
ap.add_argument("--per", type=int, default=9)
a = ap.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
real, out = upright_starts(), {k: [] for k in ("scene", "object", "sentence", "pose", "floor", "picture", "bearing")}
for house in a.houses.read_text().split():
    scene, draw, n = Scene(f"hssd-{house}"), None, 0
    for task in episodes_of(scene, 0, a.per, real):
        draw = draw or Flat(scene.name, lit=True)
        picture = draw(camera_of(task["pose"], scene.floor))
        for key, value in (("scene", scene.name), ("object", task["object"]), ("sentence", f"C walks towards the {PHRASE[task['object']]}."), ("pose", task["pose"]),
                           ("floor", scene.floor), ("picture", np.asarray(Image.fromarray(picture).resize((448, 448), Image.LANCZOS))), ("bearing", task["bearing"])):
            out[key].append(value)
        n += 1
    if draw:
        draw.close()
    print(scene.name, n, "starts; walkable in one piece", round(scene.main.sum() / scene.walkable.sum(), 2), flush=True)
np.savez_compressed(a.out / "starts.npz", **{k: np.array(v) for k, v in out.items()})
print(len(out["scene"]), "starts,", int((np.array(out["bearing"]) > 90).sum()), "with the object behind")
