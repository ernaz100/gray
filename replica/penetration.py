"""How much of the generated body is inside the scene, as the human-scene interaction papers measure it (torch env, CPU).

    env/bin/python penetration.py --show apartment_0 --out runs/penetration        # the solid space of one scene as pictures, to look at first
    env/bin/python penetration.py --out runs/penetration <walks.npz> ...           # the numbers for stored walks (walk.py's files)

walk_score.py's "into something" follows the pelvis on a map seen from above. LINGO and COINS measure the whole body: the
share of body vertices inside scene objects, and how deep. Their scenes are closed solids; a scan is a surface with holes,
so "inside" has to be built. On the 5 cm grid of the scene's maps, from 0.15 m to 2.2 m above the floor:

    surface   voxels that hold a vertex of the scan
    free      voxels reached from standing room (0.5 to 1.5 m above walkable floor that is 0.3 m clear) without crossing the
              surface or leaving the rooms (loop.Scene.inside); six neighbours. A scan shows no undersides, so this space
              runs into beds and under table tops; therefore everything below a surface that lies up to 1.5 m above the
              floor is taken out of it again, unless the floor there is walkable
    solid     everything else: the surface, what it encloses or covers, and what lies outside the rooms

A body vertex is "inside" when its voxel is solid, and its depth is the distance from that voxel to the nearest free one
(0.05 m for the surface itself, so a hand on a table counts as inside at 0.05 m: read "inside" together with "deep",
0.10 m or more). The lowest 0.15 m of the room is left out: the feet stand on the floor's own surface.

Known limits, to keep in mind with every number: the space under a table counts as solid, so legs under a table edge
count as inside; a thing hanging lower than 1.5 m makes the column below it solid; and above 1.5 m only the surface itself
and what it closes off count. The pictures of --show are for judging that scene by scene.

Per walk (every second stored frame, every fourth body vertex): the share of vertex samples inside and deep, the deepest
and the mean depth of those inside, and the share inside for the first frame alone (the start stands in free room, so this
is what standing next to things gives). A walk "goes into something" by this measure when 5 % or more of the body is deep
for 0.3 s or longer; unlike walk_score.py's rule it does not ask that the body moves. Writes <out>/penetration.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from walk_score import to_scan_track
from scene import Scene
from paths import DATA, WORK

LOW, HIGH, DEEP = 0.15, 2.2, 0.10


def vertices(name: str) -> np.ndarray:
    """The scan's vertices (N, 3) in its own frame, z up (as render_set.vertices, which needs the Habitat environment to import).
    A scene that is not Replica's keeps them as data/replica_hab/<name>.vertices.npy (the office: office/export_scene.py)."""
    stored = DATA / "replica_hab" / f"{name}.vertices.npy"
    if stored.exists():
        return np.load(stored).astype(np.float64)
    with open(DATA / "replica" / name / "mesh.ply", "rb") as handle:
        count = 0
        while True:
            line = handle.readline().decode().strip()
            if line.startswith("element vertex"):
                count = int(line.split()[-1])
            if line == "end_header":
                break
        data = np.fromfile(handle, dtype=np.dtype([("p", "<f4", 3), ("n", "<f4", 3), ("c", "u1", 3)]), count=count)
    return data["p"].astype(np.float64)


class Solid:
    """The solid space of one scene on the grid of its maps: ``depth[z, row, col]`` metres to the nearest free voxel (0: free)."""

    def __init__(self, name: str) -> None:
        self.scene = scene = Scene(name)
        self.cell, self.base = scene.cell, scene.floor + LOW
        layers = int(round((HIGH - LOW) / scene.cell))
        rows, cols = scene.blocked.shape
        points = vertices(name)
        index = np.floor((points - np.array([*scene.origin, self.base])) / scene.cell).astype(int)
        ok = (index[:, 0] >= 0) & (index[:, 0] < cols) & (index[:, 1] >= 0) & (index[:, 1] < rows) & (index[:, 2] >= 0) & (index[:, 2] < layers)
        self.surface = np.zeros((layers, rows, cols), dtype=bool)
        self.surface[index[ok, 2], index[ok, 1], index[ok, 0]] = True
        room = np.broadcast_to(scene.inside[None], self.surface.shape)
        heights = self.base + (np.arange(layers) + 0.5) * scene.cell - scene.floor
        seeds = (scene.walkable & (scene.clear >= 0.3))[None] & ((heights >= 0.5) & (heights <= 1.5))[:, None, None] & ~self.surface
        labels, _ = ndimage.label(room & ~self.surface)
        reached = np.unique(labels[seeds])
        self.free = np.isin(labels, reached[reached > 0])
        # the scan shows no undersides, so the space reached from under a bed or a table top runs into them: below any surface
        # up to 1.5 m (the band of the map's "blocked") the column is solid too, unless the floor there is walkable
        band = heights <= 1.5
        below = np.flip(np.maximum.accumulate(np.flip(self.surface & band[:, None, None], axis=0), axis=0), axis=0)
        self.free &= ~(below & ~scene.walkable[None])
        self.depth = (ndimage.distance_transform_edt(~self.free) * scene.cell).astype(np.float32)

    def at(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Points (..., 3) in the scan's frame -> depth (metres, 0 where free) and whether the point is in the band that is judged."""
        index = np.floor((points - np.array([*self.scene.origin, self.base])) / self.cell).astype(int)
        layers, rows, cols = self.depth.shape
        judged = (index[..., 2] >= 0) & (index[..., 2] < layers)
        outside = (index[..., 0] < 0) | (index[..., 0] >= cols) | (index[..., 1] < 0) | (index[..., 1] >= rows)
        depth = self.depth[index[..., 2].clip(0, layers - 1), index[..., 1].clip(0, rows - 1), index[..., 0].clip(0, cols - 1)]
        return np.where(outside, 1.0, depth), judged


def bodies(data, i: int, floor: float, frames: slice = slice(None, None, 2), every: int = 4) -> np.ndarray:
    """The body's vertices of walk ``i`` in the scan's frame, (frames, vertices, 3): the stored skinning matrices applied to the rest shape."""
    rest, joint, weight = data["vertices"][::every], data["joints4"][::every], data["weights4"][::every]
    skin = data["skin"][i][frames]  # (F, 22, 3, 4)
    per = skin[:, joint]  # (F, V, 4, 3, 4)
    posed = np.einsum("fvkab,vb->fvka", per[..., :3], rest) + per[..., 3]
    return to_scan_track((posed * weight[None, :, :, None]).sum(2), floor)


def show(name: str, out: Path) -> None:
    from PIL import Image

    solid = Solid(name)
    scene, tiles = solid.scene, []
    for height in (0.3, 0.6, 0.9, 1.2, 1.5):
        layer = int((scene.floor + height - solid.base) / solid.cell)
        picture = np.full((*scene.blocked.shape, 3), 255, np.uint8)
        picture[~solid.free[layer]] = (60, 60, 60)  # solid
        picture[solid.surface[layer]] = (200, 60, 40)  # the scan's surface in that layer
        picture[solid.free[layer] & scene.walkable] = (215, 235, 215)
        tiles.append(picture[::-1])
    reference = np.full((*scene.blocked.shape, 3), 255, np.uint8)
    reference[scene.walkable] = (215, 235, 215)
    reference[scene.blocked] = (60, 60, 60)
    tiles.append(reference[::-1])
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate(tiles, axis=1)).resize((len(tiles) * scene.blocked.shape[1] * 2, scene.blocked.shape[0] * 2), Image.NEAREST).save(out / f"solid-{name}.png")
    band = solid.free.shape[0] * solid.free.shape[1] * solid.free.shape[2]
    print(f"{name}: {solid.surface.sum() / band:.1%} of the voxels are surface, {solid.free.sum() / band:.1%} free; slices at 0.3, 0.6, 0.9, 1.2 and 1.5 m "
          f"(grey solid, red the scan's surface, green free over walkable floor), then the map of walk_score.py -> {out / f'solid-{name}.png'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("walks", nargs="*", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--starts", type=Path, default=WORK / "runs/blind/starts.npz", help="the starts the walks were made from (they name the scene of each walk)")
    parser.add_argument("--show", nargs="+", default=None, help="scenes whose solid space is drawn; no walks are scored")
    args = parser.parse_args()
    if args.show:
        for name in args.show:
            show(name, args.out)
        return
    starts = np.load(args.starts)
    solids: dict[str, Solid] = {}
    result = {}
    for file in args.walks:
        data = np.load(file)
        if "skin" not in data.files:
            print(f"{file.parent.name}/{file.stem}: no body mesh stored (joints only), left out", flush=True)
            continue
        rows = {k: [] for k in ("inside", "deep", "deepest", "mean_depth", "first_inside", "frames_deep", "into")}
        for i, name in enumerate(starts["scene"][: len(data["skin"])]):
            name = str(name)
            if name not in solids:
                solids[name] = Solid(name)
            body = bodies(data, i, solids[name].scene.floor)
            depth, judged = solids[name].at(body)
            inside, deep = (depth > 0) & judged, (depth >= DEEP) & judged
            count = np.maximum(judged.sum(1), 1)
            rows["inside"].append(float((inside.sum(1) / count).mean()))
            rows["deep"].append(float((deep.sum(1) / count).mean()))
            rows["deepest"].append(float(np.where(judged, depth, 0).max()))
            rows["mean_depth"].append(float(depth[inside].mean()) if inside.any() else 0.0)
            rows["first_inside"].append(float(inside[0].sum() / count[0]))
            rows["frames_deep"].append(float(((deep.sum(1) / count) >= 0.01).mean()))
            much, run, longest = (deep.sum(1) / count) >= 0.05, 0, 0
            for flag in much:
                run = run + 1 if flag else 0
                longest = max(longest, run)
            rows["into"].append(longest >= 5)  # 0.3 s at the 15 frames per second looked at
        r = {k: np.array(v) for k, v in rows.items()}
        label = f"{file.parent.name}/{file.stem}"
        result[label] = {"walks": len(r["inside"]), "inside_percent": round(100 * float(r["inside"].mean()), 2), "deep_percent": round(100 * float(r["deep"].mean()), 2),
                         "first_frame_inside_percent": round(100 * float(r["first_inside"].mean()), 2), "deepest_m_mean": round(float(r["deepest"].mean()), 3),
                         "mean_depth_m": round(float(r["mean_depth"][r["mean_depth"] > 0].mean()), 3), "frames_with_1_percent_deep": round(100 * float(r["frames_deep"].mean()), 1),
                         "walks_into_something": int(r["into"].sum()), "per_walk_deep": [round(float(v), 4) for v in r["deep"]], "per_walk_into": [bool(v) for v in r["into"]]}
        a = result[label]
        print(f"{label:<52} inside {a['inside_percent']:5.2f} % of the body's vertices (first frame {a['first_frame_inside_percent']:.2f} %), 0.10 m or deeper {a['deep_percent']:5.2f} %; "
              f"deepest {a['deepest_m_mean']:.2f} m on average; frames with 1 % of the body that deep {a['frames_with_1_percent_deep']:4.1f} %; walks that go into something {a['walks_into_something']}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "penetration.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
