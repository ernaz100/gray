"""A Replica apartment as a place to walk in: its map and named objects (``Scene``), where the camera of a head pose is, and the
starts (``episodes_of``): a spot on walkable floor with a random heading, 2 to 6 m of walking from an object."""
from __future__ import annotations

import heapq
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

from paths import LOCAL as L, REPO, WORK  # noqa: E402

D = L / "data"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(L / "dinov3"))
from gray import frames  # noqa: E402

RATE, SIDE, FINE, VIEW = 15, 224, 4, 79.6
BRIGHT = 78.4  # mean of Nymeria's pinhole pictures (gap.py)
EXPOSURE = 0.014
NEAR = 1.0  # metres from the object's box that count as there
INSIDE = 0.6  # metres from walkable floor beyond which a head is outside the rooms
PHRASE = {"sofa": "sofa", "refrigerator": "refrigerator", "sink": "sink", "table": "table", "door": "door", "chair": "chair", "bed": "bed",
          "countertop": "kitchen counter", "bin": "trash bin", "tv-screen": "television", "stair": "stairs", "cabinet": "cabinet",
          "potted_plant": "potted plant", "wc": "toilet"}  # the last two only in HSSD houses (scenes/hssd_export.py)


class Scene:
    """The exported maps and objects of one Replica scene (export_scenes.py). Positions are (x, y) in the scan's frame, z up."""

    def __init__(self, name: str) -> None:
        d = np.load(D / "replica_hab" / f"{name}.npz")
        self.name, self.origin, self.cell, self.floor = name, d["origin"], float(d["cell"]), float(d["floor"])
        self.walkable, self.blocked = d["walkable"], d["blocked"]
        self.names, self.centres, self.sizes, self.turns = d["names"], d["centres"], d["sizes"], d["turns"]
        self.clear = ndimage.distance_transform_edt(~self.blocked) * self.cell  # metres to the nearest blocked cell
        self.inside = ndimage.distance_transform_edt(~self.walkable) * self.cell <= INSIDE
        labels, count = ndimage.label(self.walkable, structure=np.ones((3, 3)))
        self.main = labels == (np.bincount(labels.ravel())[1:].argmax() + 1)  # the largest connected piece of floor
        self.free = ~self.blocked & self.inside  # where a head may be
        signed = ndimage.gaussian_filter(ndimage.distance_transform_edt(self.free) - ndimage.distance_transform_edt(~self.free), 2.0)
        self.away = np.stack(np.gradient(signed)[::-1], axis=-1)  # per cell, the direction (x, y) away from the nearest obstacle

    def step(self, xz: np.ndarray, move: np.ndarray, slide: bool) -> tuple[np.ndarray, str]:
        """A head at (x, z) of the track's frame wants to move by ``move``: where it gets to, and 'free', 'slid' or 'refused'."""
        flip = np.array([1.0, -1.0])  # the scan's (x, y) is the track's (x, -z)
        if self.at(self.free, (xz + move) * flip):
            return xz + move, "free"
        if slide:
            row, col = self.cell_of(xz * flip)
            if 0 <= row < self.away.shape[0] and 0 <= col < self.away.shape[1]:
                normal = self.away[row, col] * flip
                size = float(np.linalg.norm(normal))
                if size > 1e-6:
                    normal = normal / size
                    along = move - min(float(move @ normal), 0.0) * normal  # without the part that goes into the obstacle
                    if np.linalg.norm(along) > 1e-4 and self.at(self.free, (xz + along) * flip):
                        return xz + along, "slid"
        return xz, "refused"

    def cell_of(self, xy: np.ndarray) -> tuple[int, int]:
        col, row = np.floor((np.asarray(xy) - self.origin) / self.cell).astype(int)
        return int(row), int(col)

    def at(self, grid: np.ndarray, xy: np.ndarray, outside: bool = False) -> bool:
        row, col = self.cell_of(xy)
        return bool(grid[row, col]) if 0 <= row < grid.shape[0] and 0 <= col < grid.shape[1] else outside

    def to_object(self, xy: np.ndarray, kind: str) -> np.ndarray | float:
        """Metres from positions (..., 2) to the nearest box of that class, seen from above."""
        xy = np.asarray(xy, dtype=np.float64)
        best = np.full(xy.shape[:-1], np.inf)
        for centre, size, turn in zip(self.centres[self.names == kind], self.sizes[self.names == kind], self.turns[self.names == kind]):
            angle = 2 * math.atan2(turn[2], turn[3])  # the boxes are turned about the vertical only
            c, s = math.cos(angle), math.sin(angle)
            local = np.stack([c * xy[..., 0] + s * xy[..., 1], -s * xy[..., 0] + c * xy[..., 1]], axis=-1)
            gap = np.maximum(np.abs(local - centre[:2]) - size[:2] / 2, 0)
            best = np.minimum(best, np.hypot(gap[..., 0], gap[..., 1]))
        return best if best.ndim else float(best)

    def near(self, kind: str) -> np.ndarray:
        """The walkable cells of the main floor within NEAR of an object of that class."""
        rows, cols = np.indices(self.main.shape)
        centres = self.origin + (np.stack([cols, rows], axis=-1) + 0.5) * self.cell
        return self.main & (self.to_object(centres, kind) <= NEAR)

    def wall(self) -> np.ndarray:
        """Cells with something both at 0.3 to 1.5 m and at about 2 m above the floor: walls, and cupboards as high as a door."""
        if not hasattr(self, "_wall"):
            from penetration import vertices

            p = vertices(self.name)
            p = p[(p[:, 2] > self.floor + 1.85) & (p[:, 2] < self.floor + 2.15)]
            cell = np.floor((p[:, :2] - self.origin) / self.cell).astype(int)
            cell = cell[((cell >= 0) & (cell < self.blocked.shape[::-1])).all(1)]
            high = np.zeros_like(self.blocked)
            high[cell[:, 1], cell[:, 0]] = True
            self._wall = high & self.blocked
        return self._wall

    def beside(self, kind: str) -> np.ndarray:
        """The cells within NEAR of an object of that class with no wall between: ``near`` and ``to_object`` also count an object in the next room."""
        self._beside = getattr(self, "_beside", {})
        if kind not in self._beside:
            wall, out = self.wall(), np.zeros_like(self.blocked)
            rows, cols = np.indices(out.shape)
            centres = self.origin + (np.stack([cols, rows], axis=-1) + 0.5) * self.cell
            for centre, size, turn in zip(self.centres[self.names == kind], self.sizes[self.names == kind], self.turns[self.names == kind]):
                angle = 2 * math.atan2(turn[2], turn[3])
                R = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])  # the box's frame -> the scan's
                local = centres @ R
                edge = np.clip(local, centre[:2] - size[:2] / 2, centre[:2] + size[:2] / 2)
                here = np.nonzero(np.linalg.norm(local - edge, axis=-1) <= NEAR)
                at = centres[here]
                for inward in (0.0, 0.25, 0.5):  # the nearest point of the box, and points further in: one of them in sight is enough
                    to = (edge[here] * (1 - inward) + centre[:2] * inward) @ R.T
                    far = np.linalg.norm(to - at, axis=1, keepdims=True)
                    share = np.maximum(far - 0.1, 0) / np.maximum(far, 1e-6)  # the last 10 cm are the object's own
                    line = at[:, None] + np.linspace(0, 1, 40)[None, :, None] * ((to - at) * share)[:, None]
                    cell = np.floor((line - self.origin) / self.cell).astype(int)
                    clear = ~wall[cell[..., 1].clip(0, wall.shape[0] - 1), cell[..., 0].clip(0, wall.shape[1] - 1)].any(1)
                    out[here[0][clear], here[1][clear]] = True
            self._beside[kind] = out
        return self._beside[kind]

    def walking_distance(self, goal: np.ndarray) -> np.ndarray:
        """Metres over walkable floor from every cell of the main floor to the nearest goal cell (inf where there is no way)."""
        far = np.full(self.main.shape, np.inf)
        queue = [(0.0, int(r), int(c)) for r, c in zip(*np.nonzero(goal & self.main))]
        for _d, r, c in queue:
            far[r, c] = 0.0
        heapq.heapify(queue)
        steps = [(dr, dc, math.hypot(dr, dc) * self.cell) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc]
        while queue:
            d, r, c = heapq.heappop(queue)
            if d > far[r, c]:
                continue
            for dr, dc, cost in steps:
                rr, cc = r + dr, c + dc
                if 0 <= rr < far.shape[0] and 0 <= cc < far.shape[1] and self.main[rr, cc] and d + cost < far[rr, cc]:
                    far[rr, cc] = d + cost
                    heapq.heappush(queue, (d + cost, rr, cc))
        return far


class Renderer:
    """Replica's renderer as a process: a camera pose in, a picture out."""

    def __init__(self, scene: str) -> None:
        folder = D / "replica" / scene
        self.pipe = Path(tempfile.mkdtemp(prefix="gray-replica-")) / "frames"
        os.mkfifo(self.pipe)
        glass = folder / "glass.sur"
        self.process = subprocess.Popen([str(L / "replica-sdk/build/ReplicaSDK/render_poses"), str(folder / "mesh.ply"), str(folder / "textures"),
                                         str(glass) if glass.exists() else "-", "-", str(self.pipe), str(SIDE * FINE), str(VIEW), str(EXPOSURE)],
                                        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.frames = open(self.pipe, "rb")  # returns when the renderer has loaded the scene and opened its end

    def __call__(self, camera: np.ndarray) -> np.ndarray:
        """World-from-camera (4, 4; camera axes right, down, forward) -> picture (224, 224, 3) f32, 0..255."""
        self.process.stdin.write(np.ascontiguousarray(camera, dtype="<f8").tobytes())
        self.process.stdin.flush()
        size = SIDE * FINE
        raw = self.frames.read(size * size * 3)
        if len(raw) != size * size * 3:
            raise RuntimeError("the renderer stopped")
        picture = np.frombuffer(raw, np.uint8).reshape(SIDE, FINE, SIDE, FINE, 3).astype(np.float32).mean((1, 3))
        return np.clip(picture * BRIGHT / max(float(picture.mean()), 1.0), 0, 255)

    def close(self) -> None:
        self.process.stdin.close()
        self.process.wait(timeout=30)
        self.frames.close()
        os.unlink(self.pipe)
        os.rmdir(self.pipe.parent)


def camera_of(pose: np.ndarray, floor: float) -> np.ndarray:
    """A head pose (9: x, height, z, and two rows of the rotation; Y up, as the tracks) -> world-from-camera in the scan's frame.

    The scan's (x, y, z) is the track's (X, -Z, Y + floor). The Aria camera's axes are x down, y left, z forward."""
    first, second = pose[3:6] / np.linalg.norm(pose[3:6]), pose[6:9]
    second = second - first * (first @ second)
    second /= np.linalg.norm(second)
    R = np.stack([first, second, np.cross(first, second)])  # camera axes in the columns
    W = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]]) @ R
    camera = np.eye(4)
    camera[:3, 0], camera[:3, 1], camera[:3, 2] = -W[:, 1], W[:, 0], W[:, 2]
    camera[:3, 3] = [pose[0], -pose[2], pose[1] + floor]
    return camera


def place(plan: np.ndarray, yaw: float, x: float, z: float) -> np.ndarray:
    """Poses (T, 9) in a frame anchored at a pose with heading ``yaw`` at (x, z) -> in the world: the inverse of gray.frames.anchor."""
    c, s = math.cos(yaw), math.sin(yaw)
    first, second = plan[:, 3:6], plan[:, 6:9]
    third = np.cross(first, second)
    out = plan.copy()
    out[:, 0] = c * plan[:, 0] - s * plan[:, 2] + x
    out[:, 2] = s * plan[:, 0] + c * plan[:, 2] + z
    out[:, 3:6] = c * first - s * third
    return out


def heading(pose: np.ndarray) -> float:
    return float(frames.heading(torch.from_numpy(pose[None, 3:].astype(np.float32))))


def upright_starts() -> np.ndarray:
    """Real head poses (real_poses.py) of an ordinary upright person, to start episodes from."""
    real = np.load(WORK / "real_poses.npy")
    pitch = -np.degrees(np.arcsin(np.clip(real[:, 8], -1, 1)))  # the view direction's vertical part is the second row's third entry
    return real[(pitch > 0) & (pitch < 40) & (real[:, 1] > 1.4) & (real[:, 1] < 1.8)]


def episodes_of(scene: Scene, seed: int, count: int, real: np.ndarray):
    """The episodes of a scene, the same for every setting and every baseline: one dict each (object class, the class a wrong
    sentence names, start cell and pose, the walking-distance field to the object, the goal cells, the bearing of the object)."""
    rng = np.random.default_rng([seed, sum(map(ord, scene.name))])
    other = np.random.default_rng([seed, 1, sum(map(ord, scene.name))])  # its own stream, so that every --text setting gets the same starts
    fields, goals = {}, {}
    for kind in [k for k in PHRASE if (scene.names == k).any()]:
        goals[kind] = scene.near(kind)
        if goals[kind].any():
            fields[kind] = scene.walking_distance(goals[kind])
    by_kind = {}
    for kind, far in fields.items():
        rows, cols = np.nonzero((far >= 2.0) & (far <= 6.0) & (scene.clear >= 0.3))
        if len(rows):
            by_kind[kind] = list(zip(rows.tolist(), cols.tolist()))
    for episode in range(count if by_kind else 0):
        kind = list(by_kind)[episode % len(by_kind)]  # the classes in turn, so that none dominates
        row, col = by_kind[kind][rng.integers(len(by_kind[kind]))]
        others = [k for k in by_kind if k != kind]
        swapped = others[other.integers(len(others))] if others else kind
        xy = scene.origin + (np.array([col, row]) + 0.5) * scene.cell
        start = real[rng.integers(len(real))].copy()
        yaw = rng.uniform(0, 2 * math.pi)
        pose = place(start[None].astype(np.float64), yaw, xy[0], -xy[1])[0]
        which = scene.names == kind
        boxes = [(math.cos(a) * c[0] - math.sin(a) * c[1], math.sin(a) * c[0] + math.cos(a) * c[1])
                 for c, a in zip(scene.centres[which], 2 * np.arctan2(scene.turns[which][:, 2], scene.turns[which][:, 3]))]
        towards = min((np.array(b) - xy for b in boxes), key=np.linalg.norm)  # to the centre of the nearest object of the class
        bearing = math.degrees(math.acos(float(np.clip(towards @ np.array([-math.sin(yaw), -math.cos(yaw)]) / max(np.linalg.norm(towards), 1e-6), -1, 1))))
        yield {"episode": episode, "object": kind, "swapped": swapped, "row": row, "col": col, "pose": pose, "far": fields[kind], "goal": goals[kind],
               "bearing": bearing, "straight": float(np.linalg.norm(towards)), "noise": int(rng.integers(2**31))}
