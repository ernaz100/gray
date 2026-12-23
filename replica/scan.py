"""The Replica views as a cheaper scan would show the same place, and objects that are suddenly there (torch env).

    env/bin/python scan.py --out runs/scan --show            # a sheet of one view at every kind and level, to look at
    env/bin/python scan.py --out runs/scan --features        # how alike each kind's views are to the clean ones (scan_views.json)

Used by walk.py (``--scan``, ``--box``). The collisions of a walk are always judged on the clean map; only the
pictures change. Replica's renderer gives the picture and, with the "depth" argument added for this (render_poses.cpp),
the distance of every pixel, so every change sits at a fixed place in the room and looks the same from wherever it is seen.

    full        the picture as it is
    texel:<cm>  the texture as if it had texels of this size: every pixel blurred by the size one texel has there
                (focal length x texel / distance), blended from seven blurred copies. Edges of things blur with it.
    vertex      colours per vertex only, drawn by Habitat (flat_server.py in the Habitat env), as render_set.py's views
    holes:<%>   this share of all surfaces missing, black as a hole in a scan shows: smooth noise in the room (blobs of
                about 0.35 m), cut at the level that removes the share
    debris:<n>  n loose blobs per cubic metre of room (2 to 7 cm, flattened, soft at the edge, half see-through, in colours
                of the scan's own surfaces), as cheap scans leave hanging in the air
    Boxes (``Scan.boxes``): a box standing on the floor, drawn from the frame it appears at: plain cardboard, lit from
    above, with a soft shadow at its foot. Other kinds (16 Dec, box_kind.py): another size or a place beside the way
    (``other_box``), and the scan's own colours in place of cardboard (``Scan.own_look``).
"""
from __future__ import annotations

import argparse
import math
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from scene import BRIGHT, EXPOSURE, VIEW, Scene, camera_of
from paths import LOCAL as L

D = L / "data"
SIZE = 896
FOCAL = SIZE / 2.0 / math.tan(math.radians(VIEW) / 2.0)
SIGMAS = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0)  # pixels at SIZE
BLOB = 0.35  # metres: size of the noise that cuts the holes
CARDBOARD = (0.62, 0.47, 0.33)


class Deep:
    """Replica's renderer as starts.Wide, also giving the distance of every pixel along the camera's forward axis (0: nothing there)."""

    def __init__(self, scene: str, view: float = VIEW) -> None:
        folder = D / "replica" / scene
        self.pipe = Path(tempfile.mkdtemp(prefix="gray-replica-")) / "frames"
        os.mkfifo(self.pipe)
        glass = folder / "glass.sur"
        self.process = subprocess.Popen([str(L / "replica-sdk/build/ReplicaSDK/render_poses"), str(folder / "mesh.ply"), str(folder / "textures"),
                                         str(glass) if glass.exists() else "-", "-", str(self.pipe), str(SIZE), str(view), str(EXPOSURE), "depth"],
                                        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.frames = open(self.pipe, "rb")

    def __call__(self, camera: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.process.stdin.write(np.ascontiguousarray(camera, dtype="<f8").tobytes())
        self.process.stdin.flush()
        raw = self.frames.read(SIZE * SIZE * 3)
        far = self.frames.read(SIZE * SIZE * 4)
        if len(raw) != SIZE * SIZE * 3 or len(far) != SIZE * SIZE * 4:
            raise RuntimeError("the renderer stopped")
        picture = np.frombuffer(raw, np.uint8).reshape(SIZE, SIZE, 3).astype(np.float32)
        return np.clip(picture * BRIGHT / max(float(picture.mean()), 1.0), 0, 255).astype(np.uint8), np.frombuffer(far, np.float32).reshape(SIZE, SIZE).copy()

    def close(self) -> None:
        self.process.stdin.close()
        self.process.wait(timeout=30)
        self.frames.close()
        os.unlink(self.pipe)
        os.rmdir(self.pipe.parent)


class Flat:
    """The scan with colours per vertex only, drawn by Habitat in its own environment (flat_server.py)."""

    def __init__(self, scene: str, lit: bool = False) -> None:
        self.lit = lit  # the brightness is set over the pixels that show something: for a scan with large holes (the office)
        self.pipe = Path(tempfile.mkdtemp(prefix="gray-habitat-")) / "frames"
        os.mkfifo(self.pipe)
        self.process = subprocess.Popen([str(L / "env-habitat/bin/python"), str(Path(__file__).with_name("flat_server.py")), scene, str(self.pipe), str(SIZE), str(VIEW)],
                                        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=str(Path(__file__).parent))
        self.frames = open(self.pipe, "rb")

    def __call__(self, camera: np.ndarray) -> np.ndarray:
        self.process.stdin.write(np.ascontiguousarray(camera, dtype="<f8").tobytes())
        self.process.stdin.flush()
        raw = self.frames.read(SIZE * SIZE * 3)
        if len(raw) != SIZE * SIZE * 3:
            raise RuntimeError("Habitat stopped")
        picture = np.frombuffer(raw, np.uint8).reshape(SIZE, SIZE, 3).astype(np.float32)
        shown = picture[picture.sum(-1) > 0] if self.lit else picture
        return np.clip(picture * BRIGHT / max(float(shown.mean()) if shown.size else 1.0, 1.0), 0, 255).astype(np.uint8)

    def close(self) -> None:
        self.process.stdin.close()
        self.process.wait(timeout=30)
        self.frames.close()
        os.unlink(self.pipe)
        os.rmdir(self.pipe.parent)


def from_far(scene: str, camera: np.ndarray, height: int, width: int, view: float, near: float) -> np.ndarray:
    """One picture (height, width, 3) of a house Habitat draws, from a camera outside it; nothing nearer than ``near`` is shown."""
    folder = Path(tempfile.mkdtemp(prefix="gray-habitat-"))
    os.mkfifo(folder / "frames")
    process = subprocess.Popen([str(L / "env-habitat/bin/python"), str(Path(__file__).with_name("flat_server.py")), scene, str(folder / "frames"), f"{height}x{width}", str(view), str(near)],
                               stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=str(Path(__file__).parent))
    with open(folder / "frames", "rb") as frames:
        process.stdin.write(np.ascontiguousarray(camera, dtype="<f8").tobytes())
        process.stdin.close()
        raw = frames.read(height * width * 3)
    process.wait(timeout=30)
    os.unlink(folder / "frames")
    os.rmdir(folder)
    return np.frombuffer(raw, np.uint8).reshape(height, width, 3)


def noise(points: torch.Tensor, scale: float, seed: int) -> torch.Tensor:
    """Smooth noise in 0..1 at points (..., 3) of the room: random values on a grid of ``scale`` metres, blended between its corners."""
    p = points.double() / scale
    low = torch.floor(p)
    t = (p - low).float()
    t = t * t * (3 - 2 * t)
    low = low.long()
    total = torch.zeros(points.shape[:-1], device=points.device)
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                i, j, k = low[..., 0] + dx, low[..., 1] + dy, low[..., 2] + dz
                h = (i * 73856093) ^ (j * 19349663) ^ (k * 83492791) ^ (seed * 2654435761)
                h = (h ^ (h >> 13)) * 1274126177
                value = ((h ^ (h >> 16)) & 0xFFFF).float() / 65535.0
                weight = (t[..., 0] if dx else 1 - t[..., 0]) * (t[..., 1] if dy else 1 - t[..., 1]) * (t[..., 2] if dz else 1 - t[..., 2])
                total = total + value * weight
    return total


class Box:
    """A box on the floor: centre (x, y) in the scan's frame, footprint (along, across) and height in metres, turned by ``yaw`` about the vertical."""

    def __init__(self, centre, size=(0.4, 0.4, 0.9), yaw: float = 0.0, since: int = 0, colour=CARDBOARD) -> None:
        self.centre, self.size, self.yaw, self.since, self.colour = np.asarray(centre, dtype=np.float64), np.asarray(size, dtype=np.float64), float(yaw), int(since), colour
        self.pixels = 0
        self.paint = None  # Scan.own_look: the scan's colours over the box, (along, across, up, 3) in 0..255

    def corners(self) -> np.ndarray:
        """25 points spread over the footprint, (25, 2) in the scan's frame."""
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        a, b = np.meshgrid(np.linspace(-0.5, 0.5, 5) * self.size[0], np.linspace(-0.5, 0.5, 5) * self.size[1])
        return self.centre + np.stack([c * a.ravel() - s * b.ravel(), s * a.ravel() + c * b.ravel()], axis=-1)

    def gap(self, xy: np.ndarray) -> np.ndarray:
        """Metres from positions (..., 2) to the box's footprint (0 inside)."""
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        d = np.asarray(xy, dtype=np.float64) - self.centre
        local = np.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]], axis=-1)
        away = np.maximum(np.abs(local) - self.size[:2] / 2, 0)
        return np.hypot(away[..., 0], away[..., 1])


def other_box(box: Box, scene, ahead: np.ndarray, way: np.ndarray, size: str | None, side: float, rng) -> tuple[Box, str]:
    """Another kind of box at a start where the standard one counts (walk.py --box-size, --box-side): the box, and why the start does not count ('' if it does).

    ``size``: "<along>:<across>:<height>" in metres, at the same place and turned the same way; the start counts as for the standard box, whether or not
    the larger footprint is free (box_kind.py says for how many it is). ``side``: the box stands that many metres beside the way (``way``: the walk's
    direction there, ``ahead``: the walk without a box from the frame the box appears, (T, 2)), on a side drawn at random, on the other if the first is taken:
    the place has to be free by the standard rule, not at the walker's feet, and the walk without a box must not come within 0.2 m of it."""
    new = Box(box.centre, [float(v) for v in size.split(":")] if size else box.size, box.yaw, box.since, box.colour)
    if not side:
        return new, ""
    across = np.array([-way[1], way[0]]) / max(float(np.linalg.norm(way)), 1e-9)
    for sign in ((1.0, -1.0) if rng.random() < 0.5 else (-1.0, 1.0)):
        new.centre = box.centre + sign * side * across
        if scene.at(scene.free, new.centre) and np.mean([scene.at(scene.free, q) for q in new.corners()]) >= 0.8 and new.gap(ahead[0]) >= 0.4 and float(new.gap(ahead).min()) > 0.2:
            return new, ""
    return new, "no free place beside the way"


def mesh_vertices(name: str) -> np.memmap:
    """The vertices of a scan's mesh.ply: position ``p``, normal ``n``, colour ``c`` (0..255), in the scan's frame."""
    path = D / "replica" / name / "mesh.ply"
    with open(path, "rb") as file:
        count = 0
        while True:
            line = file.readline().decode(errors="replace").strip()
            if line.startswith("element vertex"):
                count = int(line.split()[-1])
            if line == "end_header":
                break
        start = file.tell()
    return np.memmap(path, dtype=np.dtype([("p", "<f4", 3), ("n", "<f4", 3), ("c", "u1", 3)]), mode="r", offset=start, shape=(count,))


class Scan:
    """``renderer(camera)`` -> picture (SIZE, SIZE, 3) u8, as ``kind`` at ``level`` shows the place; ``boxes`` are drawn from their frame on."""

    def __init__(self, name: str, kind: str = "full", level: float = 0.0, seed: int = 0, device: str = "cuda") -> None:
        assert kind in ("full", "texel", "vertex", "holes", "debris"), kind
        self.name, self.kind, self.level, self.seed, self.device = name, kind, float(level), seed, device
        self.scene = Scene(name)
        self.deep = Deep(name)
        self.flat = Flat(name) if kind == "vertex" else None
        self.boxes: list[Box] = []
        v, u = torch.meshgrid(torch.arange(SIZE, device=device), torch.arange(SIZE, device=device), indexing="ij")
        centre = (SIZE - 1) / 2.0
        self.rays = torch.stack([(u - centre) / FOCAL, (v - centre) / FOCAL, torch.ones_like(u, dtype=torch.float32)], dim=-1)  # camera frame: right, down, forward
        self.cut = self.blobs = None
        if kind == "holes":  # the level of the noise above which this share of the room lies
            rng = torch.Generator(device="cpu").manual_seed(seed)
            sample = noise(torch.rand(400_000, 3, generator=rng) * 40.0, BLOB, seed)
            self.cut = float(torch.quantile(sample[:100_000], 1.0 - self.level / 100.0))
        if kind == "debris":
            self.blobs = self.scatter()

    def scatter(self) -> dict:
        """Blobs in the air of the rooms: centres in the scan's frame, radii, and colours taken from a view of the scene."""
        scene, rng = self.scene, np.random.default_rng(self.seed + 17)
        rows, cols = np.nonzero(scene.inside)
        area = len(rows) * scene.cell**2
        count = int(round(self.level * area * 2.2))
        pick = rng.integers(len(rows), size=count)
        xy = scene.origin + (np.stack([cols[pick], rows[pick]], axis=-1) + rng.random((count, 2))) * scene.cell
        z = scene.floor + rng.uniform(0.1, 2.3, size=count)
        radius = rng.uniform(0.02, 0.07, size=count)
        colours = self.palette()
        tone = colours[rng.integers(len(colours), size=count)] * rng.uniform(0.85, 1.15, size=(count, 1))
        return {"centre": np.concatenate([xy, z[:, None]], axis=1), "radius": radius, "tone": tone, "flat": rng.uniform(0.35, 1.0, size=count),
                "turn": rng.uniform(0, math.pi, size=count), "solid": rng.uniform(0.45, 0.9, size=count)}

    def palette(self) -> np.ndarray:
        """Colours of the scan's own surfaces (every few hundredth vertex of the mesh), relative to their mean."""
        path = D / "replica" / self.name / "mesh.ply"
        with open(path, "rb") as file:
            count = 0
            while True:
                line = file.readline().decode(errors="replace").strip()
                if line.startswith("element vertex"):
                    count = int(line.split()[-1])
                if line == "end_header":
                    break
            start = file.tell()
        vertices = np.memmap(path, dtype=np.dtype([("p", "<f4", 3), ("n", "<f4", 3), ("c", "u1", 3)]), mode="r", offset=start, shape=(count,))
        colours = np.asarray(vertices["c"][:: max(count // 4000, 1)], dtype=np.float64)
        return colours / max(float(colours.mean()), 1.0)

    def mesh(self) -> dict:
        """The scan's vertices and colours, read once; and a tree over every eighth of them, for ``gain``."""
        if getattr(self, "_mesh", None) is None:
            from scipy.spatial import cKDTree

            vertices = mesh_vertices(self.name)
            points, colours = np.asarray(vertices["p"], dtype=np.float32), np.asarray(vertices["c"], dtype=np.float32)
            self._mesh = {"points": points, "colours": colours, "tree": cKDTree(points[::8]), "sparse": colours[::8]}
        return self._mesh

    def own_look(self, box: Box, reach: float = 3.0, step: float = 0.01) -> None:
        """Paints ``box`` with a piece of the scan itself: the nearest upright surface (a wall, a furniture front) that is as large as the box's side,
        as it is from the floor up to the box's height.

        Candidates: the scan's vertices at 0.25 m to the box's height (at most 1.5 m) above the floor whose normal lies within 30 degrees of level, nearest
        to the box first (seen from above, within ``reach`` metres, or twice or four times that if nothing is there; each at least 0.5 m from those tried before, at most 40). Each gives a plane through the
        vertices within 0.2 m of it; it is taken if the scan has a surface all over the piece of that plane the box's side needs (of a coarse grid of points
        on it, nine in ten have a vertex within 5 cm), else the best covered of those tried. Every side of the box then shows that plane's own colours, metre
        for metre and at the same height above the floor (the colour of the scan's vertex nearest to the point of the plane, among those within 0.25 m of
        it); the top shows the strip below the upper edge. Kept as a grid of ``step`` metres over the box; ``box.source`` says where the piece is from and
        ``box.misfit`` how far from the plane's points the vertices used are (the distance nine in ten stay under, metres). ``draw_box`` shows it as bright
        as the scan's own surfaces of that vertex colour are in the picture (``gain``), with a milder shading than the cardboard's and without its grain."""
        from scipy.spatial import cKDTree

        mesh = self.mesh()
        for reach in (reach, 2 * reach, 4 * reach):  # further if nothing upright stands that near
            near = np.flatnonzero(np.hypot(mesh["points"][:, 0] - box.centre[0], mesh["points"][:, 1] - box.centre[1]) < reach + 1.5)
            points, colours = mesh["points"][near].astype(np.float64), mesh["colours"][near]
            normals = np.asarray(mesh_vertices(self.name)["n"][near], dtype=np.float64)
            height = points[:, 2] - self.scene.floor
            away = np.hypot(points[:, 0] - box.centre[0], points[:, 1] - box.centre[1])
            upright = np.flatnonzero((height > 0.25) & (height < min(1.5, float(box.size[2]))) & (away < reach) & (np.abs(normals[:, 2]) < 0.5))
            if len(upright):
                break
        upright = upright[np.argsort(away[upright])]
        width = float(max(box.size[0], box.size[1]))
        coarse = np.stack(np.meshgrid(np.linspace(-width / 2, width / 2, 7), np.linspace(0.03, float(box.size[2]), 15), indexing="ij"), axis=-1).reshape(-1, 2)
        still, best = np.ones(len(upright), dtype=bool), None
        for _ in range(40):
            if not still.any():
                break
            first = points[upright[np.argmax(still)]]
            still &= np.hypot(points[upright, 0] - first[0], points[upright, 1] - first[1]) >= 0.5
            piece = upright[np.linalg.norm(points[upright] - first, axis=1) < 0.2]
            normal = normals[piece, :2].mean(0)
            normal = normal / np.linalg.norm(normal) if np.linalg.norm(normal) > 1e-6 else np.array([1.0, 0.0])
            middle, along = points[piece, :2].mean(0), np.array([-normal[1], normal[0]])
            offset = points[:, :2] - middle
            around = np.flatnonzero((np.abs(offset @ normal) < 0.25) & (np.abs(offset @ along) < width / 2 + 0.3) & (height > 0.02) & (height < box.size[2] + 0.2))
            if not len(around):
                continue
            tree = cKDTree(points[around])
            misfit = float(np.quantile(tree.query(np.concatenate([middle + coarse[:, :1] * along, self.scene.floor + coarse[:, 1:]], axis=1))[0], 0.9))
            if best is None or misfit < best[0]:
                best = (misfit, middle, along, around, tree)
            if misfit < 0.05:
                break
        if best is None:  # no surface of the scan near at all: the box stays cardboard
            return
        misfit, middle, along, around, tree = best
        shape = np.maximum(np.ceil(box.size / step).astype(int), 2)
        axes = [(np.arange(n) + 0.5) / n * extent - extent / 2 for n, extent in zip(shape, box.size)]
        local = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
        face = np.argmax(np.abs(local) / (box.size / 2), axis=1)  # the side a point belongs to: 0 the ends, 1 the long sides, 2 top and bottom
        across = np.where(face == 0, local[:, 1], local[:, 0])
        up = np.where(face == 2, box.size[2] - (local[:, 1] + box.size[1] / 2), local[:, 2] + box.size[2] / 2)
        index = tree.query(np.concatenate([middle + across[:, None] * along, (self.scene.floor + up)[:, None]], axis=1))[1]
        box.paint = torch.from_numpy(colours[around][index].reshape(*shape, 3)).float().to(self.device)
        box.source, box.misfit = middle, misfit

    def gain(self, picture: torch.Tensor, depth: torch.Tensor, points: torch.Tensor) -> float:
        """How bright the picture shows the scan against its vertex colours: over a coarse grid of pixels, the picture's sum over the sum of the colours of
        the vertices nearest to what the pixels show (the renderer sets the brightness of every picture by its mean, so this differs from view to view)."""
        mesh = self.mesh()
        some = (slice(18, None, 37), slice(18, None, 37))
        there = (depth[some] > 0).cpu().numpy().ravel()
        if there.sum() < 20:
            return float(picture.mean()) / max(float(mesh["sparse"].mean()), 1.0)
        index = mesh["tree"].query(points[some].reshape(-1, 3).cpu().numpy()[there])[1]
        return float(np.clip(float(picture[some].reshape(-1, 3).cpu().numpy()[there].sum()) / max(float(mesh["sparse"][index].sum()), 1.0), 0.2, 4.0))

    def world(self, camera: np.ndarray, depth: torch.Tensor) -> torch.Tensor:
        R = torch.from_numpy(camera[:3, :3]).float().to(self.device)
        t = torch.from_numpy(camera[:3, 3]).float().to(self.device)
        return (self.rays * depth[..., None]) @ R.T + t

    def texel(self, picture: torch.Tensor, depth: torch.Tensor) -> torch.Tensor:
        sigma = torch.where(depth > 0, FOCAL * (self.level / 100.0) / depth.clamp(min=0.05), torch.zeros_like(depth)).clamp(max=SIGMAS[-1])
        image = picture.permute(2, 0, 1)[None]
        levels = [image]
        for s in SIGMAS:
            half = int(math.ceil(3 * s))
            kernel = torch.exp(-0.5 * (torch.arange(-half, half + 1, device=self.device) / s) ** 2)
            kernel = (kernel / kernel.sum()).view(1, 1, -1)
            padded = torch.nn.functional.pad(image, (half, half, half, half), mode="reflect") if half < SIZE else image
            blurred = torch.nn.functional.conv2d(padded.transpose(0, 1), kernel[..., None, :])  # each colour on its own
            blurred = torch.nn.functional.conv2d(blurred, kernel[..., :, None]).transpose(0, 1)
            levels.append(blurred)
        stack = torch.cat(levels)  # (7, 3, SIZE, SIZE): unblurred, then SIGMAS
        marks = torch.tensor((0.5,) + SIGMAS, device=self.device).log2()  # the unblurred copy counts as half a pixel
        place = (sigma.clamp(min=0.5).log2() - marks[0]).clamp(0, len(SIGMAS))
        low = place.floor().long().clamp(max=len(SIGMAS) - 1)
        part = (place - low)[None]
        index = low[None, None].expand(1, 3, -1, -1)
        out = torch.gather(stack, 0, index)[0] * (1 - part) + torch.gather(stack, 0, index + 1)[0] * part
        return out.permute(1, 2, 0)

    def draw_blobs(self, picture: torch.Tensor, depth: torch.Tensor, camera: np.ndarray) -> None:
        inverse = np.linalg.inv(camera)
        local = self.blobs["centre"] @ inverse[:3, :3].T + inverse[:3, 3]
        size = FOCAL * self.blobs["radius"] / np.maximum(local[:, 2], 1e-3)
        u, v = FOCAL * local[:, 0] / np.maximum(local[:, 2], 1e-3) + (SIZE - 1) / 2, FOCAL * local[:, 1] / np.maximum(local[:, 2], 1e-3) + (SIZE - 1) / 2
        seen = (local[:, 2] > 0.15) & (local[:, 2] < 8.0) & (u > -size) & (u < SIZE + size) & (v > -size) & (v < SIZE + size)
        light = float(picture.mean())
        for i in np.flatnonzero(seen)[np.argsort(-local[seen, 2])]:
            r, z = float(size[i]), float(local[i, 2])
            a0, a1, b0, b1 = max(int(v[i] - r), 0), min(int(v[i] + r) + 2, SIZE), max(int(u[i] - r), 0), min(int(u[i] + r) + 2, SIZE)
            if a1 <= a0 or b1 <= b0:
                continue
            rows = torch.arange(a0, a1, device=self.device)[:, None] - float(v[i])
            cols = torch.arange(b0, b1, device=self.device)[None, :] - float(u[i])
            c, s = math.cos(float(self.blobs["turn"][i])), math.sin(float(self.blobs["turn"][i]))
            along, across = c * cols + s * rows, (-s * cols + c * rows) / float(self.blobs["flat"][i])
            inside = 1.0 - (along**2 + across**2) / max(r * r, 1e-6)
            front = z - float(self.blobs["radius"][i]) * inside.clamp(min=0).sqrt()
            scene_depth = depth[a0:a1, b0:b1]
            shown = (inside > 0) & ((scene_depth == 0) | (front < scene_depth))
            cover = torch.where(shown, (inside * 2.5).clamp(0, 1) * float(self.blobs["solid"][i]), torch.zeros_like(inside))[..., None]  # soft at the edge
            tone = (torch.tensor(self.blobs["tone"][i], dtype=torch.float32, device=self.device) * light).clamp(0, 255)
            picture[a0:a1, b0:b1] = picture[a0:a1, b0:b1] * (1 - cover) + tone * cover
            depth[a0:a1, b0:b1] = torch.where(shown & (cover[..., 0] > 0.5), front, scene_depth)

    def draw_box(self, picture: torch.Tensor, depth: torch.Tensor, camera: np.ndarray, box: Box) -> None:
        """The box through every pixel's ray (the slab test in the box's own frame), nearer than what the scan shows there; its shadow on the floor first."""
        floor = self.scene.floor
        c, s = math.cos(box.yaw), math.sin(box.yaw)
        turn = torch.tensor([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]], device=self.device)  # world -> the box's frame
        middle = torch.tensor([box.centre[0], box.centre[1], floor + box.size[2] / 2], dtype=torch.float32, device=self.device)
        half = torch.tensor(box.size / 2, dtype=torch.float32, device=self.device)
        light = float(picture.mean()) * 2.0

        points = self.world(camera, depth)
        near_floor = (depth > 0) & ((points[..., 2] - floor).abs() < 0.04)
        local = (points - middle) @ turn.T
        away = (local[..., :2].abs() - half[:2]).clamp(min=0).norm(dim=-1)
        shadow = torch.where(near_floor & (away < 0.30), 0.45 * (1 - away / 0.30) ** 2, torch.zeros_like(away))
        picture.mul_((1 - shadow)[..., None])

        R = torch.from_numpy(camera[:3, :3]).float().to(self.device)
        origin = (torch.from_numpy(camera[:3, 3]).float().to(self.device) - middle) @ turn.T
        ray = (self.rays @ R.T) @ turn.T  # per unit of distance along the camera's forward axis
        safe = torch.where(ray.abs() < 1e-9, torch.full_like(ray, 1e-9), ray)
        first, second = (-half - origin) / safe, (half - origin) / safe
        enter, leave = torch.minimum(first, second), torch.maximum(first, second)
        side = enter.argmax(dim=-1)
        enter, leave = enter.amax(dim=-1), leave.amin(dim=-1)
        shown = (leave > enter) & (enter > 0.05) & ((depth == 0) | (enter < depth))
        box.pixels = int(shown.sum())  # how much of the picture it takes, for whoever asks whether it was to be seen
        if not box.pixels:
            return
        where = origin + ray * enter[..., None]  # in the box's frame
        top = side == 2
        shade = torch.where(top, torch.full_like(enter, 1.0), torch.where(side == 0, torch.full_like(enter, 0.62), torch.full_like(enter, 0.78)))
        shade = shade * (0.8 + 0.2 * ((where[..., 2] + half[2]) / (2 * half[2])).clamp(0, 1))  # darker towards the floor
        grain = 0.9 + 0.2 * noise(where + 50.0, 0.03, self.seed + 5)
        edge = torch.minimum(torch.minimum(half[0] - where[..., 0].abs(), half[1] - where[..., 1].abs()), half[2] - where[..., 2].abs())
        second_edge = torch.stack([half[0] - where[..., 0].abs(), half[1] - where[..., 1].abs(), half[2] - where[..., 2].abs()], dim=-1).sort(dim=-1).values[..., 1]
        shade = shade * torch.where(second_edge < 0.012, torch.full_like(shade, 0.8), torch.ones_like(shade))  # its edges, a little darker
        del edge
        if box.paint is not None:  # the scan's own colours at each point of the box, as bright as the scan's surfaces are in this picture
            volume = box.paint.permute(3, 0, 1, 2)[None]  # (1, 3, along, across, up)
            at = (where[shown] / half).flip(-1)[None, :, None, None]  # grid_sample wants (up, across, along) in -1..1
            colour = torch.nn.functional.grid_sample(volume, at, mode="bilinear", padding_mode="border", align_corners=False)[0, :, :, 0, 0].T
            picture[shown] = (colour * self.gain(picture, depth, points) * (0.75 + 0.25 * shade[shown])[..., None]).clamp(0, 255)
            depth[shown] = enter[shown]
            return
        tone = torch.tensor(box.colour, dtype=torch.float32, device=self.device) * light
        picture[shown] = (tone * (shade * grain)[..., None]).clamp(0, 255)[shown]
        depth[shown] = enter[shown]

    def __call__(self, camera: np.ndarray, frame: int = 0) -> np.ndarray:
        picture, depth = self.deep(camera)
        boxes = [box for box in self.boxes if frame >= box.since]
        if self.kind == "full" and not boxes:
            return picture
        depth = torch.from_numpy(depth).to(self.device)
        if self.kind == "vertex":
            picture = self.flat(camera)
        picture = torch.from_numpy(picture).to(self.device).float()
        for box in boxes:  # a thing in the room: it is scanned and shown like the rest of it
            self.draw_box(picture, depth, camera, box)
        if self.kind == "texel":
            picture = self.texel(picture, depth)
        elif self.kind == "holes":
            gone = (depth > 0) & (noise(self.world(camera, depth), BLOB, self.seed) > self.cut)
            picture[gone] = 0.0
        elif self.kind == "debris":
            self.draw_blobs(picture, depth, camera)
        return picture.clamp(0, 255).round().byte().cpu().numpy()

    def close(self) -> None:
        self.deep.close()
        if self.flat is not None:
            self.flat.close()


def features(args, starts, levels) -> None:
    """Per kind and level: the cosine of the changed view's class token to the clean view's, and how far the free distance read
    off it (free_probe.py's readout, fitted on clean views of other scenes) is from the map's, next to the clean view's own error."""
    import json
    import sys

    sys.path.insert(0, str(L / "dinov3"))
    from dinov3.hub.backbones import dinov3_vits16
    from free_probe import Readout, free_of_pose

    device = "cuda"
    backbone = dinov3_vits16(weights=str(D / "weights/dinov3_vits16.pth")).to(device).eval()
    mean, std = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1), torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    readout = Readout("class", device)

    @torch.no_grad()
    def token(picture: np.ndarray) -> torch.Tensor:
        small = np.asarray(Image.fromarray(picture).resize((224, 224), Image.LANCZOS), dtype=np.float32)
        return backbone.forward_features((torch.from_numpy(small).to(device).permute(2, 0, 1)[None] / 255 - mean) / std)["x_norm_clstoken"][0].float()

    walk = np.load(args.out / args.walk)["track"]
    poses = [(i, pose.astype(np.float64)) for i in range(min(len(starts["scene"]), args.limit or 10**9)) for pose in (starts["pose"][i], walk[i, 30], walk[i, 60], walk[i, 90])]
    out, clean, truth = {}, {}, {}
    for kind, level in [("full", 0.0)] + list(levels):
        label = "full" if kind == "full" else f"{kind}{level:g}"
        tokens, scan = [], None
        for n, (i, pose) in enumerate(poses):
            name = str(starts["scene"][i])
            if scan is None or scan.name != name:
                if scan:
                    scan.close()
                scan = Scan(name, kind, level)
            tokens.append(token(scan(camera_of(pose, scan.scene.floor))))
            if kind == "full":
                truth[n] = free_of_pose(scan.scene, pose)
        scan.close()
        tokens = torch.stack(tokens)
        if kind == "full":
            clean = tokens
        free = readout(tokens).cpu().numpy()
        true = np.array([truth[n] for n in range(len(poses))])
        out[label] = {"views": len(poses), "cosine": round(float(torch.nn.functional.cosine_similarity(tokens, clean, dim=-1).mean()), 3),
                      "free_error_m": round(float(np.abs(free - true).mean()), 3), "free_correlation": round(float(np.corrcoef(free, true)[0, 1]), 3)}
        print(label, out[label], flush=True)
    (args.out / "scan_views.json").write_text(json.dumps(out, indent=1))


LEVELS = (("full", 0), ("texel", 1), ("texel", 2), ("texel", 4), ("texel", 8), ("vertex", 0), ("holes", 5), ("holes", 15), ("holes", 30), ("debris", 1), ("debris", 4), ("debris", 16))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--starts", type=Path, default=L / "replica_env/runs/blind/starts.npz")
    parser.add_argument("--which", type=int, nargs="+", default=[3, 60, 130])
    parser.add_argument("--kinds", nargs="+", default=None, help="like texel:4 holes:15; default: all")
    parser.add_argument("--features", action="store_true", help="the DINOv3 class token of each kind's view against the clean view's, at the starts and along the clean walk")
    parser.add_argument("--walk", default="steer_every15_seen30.npz", help="with --features: the clean walk whose frames 30, 60 and 90 are looked at too")
    parser.add_argument("--limit", type=int, default=None, help="with --features: only the first starts")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    starts = np.load(args.starts)
    levels = [(k.split(":")[0], float(k.split(":")[1]) if ":" in k else 0.0) for k in args.kinds] if args.kinds else LEVELS
    if args.features:
        features(args, starts, [level for level in levels if level[0] != "full"])
        return
    for which in args.which:
        name, pose = str(starts["scene"][which]), starts["pose"][which].astype(np.float64)
        scene = Scene(name)
        camera = camera_of(pose, scene.floor)
        ahead = camera[:2, 2] / np.linalg.norm(camera[:2, 2])
        tiles = []
        for kind, level in levels:
            scan = Scan(name, kind, level)
            tiles.append(np.asarray(Image.fromarray(scan(camera)).resize((448, 448), Image.LANCZOS)))
            scan.close()
        scan = Scan(name)
        scan.boxes.append(Box(camera[:2, 3] + 1.5 * ahead, yaw=math.atan2(ahead[1], ahead[0]) + 0.4))
        tiles.append(np.asarray(Image.fromarray(scan(camera)).resize((448, 448), Image.LANCZOS)))
        scan.close()
        labels = [f"{k} {l:g}" if l else k for k, l in levels] + ["box 1.5 m ahead"]
        per = 4
        rows = [np.concatenate(tiles[i : i + per] + [np.zeros_like(tiles[0])] * (per - len(tiles[i : i + per])), axis=1) for i in range(0, len(tiles), per)]
        sheet = Image.fromarray(np.concatenate(rows, axis=0))
        from PIL import ImageDraw

        draw = ImageDraw.Draw(sheet)
        for i, label in enumerate(labels):
            draw.rectangle([448 * (i % per), 448 * (i // per), 448 * (i % per) + 8 * len(label) + 8, 448 * (i // per) + 16], fill=(0, 0, 0))
            draw.text((448 * (i % per) + 4, 448 * (i // per) + 2), label, fill=(255, 255, 255))
        sheet.save(args.out / f"sheet-{which}-{name}.jpg", quality=88)
        print(f"wrote {args.out / f'sheet-{which}-{name}.jpg'}", flush=True)


if __name__ == "__main__":
    main()
