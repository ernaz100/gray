"""The planner in a closed loop in Replica: put it somewhere in an apartment, name an object, see whether it gets there.

    env/bin/python loop.py --episodes 8 --out runs/first [--scenes frl_apartment_0 ...] [--text right|wrong|none] [--film 4]

Per episode: a start on walkable floor with a random heading, 2 to 6 m (walking distance) from the nearest object of a class,
and the sentence "C walks towards the <object>." Then, every second: the camera's view is rendered (Replica's renderer, full
textures, each picture brought to Nymeria's mean brightness), gray/head.py plans the head path of the next 5 s from the frames
so far (up to 2 s) and the sentence (4 steps, half the starting noise), and the first second of the plan is walked, frame by
frame at 15 per second. A step whose head position would be inside something (scene geometry 0.3 to 1.5 m above the floor,
the rule of gray/ground.py) or away from the floor people can stand on is not taken. ``--refused stay``: the camera turns
as planned but stays. ``--refused slide``: the part of the step along the obstacle is taken, as a body brushing along a wall.

Scored: within 1 m of the object (its box, seen from above) at the end and at any time; refused steps; how much of the
walking distance to the object was covered. ``--text wrong`` gives each episode the sentence of another object class of the
same scene and scores it against the original one: what the same starts and the same noise give when the text says something
else. ``--text none`` gives no sentence. Per second, the length of the plan (where its 5 s end) and the distance to the object
are kept, so that a stop rule (stop when the plan goes nowhere) can be scored afterwards (summary.py).

``--compare <run>`` adds the comparator (gray/compare.py, of the class token). With each plan it says what the camera should
show along the planned second; after the second is walked this is held against what the camera did show. Kept per second:
the surprise (squared error over the predicted variance) and the mismatch (squared error), against the planned poses
("plan": did what I meant to do show what I expected) and against the poses really taken ("real": is the world as
expected from where I got to). ``--pivot`` then tests the use of it: after a second that triggers, the next plan is not
drawn as usual but is another plan: of 8 drawn with full noise, the one that ends furthest from where the last plan would
have ended. Triggers: ``surprise`` (the plan's surprise above ``--level``), ``bump`` (5 or more steps of the second were
refused or slid: a bumper, not available to a camera), ``random`` (with probability ``--chance``: the same remedy at
arbitrary times).
"""
from __future__ import annotations

import argparse
import heapq
import json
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
from gray import compare, frames, head  # noqa: E402
from gray.moments import FUTURE, HISTORY  # noqa: E402
from gray.scene_worker import Text  # noqa: E402

RATE, SIDE, FINE, VIEW = 15, 224, 4, 79.6
BRIGHT = 78.4  # mean of Nymeria's pinhole pictures (gap.py)
EXPOSURE = 0.014
NEAR = 1.0  # metres from the object's box that count as there
INSIDE = 0.6  # metres from walkable floor beyond which a head is outside the rooms
PHRASE = {"sofa": "sofa", "refrigerator": "refrigerator", "sink": "sink", "table": "table", "door": "door", "chair": "chair", "bed": "bed",
          "countertop": "kitchen counter", "bin": "trash bin", "tv-screen": "television", "stair": "stairs", "cabinet": "cabinet"}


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--scenes", nargs="*", default=None, help="default: the nine apartments")
    parser.add_argument("--episodes", type=int, default=8, help="per scene")
    parser.add_argument("--seconds", type=int, default=12)
    parser.add_argument("--text", choices=["right", "wrong", "none"], default="right")
    parser.add_argument("--head-run", type=Path, default=D / "runs/head-v5")
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--noise", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--refused", choices=["stay", "slide"], default="slide", help="what a step into something does")
    parser.add_argument("--compare", type=Path, default=None, help="a comparator of the class token (gray/compare.py)")
    parser.add_argument("--pivot", choices=["none", "surprise", "bump", "random"], default="none")
    parser.add_argument("--level", type=float, default=0.0, help="--pivot surprise: the plan's surprise above which the next plan is another one")
    parser.add_argument("--chance", type=float, default=0.0, help="--pivot random: per second")
    parser.add_argument("--draws", type=int, default=8, help="plans drawn for a pivot")
    parser.add_argument("--name", default=None, help="the results go to episodes-<name>.json (default: the --text setting)")
    parser.add_argument("--film", type=int, default=0, help="keep the pictures of this many episodes per scene")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = "cuda"
    from dinov3.hub.backbones import dinov3_vits16

    model, mean, std, _config = head.load(args.head_run, device)
    backbone = dinov3_vits16(weights=str(D / "weights/dinov3_vits16.pth")).to(device).eval()
    words = Text(device, D / "clip")
    comparator, scale = compare.load(args.compare, device)[:2] if args.compare else (None, None)
    assert args.pivot != "surprise" or comparator is not None
    norm_mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    norm_std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def encode(pictures: list[np.ndarray]) -> tuple[torch.Tensor, torch.Tensor]:
        f = backbone.forward_features((torch.from_numpy(np.stack(pictures)).to(device).permute(0, 3, 1, 2) / 255 - norm_mean) / norm_std)
        grid = torch.nn.functional.avg_pool2d(f["x_norm_patchtokens"].float().reshape(-1, 14, 14, 384).permute(0, 3, 1, 2), 2).flatten(2).permute(0, 2, 1)
        return f["x_norm_clstoken"].float(), grid

    real = upright_starts()
    scenes = args.scenes or sorted(p.stem for p in (D / "replica_hab").glob("*apartment*.npz"))
    results = []
    for scene_name in scenes:
        scene = Scene(scene_name)
        renderer = None
        for task in episodes_of(scene, args.seed, args.episodes, real):
            renderer = renderer or Renderer(scene_name)
            episode, kind, row, col, far, bearing = task["episode"], task["object"], task["row"], task["col"], task["far"], task["bearing"]
            sentence = f"C walks towards the {PHRASE[task['swapped'] if args.text == 'wrong' else kind]}."
            track = [task["pose"]]
            pictures = [renderer(camera_of(track[0], scene.floor))]
            token, grid = encode(pictures)
            tokens, grids = [token[0]], [grid[0]]
            text = words(sentence) if args.text != "none" else torch.zeros(1, 768, device=device)
            generator = torch.Generator(device=device).manual_seed(task["noise"])  # the same noise for every --text setting
            first_far = float(far[row, col])
            refused, slid, walked, arrived, nearest, planned, gaps = 0, 0, 0.0, None, first_far, [], []
            again = torch.Generator(device=device).manual_seed(task["noise"] + 1)  # the noise of pivots, apart from the usual one
            dice = np.random.default_rng([args.seed, 3, task["noise"]])
            signal = {"surprise_plan": [], "surprise_real": [], "mismatch_plan": [], "mismatch_real": [], "held": [], "pivoted": []}
            pivot, last_end = False, None
            for second in range(args.seconds):
                known = min(len(track), HISTORY)
                past = np.stack(track[-known:])
                past = np.concatenate([np.repeat(past[:1], HISTORY - known, 0), past])
                image = torch.stack(tokens[-known:])
                image = torch.cat([image[:1].expand(HISTORY - known, -1), image])
                pose = torch.from_numpy(np.concatenate([past, np.repeat(past[-1:], FUTURE, 0)]).astype(np.float32)).to(device)
                batch = {"pose": pose[None], "image": image[None], "patches": grids[-1][None], "text": text[None],
                         "text_valid": torch.full((1, text.shape[0]), args.text != "none", dtype=torch.bool, device=device)}
                plan = head.sample(model, batch, mean, std, args.steps, generator, amp=True, history=known, temperature=args.noise, poses=True)[0].cpu().numpy().astype(np.float64)
                plan = place(plan, heading(track[-1]), track[-1][0], track[-1][2])
                if pivot:  # another plan: of several drawn with full noise, the one that ends furthest from where the last one would have
                    many = {key: value.expand(args.draws, *value.shape[1:]) for key, value in batch.items()}
                    drawn = head.sample(model, many, mean, std, args.steps, again, amp=True, history=known, temperature=1.0, poses=True).cpu().numpy().astype(np.float64)
                    drawn = [place(d, heading(track[-1]), track[-1][0], track[-1][2]) for d in drawn]
                    plan = max(drawn, key=lambda d: float(np.hypot(*(d[-1, [0, 2]] - last_end))))
                signal["pivoted"].append(bool(pivot))
                last_end = plan[-1, [0, 2]].copy()
                before = track[-1]
                held = 0
                planned.append(round(float(np.hypot(*(plan[-1, [0, 2]] - before[[0, 2]]))), 2))  # how far from here the plan ends
                gaps.append(round(scene.to_object(np.array([before[0], -before[2]]), kind), 2))
                new_pictures = []
                for step in range(RATE):
                    move = plan[step, [0, 2]] - (plan[step - 1, [0, 2]] if step else before[[0, 2]])
                    pose_now = plan[step].copy()
                    target, how = scene.step(track[-1][[0, 2]], move, args.refused == "slide")
                    refused += how == "refused"
                    slid += how == "slid"
                    held += how != "free"
                    walked += float(np.hypot(*(target - track[-1][[0, 2]])))
                    pose_now[[0, 2]] = target
                    pose_now[1] = float(np.clip(pose_now[1], 1.0, 2.0))
                    track.append(pose_now)
                    new_pictures.append(renderer(camera_of(pose_now, scene.floor)))
                    here = np.array([pose_now[0], -pose_now[2]])
                    gap = scene.to_object(here, kind)
                    r, c = scene.cell_of(here)
                    if 0 <= r < far.shape[0] and 0 <= c < far.shape[1] and np.isfinite(far[r, c]):
                        nearest = min(nearest, float(far[r, c]))
                    if gap <= NEAR and arrived is None:
                        arrived = (len(track) - 1) / RATE
                token, grid = encode(new_pictures)
                signal["held"].append(int(held))
                if comparator is not None:  # what the plan expected of this second, against what the camera showed
                    taken = np.concatenate([np.stack(track[-RATE:]), plan[RATE:]])
                    both = torch.from_numpy(np.stack([np.concatenate([past, plan]), np.concatenate([past, taken])]).astype(np.float32)).to(device)
                    two = {key: value.expand(2, *value.shape[1:]) for key, value in batch.items()} | {"pose": both, "target": token.new_zeros(2, FUTURE, token.shape[-1])}
                    with torch.no_grad():
                        expected, variance, _ = compare.predict(comparator, two, scale, known, amp=True)
                    error = (expected[:, :RATE] - (token - scale["image_mean"]) / scale["image_std"]) ** 2
                    for row, which in enumerate(("plan", "real")):
                        signal[f"surprise_{which}"].append(round(float((error[row] / variance[row, :RATE]).mean()), 3))
                        signal[f"mismatch_{which}"].append(round(float(error[row].mean()), 3))
                pivot = {"none": False, "bump": held >= 5, "random": bool(dice.random() < args.chance),
                         "surprise": comparator is not None and signal["surprise_plan"][-1] > args.level}[args.pivot]
                tokens += list(token)
                grids += list(grid)
                pictures += new_pictures
            end = np.array([track[-1][0], -track[-1][2]])
            result = {"scene": scene_name, "episode": episode, "object": kind, "sentence": sentence if args.text != "none" else "", "seed": args.seed, "start_m": round(first_far, 2), "bearing_deg": round(bearing), "straight_m": round(task["straight"], 2),
                      "end_to_object_m": round(scene.to_object(end, kind), 2), "there_at_end": bool(scene.to_object(end, kind) <= NEAR), "arrived_s": arrived,
                      "refused_steps": int(refused), "slid_steps": int(slid), "steps": args.seconds * RATE, "planned_m": planned, "to_object_m": gaps, **signal, "walked_m": round(walked, 2), "covered": round(1 - nearest / first_far, 3)}
            results.append(result)
            print(json.dumps(result), flush=True)
            if episode < args.film:
                np.savez_compressed(args.out / f"{scene_name}-{episode}.npz", pictures=np.stack(pictures).astype(np.uint8), track=np.stack(track),
                                    sentence=sentence, object=kind, walkable=scene.walkable, blocked=scene.blocked, goal=task["goal"], origin=scene.origin, cell=scene.cell)
        if renderer is None:
            print(f"{scene_name}: no start 2 to 6 m from any object", flush=True)
        else:
            renderer.close()
    (args.out / f"episodes-{args.name or args.text}.json").write_text(json.dumps(results, indent=1))
    if results:
        share = lambda key: float(np.mean([bool(r[key]) if key != "arrived_s" else r[key] is not None for r in results]))  # noqa: E731
        print(f"\n{len(results)} episodes, text {args.text}: there at the end {share('there_at_end'):.0%}, there at some time {share('arrived_s'):.0%}, "
              f"covered {np.mean([r['covered'] for r in results]):.0%} of the way, refused steps {np.sum([r['refused_steps'] for r in results]) / np.sum([r['steps'] for r in results]):.1%}, "
              f"episodes with a refused step {np.mean([r['refused_steps'] > 0 for r in results]):.0%}, walked {np.mean([r['walked_m'] for r in results]):.1f} m "
              f"(the way was {np.mean([r['start_m'] for r in results]):.1f} m)")


if __name__ == "__main__":
    main()
