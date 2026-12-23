"""HSSD training houses in the form the walks of replica/ read (Habitat env): afterwards walk.py, chooser.py, agent_score.py and penetration.py
take the house as the scene "hssd-<house>".

    ENV-HABITAT/python scenes/hssd_export.py --data DATA/hssd --out DATA/replica_hab --house 102344280

Writes <out>/hssd-<house>.npz (5 cm maps of the main floor inside the annotated rooms, and the goal objects), .vertices.npy (points on every
surface) and .ply (the triangles, for the films). The frame is z up: (x, y, z) here is Habitat's (x, z, -y).

    walkable    Habitat's navigation mesh for a body of 0.25 m radius and 1.75 m height, inside the rooms
    blocked     surface between 0.3 and 1.5 m above the floor, the rule used for Replica
"""
import argparse
import csv
import json
import struct
from pathlib import Path

import numpy as np

import hssd
import hssd_check as check

CELL, BAND, DENSITY = 0.05, (0.3, 1.5), 4000  # points per square metre
NAMES = {"couch": "sofa", "tv": "tv-screen", "toilet": "wc"}  # as replica/scene.py calls them


def z_up(p):
    return np.stack([p[..., 0], -p[..., 2], p[..., 1]], -1)


def turn(q):
    """Quaternion w, x, y, z -> rotation matrix."""
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def triangles(path):
    """The triangles (N, 3, 3) of a .glb whose positions are plain floats (all of HSSD's are)."""
    raw = Path(path).read_bytes()
    size = struct.unpack("<I", raw[12:16])[0]
    j, start = json.loads(raw[20 : 20 + size]), 20 + size + 8

    def read(k):
        a = j["accessors"][k]
        v = j["bufferViews"][a["bufferView"]]
        kind, wide = {5126: ("<f4", 4), 5125: ("<u4", 4), 5123: ("<u2", 2), 5121: ("u1", 1)}[a["componentType"]], 3 if a["type"] == "VEC3" else 1
        at, step = start + v.get("byteOffset", 0) + a.get("byteOffset", 0), v.get("byteStride", 0) or kind[1] * wide
        rows = np.frombuffer(raw, np.uint8, step * (a["count"] - 1) + kind[1] * wide, at)
        if step == kind[1] * wide:
            return rows.view(kind[0]).reshape(-1, wide)
        index = np.arange(a["count"])[:, None] * step + np.arange(kind[1] * wide)
        return np.ascontiguousarray(rows[index]).view(kind[0]).reshape(-1, wide)

    out = []

    def walk(k, above):
        n = j["nodes"][k]
        own = np.eye(4)
        if "matrix" in n:
            own = np.array(n["matrix"], float).reshape(4, 4).T
        else:
            q = n.get("rotation", [0, 0, 0, 1])
            own[:3, :3] = turn([q[3], *q[:3]]) * np.array(n.get("scale", [1, 1, 1]), float)
            own[:3, 3] = n.get("translation", [0, 0, 0])
        here = above @ own
        for p in j["meshes"][n["mesh"]]["primitives"] if "mesh" in n else []:
            v = read(p["attributes"]["POSITION"]).astype(float) @ here[:3, :3].T + here[:3, 3]
            out.append(v[read(p["indices"])[:, 0].astype(int)].reshape(-1, 3, 3))
        for child in n.get("children", []):
            walk(child, here)
    for k in j["scenes"][j.get("scene", 0)]["nodes"]:
        walk(k, np.eye(4))
    return np.concatenate(out) if out else np.zeros((0, 3, 3))


def points_on(tri, rng):
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
    count = np.floor(area * DENSITY + rng.random(len(tri))).astype(int)
    t = np.repeat(tri, count, axis=0)
    u, v = rng.random((2, len(t), 1))
    over = u + v > 1
    u, v = np.where(over, 1 - u, u), np.where(over, 1 - v, v)
    p = np.concatenate([t[:, 0] + u * (t[:, 1] - t[:, 0]) + v * (t[:, 2] - t[:, 0]), tri.reshape(-1, 3)])
    _, keep = np.unique(np.floor(p / 0.02).astype(np.int64) @ np.array([1, 1 << 20, 1 << 40]), return_index=True)
    return p[keep]


def floor_and_blocked(points, origin, walkable, level):
    """The navigation mesh floats up to 0.2 m above the floor: the height most surface points under it have, and the cells blocked above that."""
    shape = np.array(walkable.shape[::-1])
    cell = np.floor((points[:, :2] - origin) / CELL).astype(int)
    ok = ((cell >= 0) & (cell < shape)).all(1)
    p, cell = points[ok], cell[ok]
    under = walkable[cell[:, 1], cell[:, 0]] & (np.abs(p[:, 2] - level) < 0.3)
    bins, count = np.unique(np.round(p[under, 2], 2), return_counts=True)
    floor = float(bins[count.argmax()])
    band = cell[(p[:, 2] > floor + BAND[0]) & (p[:, 2] < floor + BAND[1])]
    blocked = np.zeros_like(walkable)
    blocked[band[:, 1], band[:, 0]] = True
    return floor, blocked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--house", required=True)
    a = ap.parse_args()
    hssd.check(a.data, a.house)
    kinds = {r["id"]: r["main_category"] for r in csv.DictReader(open(a.data / "semantics/objects.csv"))}
    scene = json.loads((a.data / f"scenes/{a.house}.scene_instance.json").read_text())
    files = {f.name[: -len(".object_config.json")]: f for f in (a.data / "objects").rglob("*.object_config.json")}
    marks = check.rooms(a.data, a.house)

    everything, things, unknown, cache = [triangles(a.data / f"stages/{a.house}.glb")], [], 0, {}
    for o in scene["object_instances"]:
        key = o["template_name"].split("/")[-1]
        if key not in files:
            unknown += 1
            continue
        if key not in cache:
            cache[key] = triangles(files[key].with_name(json.loads(files[key].read_text())["render_asset"]))
        R, size = turn(o["rotation"]), np.array(o.get("non_uniform_scale", [1, 1, 1]), float)
        local = cache[key] * size
        everything.append(local @ R.T + np.array(o["translation"]))
        if kinds.get(key) in check.KINDS and len(local):
            low, high = local.reshape(-1, 3).min(0), local.reshape(-1, 3).max(0)
            things.append((kinds[key], low, high, R, np.array(o["translation"])))
    tri = np.concatenate(everything)
    points = z_up(points_on(tri, np.random.default_rng(0)))

    sim = check.simulator(a.data, a.house)
    f = check.walkable(sim, *check.BODIES["human 0.25"])
    # the boxes made here against Habitat's own: a check of the reader and of the transforms
    own = sorted((k, *np.round((z @ R.T + t).mean(0), 2)) for k, l, h, R, t in things for z in [np.array([l, h])])
    theirs = sorted((k, *np.round((l + h) / 2, 2)) for k, l, h in check.goals(sim, kinds))
    apart = max([np.linalg.norm(np.array(x[1:]) - np.array(y[1:])) for x, y in zip(own, theirs)], default=0.0) if len(own) == len(theirs) else np.inf
    f.seed(0)
    samples = np.array([f.get_random_navigable_point() for _ in range(6000)])
    samples = samples[[check.inside(marks, p) is not None for p in samples]]
    heights = np.round(samples[:, 1], 1)
    values, counts = np.unique(heights, return_counts=True)
    floor = float(np.median(samples[heights == values[counts.argmax()], 1]))
    sim.close()
    near = samples[np.abs(samples[:, 1] - floor) < 0.5]
    origin = z_up(near)[:, :2].min(0) - 1.5
    shape = np.ceil((z_up(near)[:, :2].max(0) + 1.5 - origin) / CELL).astype(int)
    room, walkable = np.zeros((shape[1], shape[0]), bool), np.zeros((shape[1], shape[0]), bool)
    for row in range(shape[1]):
        for col in range(shape[0]):
            x, y = origin + (np.array([col, row]) + 0.5) * CELL
            room[row, col] = check.inside(marks, np.array([x, floor + 0.1, -y])) is not None
            walkable[row, col] = f.is_navigable(np.array([x, floor, -y], np.float32), 0.3)
    reach = 7  # cells: door openings lie between the outlines of two rooms
    padded = np.pad(room, reach)
    room = np.any([np.roll(padded, (dy, dx), (0, 1))[reach:-reach, reach:-reach] for dy in range(-reach, reach + 1) for dx in range(-reach, reach + 1) if dx * dx + dy * dy <= reach * reach], axis=0)
    walkable &= room
    floor, blocked = floor_and_blocked(points, origin, walkable, floor)
    names, centres, sizes, turns = [], [], [], []
    for kind, low, high, R, t in things:
        corners = np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])]) @ R.T + t
        middle = corners.mean(0)
        if check.inside(marks, middle) is None or not floor - 0.3 < corners[:, 1].min() < floor + 2.0:
            continue
        if R[1, 1] > 0.99:  # turned about the vertical only: the box as it lies
            angle, extent = np.arctan2(R[0, 2], R[0, 0]), np.array([high[0] - low[0], high[2] - low[2], high[1] - low[1]])
        else:
            angle, extent = 0.0, np.abs(z_up(corners.max(0) - corners.min(0)))
        c, s = np.cos(angle), np.sin(angle)
        m = z_up(middle)
        names.append(NAMES.get(kind, kind))
        centres.append([c * m[0] + s * m[1], -s * m[0] + c * m[1], m[2]])  # in the box's own frame, as Replica's files have it
        sizes.append(extent)
        turns.append([0, 0, np.sin(angle / 2), np.cos(angle / 2)])
    name = f"hssd-{a.house}"
    np.savez_compressed(a.out / f"{name}.npz", origin=origin, cell=CELL, floor=floor, walkable=walkable, blocked=blocked, names=np.array(names, dtype="<U17"),
                        centres=np.array(centres).reshape(-1, 3), sizes=np.array(sizes).reshape(-1, 3), turns=np.array(turns).reshape(-1, 4))
    keep = (points[:, 2] > floor - 0.3) & (points[:, 2] < floor + 3.0) & (points[:, :2] > origin - 1).all(1) & (points[:, :2] < origin + shape * CELL + 1).all(1)
    np.save(a.out / f"{name}.vertices.npy", points[keep].astype(np.float32))
    flat = z_up(tri).reshape(-1, 3).astype("<f4")
    face = np.empty(len(tri), dtype=[("n", "u1"), ("i", "<i4", 3)])
    face["n"], face["i"] = 3, np.arange(len(flat)).reshape(-1, 3)
    with open(a.out / f"{name}.ply", "wb") as out:
        out.write(f"ply\nformat binary_little_endian 1.0\nelement vertex {len(flat)}\nproperty float x\nproperty float y\nproperty float z\nelement face {len(tri)}\nproperty list uchar int vertex_indices\nend_header\n".encode())
        out.write(flat.tobytes() + face.tobytes())
    print(f"RES {name} floor {floor:.2f} walkable {walkable.sum() * CELL ** 2:.1f} m2, blocked on walkable {(walkable & blocked).sum() / max(walkable.sum(), 1):.1%}, "
          f"{len(names)} goal objects, boxes against Habitat's: {apart:.2f} m, {unknown} models unknown, {len(tri):,d} triangles")


if __name__ == "__main__":
    main()
