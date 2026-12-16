#!/usr/bin/env python3
"""The named things of the office scene: the dataset's object models (they lie where they were scanned) as boxes, into data/replica_hab/TUB_2OG.npz.

    env/bin/python office/objects.py

iReplica gives 19 models of doors, chairs, tables, windows, a sofa and a drawer in the scan's own frame. The classes the
motion model was tested with in Replica are kept: door, chair, table, sofa. Added by hand: the large conference table
(the blocked region around (-1, 12.4) on the map, chairs included), which the dataset does not list.
"""
from pathlib import Path

import numpy as np
from scipy import ndimage

D = Path("/home/ericnazarenus/agent-workspace/gray/local/data")
KINDS = ("door", "chair", "table", "sofa")


def corners(path: Path) -> np.ndarray:
    with open(path, "rb") as f:
        count, kinds, inside = 0, [], False
        while True:
            line = f.readline().decode("ascii", "replace").strip()
            if line.startswith("element"):
                inside = line.startswith("element vertex")
                count = int(line.split()[-1]) if inside else count
            elif line.startswith("property") and inside:
                kinds.append(line.split()[1:])
            if line == "end_header":
                break
        offset = f.tell()
    types = {"float": "<f4", "double": "<f8", "uchar": "u1", "int": "<i4", "uint": "<u4"}
    v = np.fromfile(path, dtype=np.dtype([(name, types[kind]) for kind, name in kinds]), count=count, offset=offset)
    p = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float64)
    return np.stack([p.min(0), p.max(0)])


scene = dict(np.load(D / "replica_hab/TUB_2OG.npz"))
names, centres, sizes = [], [], []
for path in sorted((D / "ireplica/object_models").glob("TUB_*.ply")):
    kind = next((k for k in KINDS if k in path.stem), None)
    if kind is None:
        continue
    low, high = corners(path)
    names.append(kind); centres.append((low + high) / 2); sizes.append(high - low)
    print(f"{path.stem:30s} {kind:6s} centre {np.round((low + high) / 2, 2)} size {np.round(high - low, 2)}")
labels, _ = ndimage.label(scene["blocked"], np.ones((3, 3)))
col, row = np.floor((np.array([-1.0, 12.4]) - scene["origin"]) / float(scene["cell"])).astype(int)
assert labels[row, col], "no blocked cell at the conference table"
rows, cols = np.nonzero(labels == labels[row, col])
low = scene["origin"] + np.array([cols.min(), rows.min()]) * float(scene["cell"])
high = scene["origin"] + (np.array([cols.max(), rows.max()]) + 1) * float(scene["cell"])
names.append("table"); centres.append(np.array([*(low + high) / 2, 0.4])); sizes.append(np.array([*(high - low), 0.8]))
print(f"{'conference table (by hand)':30s} table  centre {np.round(centres[-1], 2)} size {np.round(sizes[-1], 2)}")
scene.update(names=np.array(names), centres=np.array(centres), sizes=np.array(sizes), turns=np.tile([0.0, 0.0, 0.0, 1.0], (len(names), 1)))
np.savez_compressed(D / "replica_hab/TUB_2OG.npz", **scene)
print({k: int((np.array(names) == k).sum()) for k in KINDS})
