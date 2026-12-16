"""The office scan (iReplica TUB_2OG) as the closed loop wants a scene: data/replica_hab/TUB_2OG.npz, as export_scenes.py writes for Replica.

On a 5 cm grid, z up: blocked (scan vertices between 0.3 and 1.5 m above the floor, the rule used for Replica), walkable
(floor seen there, and 0.15 m or more from anything blocked; Replica's came from Habitat's navigation mesh), the floor height.
No labelled objects (office/objects.py adds them: run it after this). Also keeps every vertex of the full mesh for the
whole-body measure (replica/penetration.py). Then the check: where the three recorded head cameras were, against these maps.
"""
import json
import numpy as np
from scipy import ndimage
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = "/home/ericnazarenus/agent-workspace/gray/local/data"
CELL, BAND, CLEAR = 0.05, (0.3, 1.5), 0.15
path = f"{D}/ireplica/scene/mesh/119M.ply"
with open(path, "rb") as f:
    while True:
        l = f.readline().decode("ascii").strip()
        if l.startswith("element vertex"): count = int(l.split()[-1])
        if l == "end_header": break
    offset = f.tell()
v = np.memmap(path, dtype=np.dtype([("p", "<f8", 3), ("n", "<f8", 3), ("c", "u1", 3)]), mode="r", offset=offset, shape=(count,))
lo, hi = np.array([np.inf, np.inf]), np.array([-np.inf, -np.inf]); zs = []
for a in range(0, count, 4_000_000):
    p = np.asarray(v["p"][a:a + 4_000_000]); lo = np.minimum(lo, p[:, :2].min(0)); hi = np.maximum(hi, p[:, :2].max(0)); zs.append(np.histogram(p[:, 2], bins=np.arange(-1, 1, 0.01))[0])
hist = np.sum(zs, 0); floor = float(np.arange(-1, 1, 0.01)[hist.argmax()] + 0.005)
origin = lo - 0.5; shape = np.ceil((hi + 0.5 - origin) / CELL).astype(int)
seen = np.zeros((shape[1], shape[0]), bool); blocked = np.zeros_like(seen); level = np.full(seen.shape, np.nan, np.float32)
for a in range(0, count, 4_000_000):
    p = np.asarray(v["p"][a:a + 4_000_000]); cell = np.floor((p[:, :2] - origin) / CELL).astype(int)
    low = np.abs(p[:, 2] - floor) < 0.10; seen[cell[low, 1], cell[low, 0]] = True; level[cell[low, 1], cell[low, 0]] = p[low, 2]
    band = (p[:, 2] > floor + BAND[0]) & (p[:, 2] < floor + BAND[1]); blocked[cell[band, 1], cell[band, 0]] = True
floor_map = ndimage.binary_closing(seen, np.ones((3, 3)))
walkable = floor_map & (ndimage.distance_transform_edt(~blocked) * CELL >= CLEAR)
labels, n = ndimage.label(walkable, np.ones((3, 3))); sizes = np.bincount(labels.ravel())[1:]
print(f"{count:,d} vertices; floor at z = {floor:.3f}; grid {shape[0]} x {shape[1]}; floor seen {seen.sum() * CELL**2:.0f} m2, blocked cells {blocked.sum():,d}, "
      f"walkable {walkable.sum() * CELL**2:.0f} m2 in {n} pieces, the largest {np.sort(sizes)[::-1][:5] * CELL**2} m2")
tiles = {}
for r in range(0, shape[1], 200):
    for c in range(0, shape[0], 200):
        part = level[r:r + 200, c:c + 200]
        if np.isfinite(part).sum() > 2000: tiles[(r, c)] = float(np.nanmedian(part))
print("floor height per 10 m tile: min %.3f max %.3f over %d tiles" % (min(tiles.values()), max(tiles.values()), len(tiles)))
np.save(f"{D}/replica_hab/TUB_2OG.vertices.npy", np.asarray(v["p"], dtype=np.float32))  # for replica/penetration.py: every vertex of the full mesh
empty = np.zeros((0, 3))
np.savez_compressed(f"{D}/replica_hab/TUB_2OG.npz", origin=origin, cell=CELL, floor=floor, walkable=walkable, blocked=blocked,
                    names=np.array([], dtype="<U1"), centres=empty, sizes=empty, turns=np.zeros((0, 4)))

fig, ax = plt.subplots(figsize=(13, 13 * shape[1] / shape[0]), dpi=120)
img = np.full(seen.shape + (3,), 255, np.uint8); img[floor_map] = (225, 225, 225); img[walkable] = (190, 225, 190); img[blocked] = (40, 40, 40)
ax.imshow(img, origin="lower", extent=[origin[0], origin[0] + shape[0] * CELL, origin[1], origin[1] + shape[1] * CELL])
for rec, col in (("SUB6_TUB_2OG_multiroom.03", "#e6194b"), ("SUB6_TUB_2OG_multiroom.05", "#1f77ff"), ("SUB6_TUB_2KIT_realdemo.06", "#e69f00")):
    cam = json.load(open(f"{D}/ireplica/camera_localization/{rec}.json"))
    pos = np.array([cam[k]["position"] for k in sorted(cam) if cam[k] and cam[k].get("position")], float)
    cell = np.floor((pos[:, :2] - origin) / CELL).astype(int)
    on_walk, on_block, on_floor = walkable[cell[:, 1], cell[:, 0]], blocked[cell[:, 1], cell[:, 0]], floor_map[cell[:, 1], cell[:, 0]]
    runs = np.flatnonzero(np.diff(np.concatenate([[0], on_block.astype(int), [0]])) == 1)
    print(f"{rec}: {len(pos)} poses; camera height {np.median(pos[:, 2] - floor):.2f} m (5 to 95 %: {np.percentile(pos[:, 2] - floor, 5):.2f} to {np.percentile(pos[:, 2] - floor, 95):.2f}); "
          f"over walkable {on_walk.mean():.1%}, over floor {on_floor.mean():.1%}, over blocked {on_block.mean():.1%} in {len(runs)} stretches")
    ax.plot(pos[:, 0], pos[:, 1], color=col, lw=1.6, label=rec); ax.plot(pos[on_block, 0], pos[on_block, 1], ".", color="red", ms=5)
ax.legend(loc="upper right"); ax.set_aspect("equal"); ax.set_xlim(-26, 12); ax.set_ylim(-22, 20); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
ax.set_title("green: walkable; black: blocked (0.3 to 1.5 m above the floor); red dots: the recorded camera over a blocked cell")
fig.tight_layout(); fig.savefig("map.jpg", pil_kwargs={"quality": 88})
