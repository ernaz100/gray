"""Top view of the office scan (the vertices below 2.4 m, coloured, highest wins) with the recorded camera paths and the named objects."""
import json, sys, glob, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
D = "/home/ericnazarenus/agent-workspace/gray/local/data/ireplica"
def read(path):
    with open(path, "rb") as f:
        n = 0
        while True:
            l = f.readline().decode("ascii", "replace").strip()
            if l.startswith("element vertex"): n = int(l.split()[-1])
            if l == "end_header": break
        off = f.tell()
    return np.fromfile(path, dtype=np.dtype([("p", "<f8", 3), ("n", "<f8", 3), ("c", "u1", 3)]), count=n, offset=off)
v = read(f"{D}/scene/mesh/10M.ply")
p, c = v["p"], v["c"]
keep = (p[:, 2] > -0.3) & (p[:, 2] < 2.4)
p, c = p[keep], c[keep]
cell = 0.04
lo = p[:, :2].min(0)
ij = ((p[:, :2] - lo) / cell).astype(int)
shape = ij.max(0) + 1
order = np.argsort(p[:, 2])  # highest last: wins
img = np.full((shape[1], shape[0], 3), 255, np.uint8)
img[ij[order, 1], ij[order, 0]] = c[order]
height = np.full((shape[1], shape[0]), np.nan); height[ij[order, 1], ij[order, 0]] = p[order, 2]
fig, ax = plt.subplots(figsize=(15, 15 * shape[1] / shape[0]), dpi=110)
ax.imshow(img, origin="lower", extent=[lo[0], lo[0] + shape[0] * cell, lo[1], lo[1] + shape[1] * cell])
colours = {"SUB6_TUB_2OG_multiroom.03": "#e6194b", "SUB6_TUB_2OG_multiroom.05": "#1f77ff", "SUB6_TUB_2KIT_realdemo.06": "#12a150"}
for rec, col in colours.items():
    cam = json.load(open(f"{D}/camera_localization/{rec}.json"))
    pos = np.array([cam[k]["position"] if cam[k] and cam[k].get("position") else [np.nan] * 3 for k in sorted(cam)], float)
    ax.plot(pos[:, 0], pos[:, 1], color=col, lw=2, label=f"{rec}: {np.isfinite(pos[:,0]).sum()} of {len(pos)} frames placed")
    ok = np.flatnonzero(np.isfinite(pos[:, 0]))
    ax.plot(*pos[ok[0], :2], "o", color=col, ms=9, mec="k")
seen = {}
for path in sorted(glob.glob(f"{D}/object_locations/*/*.json")):
    o = json.load(open(path)); name = os.path.basename(path)[:-5]
    first = np.array(o["locations"][0]["position"]) if o.get("locations") else None
    seen.setdefault(name, (o.get("center"), first))
for name, (center, first) in seen.items():
    if first is not None:
        ax.plot(first[0], first[1], "s", color="yellow", mec="k", ms=7)
        ax.annotate(name.split("_", 2)[-1], (first[0], first[1]), xytext=(4, 4), textcoords="offset points", fontsize=9, color="k", bbox=dict(fc="white", ec="none", alpha=0.7, pad=1))
ax.legend(loc="upper right", fontsize=10); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_aspect("equal")
fig.tight_layout(); fig.savefig("top.jpg", pil_kwargs={"quality": 88})
print("kept vertices", len(p), "grid", shape, "objects", {k: (None if v[1] is None else np.round(v[1], 2).tolist()) for k, v in seen.items()})
np.savez_compressed("top.npz", img=img, height=height.astype(np.float32), lo=lo, cell=cell)
