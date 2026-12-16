"""The office scan's PLY (double positions, placeholder normals) -> a PLY Habitat reads: float positions, colours, triangles."""
import sys
import numpy as np
src, dst = sys.argv[1], sys.argv[2]
with open(src, "rb") as f:
    nv = nf = 0
    while True:
        l = f.readline().decode("ascii").strip()
        if l.startswith("element vertex"): nv = int(l.split()[-1])
        if l.startswith("element face"): nf = int(l.split()[-1])
        if l == "end_header": break
    off = f.tell()
v = np.fromfile(src, dtype=np.dtype([("p", "<f8", 3), ("n", "<f8", 3), ("c", "u1", 3)]), count=nv, offset=off)
faces = np.fromfile(src, dtype=np.dtype([("k", "u1"), ("i", "<u4", 3)]), count=nf, offset=off + nv * 51)
assert (faces["k"] == 3).all() and faces["i"].max() < nv
out = np.empty(nv, dtype=np.dtype([("p", "<f4", 3), ("c", "u1", 3)]))
out["p"], out["c"] = v["p"], v["c"]
with open(dst, "wb") as f:
    f.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {nv}\nproperty float x\nproperty float y\nproperty float z\n"
             f"property uchar red\nproperty uchar green\nproperty uchar blue\nelement face {nf}\nproperty list uchar int vertex_indices\nend_header\n").encode())
    out.tofile(f)
    faces.astype(np.dtype([("k", "u1"), ("i", "<i4", 3)])).tofile(f)
print(dst, nv, "vertices", nf, "faces")
