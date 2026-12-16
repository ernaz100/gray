"""The office scan drawn by Habitat from recorded camera poses, next to the video frames of the same moments."""
import json, os, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
from PIL import Image
L = Path("/home/ericnazarenus/agent-workspace/gray/local"); D = L / "data/ireplica"; R = Path("/home/ericnazarenus/agent-workspace/gray/repo/replica")
rec, frames, size, hfov = sys.argv[1], [int(x) for x in sys.argv[2].split(",")], 672, float(sys.argv[3])
cam = json.load(open(D / f"camera_localization/{rec}.json"))
def rot(q):
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
pipe = Path(tempfile.mkdtemp(prefix="gray-habitat-")) / "frames"; os.mkfifo(pipe)
began = time.time()
proc = subprocess.Popen([str(L / "env-habitat/bin/python"), str(R / "flat_server.py"), "TUB_2OG", str(pipe), str(size), str(hfov)], stdin=subprocess.PIPE, stderr=open("habitat.err", "w"), stdout=subprocess.DEVNULL, cwd=str(R))
out = open(pipe, "rb"); print(f"scene loaded in {time.time() - began:.1f} s", flush=True)
tiles = []
for n in frames:
    c = cam[f"{n:06d}"]; M = np.eye(4); M[:3, :3] = rot(c["quaternion"]); M[:3, 3] = c["position"]
    t = time.time(); proc.stdin.write(np.ascontiguousarray(M, "<f8").tobytes()); proc.stdin.flush()
    raw = out.read(size * size * 3); took = time.time() - t
    drawn = np.frombuffer(raw, np.uint8).reshape(size, size, 3)
    real = Image.open(f"frames/{rec}-{n}.jpg"); w, h = real.size
    real = real.crop(((w - h) // 2, 0, (w + h) // 2, h)).resize((size, size), Image.LANCZOS)
    tiles.append(np.concatenate([np.asarray(real), drawn], axis=0)); print(n, f"{took*1000:.0f} ms", "black share", float((drawn.sum(-1) == 0).mean().round(3)), flush=True)
proc.stdin.close(); proc.wait(timeout=60); out.close(); os.unlink(pipe); os.rmdir(pipe.parent)
Image.fromarray(np.concatenate(tiles, axis=1)).save(f"check-{rec}.jpg", quality=88)
