"""Stage 0 (torch env): anchored now-poses of held-out Nymeria moments, to place cameras in Replica as people wear them."""
import sys, json, numpy as np, torch
from pathlib import Path
from paths import DATA, REPO, WORK
sys.path.insert(0, str(REPO))
from gray import frames
D = DATA
m = dict(np.load(D / 'moments/moments.npz'))
local = {p.name for p in (D / 'grids').iterdir()}
rows = np.flatnonzero(m['subset'] & m['held'] & np.isin(m['sequence'], sorted(local)))
rng = np.random.default_rng(0); rows = rng.permutation(rows)[:4000]
out = []
for r in rows:
    t = np.load(D / 'tracks' / f"{m['sequence'][r]}.npz"); now = int(m['now'][r])
    if not t['valid'][now]: continue
    p = torch.from_numpy(t['pose'][now][None, None].astype(np.float32))
    out.append(frames.anchor(p, torch.zeros(1, dtype=torch.long))[0, 0].numpy())
out = np.stack(out)
R = frames.matrix(torch.from_numpy(out[:, 3:])).numpy()
print(len(out), 'poses; height median', np.median(out[:, 1]).round(3), 'p5/p95', np.percentile(out[:, 1], [5, 95]).round(2))
for i, n in enumerate('x y z'.split()):
    print('camera', n, 'axis in the anchored frame, median:', np.median(R[:, :, i], 0).round(2))
print('det', np.linalg.det(R[:5]).round(3))
f = R[:, :, 2]; print('pitch of view below horizontal, deg: median', np.degrees(np.median(-np.arcsin(f[:, 1]))).round(1), 'p5/p95', np.degrees(np.percentile(-np.arcsin(f[:, 1]), [5, 95])).round(1))
np.save(WORK / 'real_poses.npy', out)
