"""Stage 1b: the views of replica_views.npz again with Replica's full HDR textures (render_poses, built in ../replica-sdk)."""
import subprocess, sys, numpy as np
from pathlib import Path
from paths import LOCAL as L, WORK
tmp = Path(sys.argv[1]); exposures = [float(x) for x in sys.argv[2:]]
v = np.load(WORK / 'replica_views.npz'); out = {f'{e:g}': np.zeros(v['image'].shape, dtype=np.float16) for e in exposures}
for scene in np.unique(v['scene']):
    k = np.flatnonzero(v['scene'] == scene); v['camera'][k].astype('<f8').tofile(tmp / 'p.bin'); R = L / 'data/replica' / scene
    glass = R / 'glass.sur'
    for e in exposures:
        subprocess.run([str(L / 'replica-sdk/build/ReplicaSDK/render_poses'), str(R / 'mesh.ply'), str(R / 'textures'), str(glass) if glass.exists() else '-',
                        str(tmp / 'p.bin'), str(tmp / 'o.raw'), '896', '79.6', str(e)], check=True, capture_output=True)
        o = np.fromfile(tmp / 'o.raw', np.uint8).reshape(len(k), 224, 4, 224, 4, 3).astype(np.float32).mean((2, 4))
        out[f'{e:g}'][k] = o
    print(scene, len(k), {e: round(float(out[e][k].astype(np.float32).mean()), 1) for e in out}, flush=True)
np.savez(WORK / 'replica_views_hdr.npz', **out)
print({e: round(float(a.astype(np.float32).mean()), 1) for e, a in out.items()})
