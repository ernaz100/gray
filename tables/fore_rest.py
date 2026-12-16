"""Forecasting 2 to 8 s on the 3,663 clips with clips that end early handled (as gray/egoprimo_as_uem.py's table does).
Clip lengths are inferred from the clip names, and the inference is checked against the entry counts of the stored metric files."""
import joblib, numpy as np
from pathlib import Path
D = Path('/home/ericnazarenus/agent-workspace/gray/local/data')
S = D / 'runs/steerv1/as_uem_nymeria_chain'
allc = (S / 'all_clips.txt').read_text().split()
keys = (S / 'clips.txt').read_text().split()
order = {k: i for i, k in enumerate(allc)}
def length(key, ceil):
    name, first, rest = key.split('___')
    last, k = rest.split('_start_')
    n30 = int(last) - int(first) + 1
    n10 = -(-n30 // 3) if ceil else n30 // 3
    return min(80, n10 - int(k))
for ceil in (True, False):
    L = np.array([length(k, ceil) for k in allc])
    print('ceil' if ceil else 'floor', 'lengths: min', L.min(), 'max', L.max(), 'share of 80:', (L == 80).mean().round(4),
          {b: [int((L > b + more).sum()) for more in (0, 1, 2, 5, 10, 19)] for b in (40, 60)})
L = np.array([length(k, True) for k in allc])
def corrected(folder, task, key, stretches, subset_keys, own_order=None):
    m = joblib.load(Path(folder) / f'metrics_3d_ee4d_{task}.pkl')
    o = own_order or order
    names = list(o)
    Ls = np.array([L[order[k]] for k in names])
    parts = []
    for s in stretches:
        v = np.ravel(np.asarray(m[key + s]))
        if len(v) == len(names):
            parts.append(v[[o[k] for k in subset_keys]])
            continue
        b = int(s.rsplit('_', 1)[1])
        has = next(Ls > b + more for more in range(40) if int((Ls > b + more).sum()) == len(v))
        at = np.cumsum(has) - 1
        parts.append(v[[at[o[k]] for k in subset_keys if has[o[k]]]])
    return float(np.nanmean(np.concatenate(parts)) * 100)
segs = {'fore 2-8': ('fore', ('_seg_20', '_seg_40', '_seg_60')), 'gen 4-8': ('gen', ('_seg_40', '_seg_60'))}
own = {k: i for i, k in enumerate(keys)}
for label, (task, st) in segs.items():
    for name, folder, oo in (('uem-mix-v1', D / 'nymeria-uem/uem-mix-v1', None), ('ee-v2', D / 'nymeria-uem/ee-v2', None),
                             ('egoprimo-pinhole', D / 'runs/egoprimo/as_uem_pinhole', own), ('steerv1 chain', S, own),
                             ('steerv2 chain', D / 'runs/steerv2/as_uem_nymeria_chain', own), ('steerv2-expect80 chain', D / 'runs/steerv2-expect80/as_uem_nymeria_chain', own)):
        print(f"{label:9s} {name:24s} joint {corrected(folder, task, 'mpjpe_body', st, keys, oo):8.3f} / aligned {corrected(folder, task, 'mpjpe_body_pa', st, keys, oo):7.3f}")
