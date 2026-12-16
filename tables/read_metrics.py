"""Light read of stored metric files (UniEgoMotion's compute_3d_metrics.py output): means only, nothing recomputed from predictions."""
import sys
from pathlib import Path
import joblib
import numpy as np

L = Path("/home/ericnazarenus/agent-workspace/gray/local")
D = L / "data"

STRETCH = {
    "recon whole": ("recon", ("",)),
    "recon 0-4": ("recon", ("_seg_0", "_seg_20")),
    "gen 0-2": ("gen", ("_seg_0",)),
    "gen 0-4": ("gen", ("_seg_0", "_seg_20")),
    "gen 4-8": ("gen", ("_seg_40", "_seg_60")),
    "gen whole": ("gen", ("",)),
    "fore 2-4": ("fore", ("_seg_20",)),
    "fore 2-8": ("fore", ("_seg_20", "_seg_40", "_seg_60")),
    "fore whole": ("fore", ("",)),
}


def show(name, folder, pick=None, keys_once=False):
    folder = Path(folder)
    print(f"== {name}  [{folder}]")
    cache = {}
    for label, (task, segs) in STRETCH.items():
        f = folder / f"metrics_3d_ee4d_{task}.pkl"
        if not f.is_file():
            print(f"   {label:12s} (no file)")
            continue
        if task not in cache:
            cache[task] = joblib.load(f)
            if keys_once and len(cache) == 1:
                m = cache[task]
                print("   keys:", [k for k in m.keys()][:60])
        m = cache[task]

        def val(key):
            parts = []
            for s in segs:
                if key + s not in m:
                    return float("nan")
                a = np.asarray(m[key + s])
                parts.append(np.ravel(a[pick] if pick is not None else a))
            return float(np.nanmean(np.concatenate(parts)) * 100)

        n = len(np.asarray(m["mpjpe_body"]))
        slide = float(np.nanmean(np.ravel(m["sliding_pred"]))) if "sliding_pred" in m else float("nan")
        print(f"   {label:12s} joint {val('mpjpe_body'):7.2f} / aligned {val('mpjpe_body_pa'):6.2f} / head {val('head_trans_error'):6.2f}   slide(all) {slide:5.2f}  n={n if pick is None else len(pick)}")


if __name__ == "__main__":
    which = sys.argv[1]
    if which == "nymeria":
        S = D / "runs/steerv1/as_uem_nymeria_chain"
        keys = (S / "clips.txt").read_text().split()
        order = {k: i for i, k in enumerate((S / "all_clips.txt").read_text().split())}
        rows = np.array([order[k] for k in keys])
        print("all clips", len(order), "scored", len(rows))
        show("uem-mix-v1, all 4,909", D / "nymeria-uem/uem-mix-v1", keys_once=True)
        show("uem-mix-v1, the 3,663", D / "nymeria-uem/uem-mix-v1", rows)
        show("ee-v2, all 4,909", D / "nymeria-uem/ee-v2")
        show("ee-v2, the 3,663", D / "nymeria-uem/ee-v2", rows)
        show("egoprimo reimpl pinhole (3,663)", D / "runs/egoprimo/as_uem_pinhole")
        show("egoprimo reimpl fisheye (1,397)", D / "runs/egoprimo/as_uem_fisheye")
    elif which == "ee4d":
        show("UniEgoMotion released, Ego-Exo4D val", L / "uniegomotion/exp/uem_v4b_dinov2", keys_once=True)
        show("ee-v2 (as_uem), Ego-Exo4D val", D / "runs/ee-motion-v2/as_uem")
        show("ee-v2 (as_uem_height), Ego-Exo4D val", D / "runs/ee-motion-v2/as_uem_height")
