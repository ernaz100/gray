"""The UniEgoMotion paper's 3D columns, read from stored metric files (output of its eval/compute_3d_metrics.py).
Means over clips of stored per-clip values; nothing is recomputed from predictions.
Paper column -> key: Head Rot. Err. head_rot_error; Head Trans. Err. head_trans_error; MPJPE mpjpe_body; MPJPE-PA mpjpe_body_pa;
MPJPE-H mpjpe_hand; Foot Slide sliding_pred; Foot Contact contact_validity_pred. Also air_pred (EgoPriMo's 'Air', assumed) and the truth's own values."""
import json, sys
from pathlib import Path
import joblib, numpy as np

L = Path("/home/ericnazarenus/agent-workspace/gray/local"); D = L / "data"
S = D / "runs/steerv1/as_uem_nymeria_chain"
keys = (S / "clips.txt").read_text().split()
order = {k: i for i, k in enumerate((S / "all_clips.txt").read_text().split())}
PICK = np.array([order[k] for k in keys])

def mean(m, key, pick=None):
    if key not in m:
        return None
    a = np.ravel(np.asarray(m[key], dtype=float))
    if pick is not None and len(a) == len(order):
        a = a[pick]
    return float(np.nanmean(a))

def row(folder, pick=None):
    out = {}
    for task, seg in (("recon", ""), ("fore", "_seg_20"), ("gen", "_seg_0")):
        f = Path(folder) / f"metrics_3d_ee4d_{task}.pkl"
        if not f.is_file():
            out[task] = None
            continue
        m = joblib.load(f)
        r = {"n": int(len(np.ravel(m["mpjpe_body"])) if pick is None or len(np.ravel(m["mpjpe_body"])) != len(order) else len(pick))}
        # joint measures in the paper's window (whole clip for reconstruction, 2-4 s forecasting, 0-2 s generation)
        for name, key in (("head_rot", "head_rot_error"), ("head_trans", "head_trans_error"), ("mpjpe", "mpjpe_body"), ("mpjpe_pa", "mpjpe_body_pa"), ("mpjpe_h", "mpjpe_hand")):
            r[name] = mean(m, key + seg, pick)
            r[name + "_clip"] = mean(m, key, pick)
        # contact measures over the whole clip (the released model's stored values match the paper's this way)
        for name, key in (("slide", "sliding_pred"), ("contact", "contact_validity_pred"), ("air", "air_pred"), ("pene", "pene_pred"),
                          ("slide_truth", "sliding_gt"), ("contact_truth", "contact_validity_gt"), ("air_truth", "air_gt")):
            r[name] = mean(m, key, pick)
        out[task] = r
    return out

ROWS = {
    "ee4d/UniEgoMotion released": (L / "uniegomotion/exp/uem_v4b_dinov2", None),
    "ee4d/ee-v2": (D / "runs/ee-motion-v2/as_uem", None),
    "ee4d/ee-v2 height from ankles": (D / "runs/ee-motion-v2/as_uem_height", None),
    "ee4d/uem-mix-v1": (D / "ee4d-others/uem-mix-v1", None),
    "ee4d/ee-v3": (D / "ee4d-others/ee-v3", None),
    "nym3663/steerv1 planner (one window)": (D / "runs/steerv1/as_uem_nymeria_planner", None),
    "nym3663/steerv1 chained": (D / "runs/steerv1/as_uem_nymeria_chain", None),
    "nym3663/steerv1 20 steps full noise": (D / "runs/steerv1/as_uem_nymeria", None),
    "nym3663/steerv2 planner (one window)": (D / "runs/steerv2/as_uem_nymeria_planner", None),
    "nym3663/steerv2 chained": (D / "runs/steerv2/as_uem_nymeria_chain", None),
    "nym3663/steerv2-expect80 planner (one window)": (D / "runs/steerv2-expect80/as_uem_nymeria_planner", None),
    "nym3663/steerv2-expect80 chained": (D / "runs/steerv2-expect80/as_uem_nymeria_chain", None),
    "nym3663/EgoPriMo reimplementation (pinhole)": (D / "runs/egoprimo/as_uem_pinhole", None),
    "nym3663/steerv1, person's shape, 20 steps full noise": (D / "runs/steerv1/as_uem_nymeria_shape_full", None),
    "nym3663/steerv1, person's shape, planner": (D / "runs/steerv1/as_uem_nymeria_shape_planner", None),
    "nym3663/steerv2, person's shape, 20 steps full noise": (D / "runs/steerv2/as_uem_nymeria_shape_full", None),
    "nym3663/steerv2, person's shape, planner": (D / "runs/steerv2/as_uem_nymeria_shape_planner", None),
    "nym3663/steerv2-expect80, person's shape, 20 steps full noise": (D / "runs/steerv2-expect80/as_uem_nymeria_shape_full", None),
    "nym3663/steerv2-expect80, person's shape, planner": (D / "runs/steerv2-expect80/as_uem_nymeria_shape_planner", None),
    "nym3663/EgoPriMo reimplementation, person's shape": (D / "runs/egoprimo/as_uem_pinhole_shape", None),
    "nym3663/recorded through our decoder": (D / "runs/steer-codec/as_uem_nymeria", None),
    "nym3663/uem-mix-v1": (D / "nymeria-uem/uem-mix-v1", PICK),
    "nym4909/uem-mix-v1": (D / "nymeria-uem/uem-mix-v1", None),
    "nym3663/ee-v2": (D / "nymeria-uem/ee-v2", PICK),
    "nym4909/ee-v2": (D / "nymeria-uem/ee-v2", None),
}
result = {name: row(folder, pick) for name, (folder, pick) in ROWS.items()}
Path("uem_columns.json").write_text(json.dumps(result, indent=1))
f = lambda v, d=3: "   -  " if v is None else f"{v:6.{d}f}"
for task, title in (("recon", "RECONSTRUCTION (whole clip)"), ("fore", "FORECASTING (J at 2-4 s; contact over the clip)"), ("gen", "GENERATION (J at 0-2 s; contact over the clip)")):
    print(f"\n{title}\n{'':48s} n     HRot  HTrans  MPJPE  MPJPE-PA MPJPE-H  Slide  Contact  Air  | J clip J-PA clip | truth: slide contact air")
    for name, r in result.items():
        r = r[task]
        if r is None:
            print(f"{name:48s} (no file)"); continue
        print(f"{name:48s} {r['n']:5d} {f(r['head_rot'])} {f(r['head_trans'])} {f(r['mpjpe'])} {f(r['mpjpe_pa'])} {f(r['mpjpe_h'])} {f(r['slide'],2)} {f(r['contact'])} {f(r['air'])} | {f(r['mpjpe_clip'])} {f(r['mpjpe_pa_clip'])} | {f(r['slide_truth'],2)} {f(r['contact_truth'])} {f(r['air_truth'])}")
