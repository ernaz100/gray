"""The reconstruction measures of the EgoPriMo paper's Table I, from stored prediction files (CPU only).

    MPJPE       mean joint distance after ONE similarity fit (rotation, shift, scale) over the whole sequence
    PA-MPJPE    after a similarity fit per frame (what UniEgoMotion's script stores as mpjpe_body_pa)
    Root Mean   mean pelvis distance after shifting the prediction so that the pelvis of the first frame meets the recorded one
    Root Final  the same at the last frame

Bodies come from the stored SMPL-X parameters through UniEgoMotion's own evaluate_smpl (22 body joints, 10 frames a second).
The paper uses 21 common joints at 15 frames a second on 3,000 sequences of its own split; that cannot be matched here.
Checks: the unaligned joint error and the per-frame-fit error are recomputed and compared with the stored metric files.

    python egoprimo_table1.py <name>=<folder with preds_ee4d_recon.pkl, truth/ and metrics_3d_ee4d_recon.pkl> ...
    (<name>=<folder>=<file of the recorded bodies> for a folder without truth/; give folders with the same recorded bodies one after another)
"""
import json, os, sys, time
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from pathlib import Path
import numpy as np
import torch
import joblib

REPO = "/home/ericnazarenus/agent-workspace/gray/local/uniegomotion"
sys.path.insert(0, REPO)
from dataset.smpl_utils import get_smpl, evaluate_smpl  # noqa: E402
from eval.metrics import compute_similarity_transform, reconstruction_error  # noqa: E402

torch.set_num_threads(3)
OUT = Path(__file__).parent / ("egoprimo_table1_test" if os.environ.get("LIMIT") else "egoprimo_table1")
OUT.mkdir(exist_ok=True)


def joints(smpl, params):
    params = {k: (v.float() if torch.is_tensor(v) else torch.as_tensor(v).float()) for k, v in params.items()}
    kp3d, _, _ = evaluate_smpl(smpl, params)
    return kp3d[:, :22].double().numpy()


def main():
    smpl = get_smpl()
    truth_joints = {}
    for item in sys.argv[1:]:
        name, folder, *other = item.split("=")
        folder = Path(folder)
        began = time.time()
        truth_file = Path(other[0]) if other else folder / "truth" / "uniegomotion" / "ee_val_gt_for_evaluation.pkl"
        tag = str(truth_file.resolve())
        if tag not in truth_joints:
            truth = joblib.load(truth_file)
            if os.environ.get("LIMIT"):
                truth = dict(list(truth.items())[: int(os.environ["LIMIT"])])
            truth_joints = {tag: {key: joints(smpl, record["smpl_params"]) for key, record in truth.items()}}
            del truth
            print(f"truth of {len(truth_joints[tag]):,d} clips, {time.time() - began:.0f} s", flush=True)
        gt = truth_joints[tag]
        preds = joblib.load(folder / "preds_ee4d_recon.pkl")
        rows = {k: [] for k in ("mpjpe_raw", "mpjpe_sequence_fit", "mpjpe_frame_fit", "root_mean", "root_final", "frames")}
        for i, key in enumerate(gt):
            g = gt[key]
            p = joints(smpl, preds[key]["smpl_params"])
            n = min(len(g), len(p))
            g, p = g[:n], p[:n]
            rows["frames"].append(n)
            rows["mpjpe_raw"].append(np.linalg.norm(p - g, axis=-1).mean())
            fitted = compute_similarity_transform(p.reshape(-1, 3), g.reshape(-1, 3)).reshape(n, 22, 3)
            rows["mpjpe_sequence_fit"].append(np.linalg.norm(fitted - g, axis=-1).mean())
            rows["mpjpe_frame_fit"].append(float(reconstruction_error(p, g)))
            root = np.linalg.norm((p[:, 0] - p[0, 0] + g[0, 0]) - g[:, 0], axis=-1)
            rows["root_mean"].append(root.mean())
            rows["root_final"].append(root[-1])
            if (i + 1) % 500 == 0:
                print(f"{name}: {i + 1:,d} clips, {time.time() - began:.0f} s", flush=True)
        del preds
        rows = {k: np.asarray(v, dtype=float) for k, v in rows.items()}
        np.savez(OUT / f"{name}.npz", keys=np.array(list(gt)), **rows)
        stored = joblib.load(folder / "metrics_3d_ee4d_recon.pkl")
        stored = {k: np.ravel(v)[: len(rows["frames"])] for k, v in stored.items() if k in ("mpjpe_body", "mpjpe_body_pa")}
        result = {"folder": str(folder), "clips": int(len(rows["frames"])), "frames_mean": float(rows["frames"].mean()),
                  "mean over clips, m": {k: float(v.mean()) for k, v in rows.items() if k != "frames"},
                  "check": {"mpjpe_raw computed": float(rows["mpjpe_raw"].mean()), "mpjpe_body stored": float(np.mean(stored["mpjpe_body"])),
                            "largest difference in a clip": float(np.abs(rows["mpjpe_raw"] - np.ravel(stored["mpjpe_body"])).max()),
                            "mpjpe_frame_fit computed": float(rows["mpjpe_frame_fit"].mean()), "mpjpe_body_pa stored": float(np.mean(stored["mpjpe_body_pa"])),
                            "largest difference in a clip, frame fit": float(np.abs(rows["mpjpe_frame_fit"] - np.ravel(stored["mpjpe_body_pa"])).max())}}
        if os.environ.get("CLIPS"):  # a list of clip names: the means over those clips as well
            want = set(Path(os.environ["CLIPS"]).read_text().split())
            pick = np.array([key in want for key in gt])
            if 0 < pick.sum() < len(pick):
                result["clips in the list"] = int(pick.sum())
                result["mean over the clips in the list, m"] = {k: float(v[pick].mean()) for k, v in rows.items() if k != "frames"}
        (OUT / f"{name}.json").write_text(json.dumps(result, indent=1))
        print(json.dumps(result, indent=1), flush=True)
        print(f"{name} done, {time.time() - began:.0f} s", flush=True)


if __name__ == "__main__":
    main()
