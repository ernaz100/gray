#!/usr/bin/env python3
"""What the FID of our rows sees: the recorded clips and one reference file scored after changes; no model is run.

    cd local/uniegomotion && PYTHONPATH=.:<stmc>/pydeps env-uem/bin/python <repo>/tables/fid_why.py --out <file.json> \
        --reference <prediction folder> [--motion name=<prediction folder> ...]

``--reference`` is a folder as tables/semantic.py reads it (preds_ee4d_recon.pkl and truth/uniegomotion/); meant for the
recorded bodies through our decoder (``gray.steer_as_uem write --codec``). In TMR's feature space, against the recorded clips:

    recorded, average shape   the recorded bodies with the average body shape (betas 0): what the shape alone costs
    recorded, smoothed        the recorded joints averaged over 3 frames of the 10 a second (weights 1, 2, 1): how the measure takes smoothing
    reference                 the file as it is, the FID split into the part of the two means and the part of the two spreads
    reference, smoothed       its joints averaged the same way: lower if the file's cost is jitter, higher if it is smoothness

and from the joints alone (10 a second, 22 joints), for the recorded clips, the reference and every ``--motion`` folder: the
pelvis speed, the speed of the joints relative to the pelvis, the size of the joints' acceleration, as means over the clips.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset.smpl_utils import evaluate_smpl, get_smpl  # noqa: E402
from eval.compute_semantic_metrics import upsample_in_time  # noqa: E402
from eval.metrics import calculate_activation_statistics_normalized, calculate_frechet_distance  # noqa: E402
from semantic import encoder  # noqa: E402
from utils.guofeats import joints_to_guofeats  # noqa: E402
from utils.torch_utils import to_device  # noqa: E402


def joints_of(smpl, records: dict, keys: list[str], device, average_shape: bool = False) -> list[torch.Tensor]:
    out = []
    for key in keys:
        params = to_device(records[key]["smpl_params"], device)
        if average_shape:
            params = {**params, "betas": torch.zeros_like(params["betas"])}
        out.append(evaluate_smpl(smpl, params)[0][:, :22].cpu())
    return out


def smoothed(joints: torch.Tensor) -> torch.Tensor:
    return torch.cat([joints[:1], 0.25 * joints[:-2] + 0.5 * joints[1:-1] + 0.25 * joints[2:], joints[-1:]], dim=0)


def embed(forward, joints: list[torch.Tensor], change=None) -> tuple[np.ndarray, float]:
    """Embeddings (N, 256) and the share of frames the features flag a foot as down."""
    out, down = [], []
    for clip in joints:
        feats = joints_to_guofeats(upsample_in_time(clip if change is None else change(clip)))
        out.append(forward(feats.numpy()[None]))
        down.append(float((feats[:, -4:] > 0.5).float().mean()))
    return torch.cat(out, dim=0).numpy(), float(np.mean(down))


def fid(truth: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    mu_t, sigma_t = calculate_activation_statistics_normalized(truth)
    mu_p, sigma_p = calculate_activation_statistics_normalized(pred)
    whole, means = float(calculate_frechet_distance(mu_p, sigma_p, mu_t, sigma_t)), float(((mu_p - mu_t) ** 2).sum())
    unit = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)  # noqa: E731
    return {"fid": whole, "of_the_means": means, "of_the_spreads": whole - means, "spread_recorded": float(np.trace(sigma_t)), "spread_this": float(np.trace(sigma_p)),
            "semantic_similarity": float(((unit(truth) * unit(pred)).sum(-1) / 2 + 0.5).mean())}


def motion(joints: list[torch.Tensor]) -> dict[str, float]:
    pelvis, pose, accel = [], [], []
    for clip in joints:
        pelvis.append(float((clip[1:, 0] - clip[:-1, 0]).norm(dim=-1).mean() * 10))
        local = clip[:, 1:] - clip[:, :1]
        pose.append(float((local[1:] - local[:-1]).norm(dim=-1).mean() * 10))
        accel.append(float((clip[2:] - 2 * clip[1:-1] + clip[:-2]).norm(dim=-1).mean() * 100))
    return {"pelvis_m_per_s": float(np.mean(pelvis)), "joints_about_pelvis_m_per_s": float(np.mean(pose)), "acceleration_m_per_s2": float(np.mean(accel))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--motion", nargs="*", default=[], help="name=<prediction folder>: the joint measures of its reconstruction file as well")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tmr", type=Path, default=Path("/home/ericnazarenus/agent-workspace/gray/local/stmc/TMR"))
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    smpl, forward = get_smpl().to(device), encoder(args.tmr, device)
    began, result = time.time(), {"features": {}, "joints": {}}

    def note(name: str) -> None:
        print(f"{time.time() - began:5.0f} s  {name}: " + json.dumps(result["features"].get(name) or result["joints"].get(name)), flush=True)
        args.out.write_text(json.dumps(result, indent=1))

    records = joblib.load(args.reference / "truth/uniegomotion/ee_val_gt_for_evaluation.pkl")
    keys = list(records)[: args.limit]
    recorded, average = joints_of(smpl, records, keys, device), joints_of(smpl, records, keys, device, average_shape=True)
    del records
    reference = joints_of(smpl, joblib.load(args.reference / "preds_ee4d_recon.pkl"), keys, device)
    result["clips"] = len(keys)
    for name, joints in (("recorded", recorded), ("reference", reference)):
        result["joints"][name] = motion(joints)
        note(name)
    for item in args.motion:
        name, folder = item.split("=", 1)
        result["joints"][name] = motion(joints_of(smpl, joblib.load(Path(folder) / "preds_ee4d_recon.pkl"), keys, device))
        note(name)
    truth, down = embed(forward, recorded)
    result["foot_down_recorded"] = down
    for name, joints, change in (("recorded, average shape", average, None), ("recorded, smoothed", recorded, smoothed), ("reference", reference, None), ("reference, smoothed", reference, smoothed)):
        this, down = embed(forward, joints, change)
        result["features"][name] = fid(truth, this) | {"foot_down": down}
        note(name)


if __name__ == "__main__":
    main()
