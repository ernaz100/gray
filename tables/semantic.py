#!/usr/bin/env python3
"""Semantic similarity and FID of predicted bodies in TMR's feature space, as UniEgoMotion's eval/compute_semantic_metrics.py
computes them (UniEgoMotion's environment; GPU or CPU).

    cd local/uniegomotion && PYTHONPATH=.:<stmc>/pydeps env-uem/bin/python <repo>/tables/semantic.py --out <folder> name=<prediction folder> ...

A prediction folder holds preds_ee4d_{recon,gen,fore}.pkl and truth/uniegomotion/ee_val_gt_for_evaluation.pkl (or give
--truth <file> for all). The measures are those of the UniEgoMotion paper's tables and, by assumption, the EgoPriMo
paper's "SemSim" and "M-FID" (that paper gives no formula):

    semantic similarity   per clip the cosine of the TMR motion embeddings of the predicted and the recorded body, mapped to
                          0..1 (cos / 2 + 0.5); the mean over clips
    FID                   Frechet distance between the predicted and the recorded clips' embeddings (each scaled to length 1)

Everything follows that script line by line (22 joints at 10 frames a second, brought to three times the rate, turned
into the features of Guo et al., one embedding per clip from the encoder's mean). What differs: the embeddings are kept
(<out>/<name>_<task>.npz), so that the numbers can also be given for a subset of the clips (--clips), and the model is
loaded without its text part. The TMR model is the published one (models/tmr_humanml3d_guoh3dfeats of
github.com/Mathux/TMR), set up as github.com/nv-tlabs/stmc says; --tmr is its folder.

Check: UniEgoMotion as released must give what its paper prints (reconstruction 0.918 and 0.027, forecasting 0.849 and
0.047, generation 0.817 and 0.043).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import torch

from dataset.smpl_utils import evaluate_smpl, get_smpl
from eval.compute_semantic_metrics import get_sim_matrix, upsample_in_time
from eval.metrics import calculate_activation_statistics_normalized, calculate_frechet_distance
from utils.guofeats import joints_to_guofeats
from utils.torch_utils import to_device


def encoder(folder: Path, device):
    """Motions (list of (T, 263) arrays) -> embeddings (N, 256): mtt/load_tmr_model.py of stmc without the text model."""
    here = os.getcwd()
    sys.path.append(str(folder))
    os.chdir(folder)
    from hydra.utils import instantiate
    from src.config import read_config
    from src.data.collate import collate_x_dict
    from src.load import load_model_from_cfg

    cfg = read_config("models/tmr_humanml3d_guoh3dfeats")
    model = load_model_from_cfg(cfg, "last", eval_mode=True, device=device)
    normalizer = instantiate(cfg.data.motion_loader.normalizer)
    os.chdir(here)
    sys.path.remove(str(folder))

    def forward(motions):
        motions = [normalizer(torch.from_numpy(m).to(torch.float)).to(device) for m in motions]
        x = collate_x_dict([{"x": m, "length": len(m)} for m in motions])
        with torch.inference_mode():
            return model.encode(x, sample_mean=True).cpu()

    return forward


def embed(smpl, forward, records: dict, keys: list[str], device) -> torch.Tensor:
    out = []
    for key in keys:
        joints, _, _ = evaluate_smpl(smpl, to_device(records[key]["smpl_params"], device))
        feats = joints_to_guofeats(upsample_in_time(joints[:, :22].cpu()))
        out.append(forward(feats.numpy()[None]))
    return torch.cat(out, dim=0)


def score(truth: torch.Tensor, pred: torch.Tensor) -> dict[str, float]:
    similarity = (torch.diag(get_sim_matrix(truth, pred)) / 2 + 0.5).numpy()
    mu_t, sigma_t = calculate_activation_statistics_normalized(truth.numpy())
    mu_p, sigma_p = calculate_activation_statistics_normalized(pred.numpy())
    return {"clips": int(len(similarity)), "semantic_similarity": float(similarity.mean()), "fid": float(calculate_frechet_distance(mu_p, sigma_p, mu_t, sigma_t))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("runs", nargs="+", help="name=<prediction folder>")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--truth", type=Path, default=None, help="ee_val_gt_for_evaluation.pkl for every run; default: <folder>/truth/uniegomotion/")
    parser.add_argument("--clips", type=Path, default=None, help="a file of clip names: the numbers are also given for these alone")
    parser.add_argument("--tasks", nargs="+", default=["recon", "fore", "gen"])
    parser.add_argument("--tmr", type=Path, default=Path("/home/ericnazarenus/agent-workspace/gray/local/stmc/TMR"))
    parser.add_argument("--limit", type=int, default=None, help="only the first clips, for a test")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)
    smpl = get_smpl().to(device)
    forward = encoder(args.tmr, device)
    subset = set(args.clips.read_text().split()) if args.clips else None
    truths, result = {}, {}
    for item in args.runs:
        name, folder = item.split("=", 1)
        folder = Path(folder)
        truth_file = (args.truth or folder / "truth/uniegomotion/ee_val_gt_for_evaluation.pkl").resolve()
        for task in args.tasks:
            began = time.time()
            preds = joblib.load(folder / f"preds_ee4d_{task}.pkl")
            if truth_file not in truths:
                records = joblib.load(truth_file)
                keys = list(records)[: args.limit]
                truths = {truth_file: (keys, embed(smpl, forward, records, keys, device))}  # one truth kept at a time
                del records
            keys, truth = truths[truth_file]
            assert all(key in preds for key in keys), f"{folder}: predictions miss clips of the truth"
            pred = embed(smpl, forward, preds, keys, device)
            del preds
            np.savez_compressed(args.out / f"{name}_{task}.npz", clips=np.array(keys), truth=truth.numpy(), pred=pred.numpy())
            row = {"all": score(truth, pred)}
            if subset is not None:
                keep = torch.tensor([key in subset for key in keys])
                if keep.any() and not keep.all():
                    row["subset"] = score(truth[keep], pred[keep])
            result[f"{name}/{task}"] = row
            print(f"{name:28s}{task:6s}" + "".join(f"  {part}: {r['clips']:,d} clips, similarity {r['semantic_similarity']:.3f}, FID {r['fid']:.3f}" for part, r in row.items())
                  + f"  ({time.time() - began:.0f} s)", flush=True)
            (args.out / "semantic.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
