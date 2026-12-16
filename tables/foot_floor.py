#!/usr/bin/env python3
"""UniEgoMotion's floor measures (foot slide, foot contact, "in the air") with a floor per clip, for data without a floor.

    cd local/uniegomotion && PYTHONPATH=. env-uem/bin/python <repo>/tables/foot_floor.py --out <folder> name=<prediction folder> ...

UniEgoMotion's script (eval/metrics.py) takes the floor to be z = 0 of the clip, which in Ego-Exo4D comes with the data. Our
conversion of Nymeria (gray/nymeria_uem.py) has no scanned floor: it takes the 5th percentile of the lower toe joint over 60 s
of recording. The ground under the person changes within that minute (steps, stairs, drift of the recorded body): of the
recorded 8 s clips, 30 % stand more than 4 cm off that floor, some a storey above it, and so the recorded bodies are "in the
air" in 38 % of frames and the three measures mean nothing.

Here the floor is taken per clip from the recorded body and used for the recorded and the predicted body alike:

    floor = 5th percentile over the clip's frames of the lowest vertex of the recorded body, plus --lift

``--lift`` (2.9 cm) is where Ego-Exo4D's floor lies by the same rule (median over its recorded clips: the feet sink 2.9 cm into
it), so that the numbers are on the paper's scale; foot slide depends on it strongly, since only feet near the floor count.
The functions are UniEgoMotion's own (get_air_time, get_contact_validity, compute_foot_sliding_for_smpl), which take the
floor as an argument. What stays wrong: a clip on stairs has no single floor.

Per run and task: the means over the clips for the predicted and the recorded body, with the floor as stored (z = 0, what the
tables had) and per clip; <out>/<name>_<task>.npz keeps the values per clip.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import torch

from dataset.smpl_utils import evaluate_smpl, get_smpl
from eval.metrics import compute_foot_sliding_for_smpl, get_air_time, get_contact_validity

AT_ONCE = 12  # clips per call of the body model


def bodies(smpl, records: dict, keys: list[str], device) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Per clip the joints and the vertices' heights, as UniEgoMotion's script evaluates the stored parameters."""
    out = []
    for begin in range(0, len(keys), AT_ONCE):
        some = [records[key]["smpl_params"] for key in keys[begin : begin + AT_ONCE]]
        sizes = [len(p["body_pose"]) for p in some]
        joined = {k: torch.cat([torch.as_tensor(p[k]).float() for p in some]).to(device) for k in some[0]}
        kp3d, verts, _ = evaluate_smpl(smpl, joined)
        at = 0
        for size in sizes:
            out.append((kp3d[at : at + size].cpu(), verts[at : at + size, :, 2].cpu()))
            at += size
    return out


def measures(kp3d: torch.Tensor, heights: torch.Tensor, floor: float) -> list[float]:
    """Foot slide, foot contact (m), share of frames in the air; the functions read only the vertices' heights."""
    verts = torch.zeros(*heights.shape, 3)
    verts[..., 2] = heights
    return [compute_foot_sliding_for_smpl(kp3d.numpy(), floor).item(), get_contact_validity(verts, floor).item(), get_air_time(verts, floor).item()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("runs", nargs="+", help="name=<prediction folder>")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--truth", type=Path, default=None, help="ee_val_gt_for_evaluation.pkl for every run; default: <folder>/truth/uniegomotion/")
    parser.add_argument("--clips", type=Path, default=None, help="a file of clip names: the numbers are also given for these alone")
    parser.add_argument("--tasks", nargs="+", default=["recon", "fore", "gen"])
    parser.add_argument("--lift", type=float, default=0.029, help="metres added to the clip's floor (where Ego-Exo4D's floor lies by the same rule)")
    parser.add_argument("--limit", type=int, default=None, help="only the first clips, for a test")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)
    smpl = get_smpl().to(device)
    subset = set(args.clips.read_text().split()) if args.clips else None
    result_file = args.out / "foot_floor.json"
    result = json.loads(result_file.read_text()) if result_file.is_file() else {}
    kept: dict = {}
    for item in args.runs:
        name, folder = item.split("=", 1)
        folder = Path(folder)
        truth_file = (args.truth or folder / "truth/uniegomotion/ee_val_gt_for_evaluation.pkl").resolve()
        if truth_file not in kept:  # one truth kept at a time: its clips' floors and its own measures
            records = joblib.load(truth_file)
            keys = list(records)[: args.limit]
            recorded = bodies(smpl, records, keys, device)
            del records
            floors = np.array([float(heights.min(dim=-1).values.quantile(0.05)) + args.lift for _, heights in recorded])
            truth = np.array([measures(kp3d, heights, 0.0) + measures(kp3d, heights, floor) for (kp3d, heights), floor in zip(recorded, floors)])
            del recorded
            kept = {truth_file: (keys, floors, truth)}
        keys, floors, truth = kept[truth_file]
        for task in args.tasks:
            file = folder / f"preds_ee4d_{task}.pkl"
            if not file.is_file():
                continue
            began = time.time()
            preds = joblib.load(file)
            assert all(key in preds for key in keys), f"{folder}: predictions miss clips of the truth"
            made = bodies(smpl, preds, keys, device)
            del preds
            pred = np.array([measures(kp3d, heights, 0.0) + measures(kp3d, heights, floor) for (kp3d, heights), floor in zip(made, floors)])
            del made
            np.savez_compressed(args.out / f"{name}_{task}.npz", clips=np.array(keys), floor=floors, recorded=truth, predicted=pred)

            def row(keep) -> dict:
                p, t = pred[keep].mean(0), truth[keep].mean(0)
                names = ("slide", "contact_m", "air")
                return {"clips": int(keep.sum()), "floor_off_4cm": float((np.abs(floors[keep] - args.lift) > 0.04).mean()),
                        "stored_floor": {"predicted": dict(zip(names, p[:3].tolist())), "recorded": dict(zip(names, t[:3].tolist()))},
                        "clip_floor": {"predicted": dict(zip(names, p[3:].tolist())), "recorded": dict(zip(names, t[3:].tolist()))}}

            rows = {"all": row(np.ones(len(keys), dtype=bool))}
            if subset is not None:
                keep = np.array([key in subset for key in keys])
                if keep.any() and not keep.all():
                    rows["subset"] = row(keep)
            result[f"{name}/{task}"] = rows
            for part, r in rows.items():
                c, s = r["clip_floor"], r["stored_floor"]
                print(f"{name:26s}{task:6s}{part:7s}{r['clips']:5,d} clips  floor per clip: slide {c['predicted']['slide']:5.2f} (recorded {c['recorded']['slide']:4.2f})  contact {c['predicted']['contact_m'] * 100:5.1f} cm ({c['recorded']['contact_m'] * 100:4.1f})"
                      f"  air {c['predicted']['air'] * 100:4.1f} % ({c['recorded']['air'] * 100:4.1f})   |   stored floor: slide {s['predicted']['slide']:5.2f} ({s['recorded']['slide']:4.2f})  contact {s['predicted']['contact_m'] * 100:5.1f} cm"
                      f" ({s['recorded']['contact_m'] * 100:4.1f})  air {s['predicted']['air'] * 100:4.1f} % ({s['recorded']['air'] * 100:4.1f})  ({time.time() - began:.0f} s)", flush=True)
            result_file.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
