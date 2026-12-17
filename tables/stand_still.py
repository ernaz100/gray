#!/usr/bin/env python3
"""A reference row for generation and forecasting: the body that holds the pose it starts from.

Joint error rewards standing still (notes of 25 Nov), so the tables need the row. Written in UniEgoMotion's prediction format
from the recorded bodies, then scored like any other row (eval/compute_3d_metrics.py, semantic.py, foot_floor.py):

    generation    the recorded first frame, held for the whole clip (a model is given that frame's image, not its pose)
    forecasting   the recorded first 2 s (20 frames at 10 a second), then the pose of the last of them held

    cd local/uniegomotion && PYTHONPATH=. python <repo>/tables/stand_still.py --truth <ee_val_gt_for_evaluation.pkl> --out <folder>
"""
import argparse
from pathlib import Path

import joblib
import torch


def held(record: dict, given: int) -> dict:
    """The record with every frame from `given` on replaced by frame given - 1."""
    def hold(value):
        value = torch.as_tensor(value)
        if value.shape[0] <= given:
            return value.clone()
        return torch.cat([value[:given], value[given - 1 : given].expand(value.shape[0] - given, *value.shape[1:])]).clone()

    return {"smpl_params": {k: hold(v) for k, v in record["smpl_params"].items()}, "aria_traj_T": hold(record["aria_traj_T"])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--truth", type=Path, required=True, help="the recorded bodies, UniEgoMotion's ee_val_gt_for_evaluation.pkl")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--given", type=int, default=20, help="frames given in forecasting")
    args = parser.parse_args()
    truth = joblib.load(args.truth)
    args.out.mkdir(parents=True, exist_ok=True)
    for task, given in (("gen", 1), ("fore", args.given)):
        joblib.dump({key: held(record, given) for key, record in truth.items()}, args.out / f"preds_ee4d_{task}.pkl")
    link = args.out / "truth" / "uniegomotion"
    link.mkdir(parents=True, exist_ok=True)
    if not (link / args.truth.name).exists():
        (link / args.truth.name).symlink_to(args.truth.resolve())
    print(f"wrote {len(truth):,d} clips to {args.out}: generation holds frame 0, forecasting holds frame {args.given - 1} from frame {args.given} on")


if __name__ == "__main__":
    main()
