#!/usr/bin/env python3
"""A steerv1 run (gray/steer.py) on the held-out Nymeria clips UniEgoMotion is scored on, written for UniEgoMotion's metric script.

    python -m gray.steer_as_uem write --run <runs>/steerv1 --truth <folder with ee_val_gt_for_evaluation.pkl> --smplx <folder> --out <folder> [--data <folder>]
    python eval/compute_3d_metrics.py --DATA_DIR <out>/truth --EXP_PATH <out> --EVAL_TASK recon     # UniEgoMotion's repository; also gen, fore
    python -m gray.steer_as_uem table <out> [--others name=<folder with metrics of all clips> ...]

The clips are those of gray/nymeria_uem.py (8 s at 10 per second, named <recording>___<first>___<last>_start_<k>; frame k of a
segment is frame ``first`` + 3 k of the recording's 30 per second counted from where its body starts (``--first``), so frame
(body start + first + 3 k) // 2 of our track; checked on 181 moving clips, the speeds agree best at exactly this frame). steerv1 makes
5 s and reads a sentence, so:

    text            the narration sentence that began last before the clip starts (the first one if none did). The model was
                    trained on windows that start with their sentence; here the sentence is usually under way.
    generation      the first frame seen (N = 1); the body exists for the first 5 s of the clip, after that the last pose is held.
                    Only the stretches 0 to 2 s and 2 to 4 s are complete.
    forecasting     the first 2 s seen (N = 30); as generation.
    reconstruction  every frame seen. The clip's 8 s are two windows, frames 0 to 74 and 45 to 119 (the second gives frames 75 on),
                    each with all its frames seen; the sentence is the same in both.

Only clips of recordings that have narration and whose data is in the data folder can be scored; ``write`` puts the truth of
exactly those clips into <out>/truth for the metric script, and ``table`` reads other models' metric files (computed on all
clips, in the order of the full truth file) at the same clips. The export to SMPL-X is gray/as_uem.py's.

``write --codec`` runs no model: the recorded body as our data holds it (36 numbers per frame, from the frozen autoencoder)
goes through the same decoder and export, joined from the same two windows. What that scores is the floor of every steer row.
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import torch

from gray import frames, steer
from gray.joint import to_device
from gray.moments import collate

CLIP = 120  # frames of ours in a clip of 8 s
STRETCHES = (("reconstruction, whole clip", "recon", ("",)), ("reconstruction, 0 to 4 s", "recon", ("_seg_0", "_seg_20")), ("generation, 0 to 2 s", "gen", ("_seg_0",)),
             ("generation, 0 to 4 s", "gen", ("_seg_0", "_seg_20")), ("generation, 4 to 8 s", "gen", ("_seg_40", "_seg_60")), ("generation, whole clip", "gen", ("",)),
             ("forecasting, 2 to 4 s", "fore", ("_seg_20",)), ("forecasting, 2 to 8 s", "fore", ("_seg_20", "_seg_40", "_seg_60")), ("forecasting, whole clip", "fore", ("",)))
# without --chain the bodies end at 5 s and the last pose is held: only the rows up to 4 s mean something then


def write(args) -> None:
    import smplx

    from gray.as_uem import in_clip_frame
    from gray.chain import Decoder, to_ground

    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = device == "cuda"
    model, stats, config = steer.load(args.run, device)
    if args.data is not None:
        there = {"moments": "moments/moments.npz", "tracks": "tracks", "images": "pinhole", "patches": "grids", "cache": "cache", "body": "body"}
        config = {**config, **{key: str(args.data / value) for key, value in there.items()}}
    with open(args.truth / "ee_val_gt_for_evaluation.pkl", "rb") as handle:
        truth = pickle.load(handle)
    clips = steer.Clips(Path(config["moments"]), Path(config["tracks"]), Path(config["images"]), Path(config["cache"]), held=True, everything=True,
                        patches=Path(config["patches"]), body=Path(config["body"]), text=config.get("text", "tokens"), seen=1)
    table = clips.table
    sentences: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name in np.unique(table["sequence"]):
        rows = np.flatnonzero(table["sequence"] == name)
        order = np.argsort(table["now"][rows])
        sentences[str(name)] = (table["now"][rows][order], table["sentence"][rows][order])
    begins = __import__("json").loads(args.first.read_text())  # per recording, the grid frame its body starts at
    trained_on = set(table["sequence"][~table["held"]].tolist())
    keys, where, skipped = [], [], {"no narration": 0, "a training recording": 0, "no data here": 0, "track too short or without grid": 0}
    for key in truth:
        name, first = key.split("___")[0], int(key.split("___")[1])
        if name not in begins:
            skipped["no narration"] += 1
            continue
        start = (begins[name] + first + 3 * int(key.rsplit("_start_", 1)[1])) // 2
        if name in trained_on:
            skipped["a training recording"] += 1
        elif name not in sentences:
            skipped["no narration"] += 1
        elif not ((Path(config["patches"]) / name / "rows.npy").is_file() and (Path(config["cache"]) / name / "text_tokens.npy").is_file() and (Path(config["body"]) / f"{name}.npz").is_file()):
            skipped["no data here"] += 1
        else:
            nows, which = sentences[name]
            at = int(np.searchsorted(nows, start, side="right")) - 1
            sentence = int(which[max(at, 0)])
            try:
                clips.window(name, sentence, start, 1)
                clips.window(name, sentence, start + CLIP - steer.FRAMES, steer.FRAMES)
                usable = bool(clips._open[name]["valid"][start : start + CLIP].all()) and len(clips._open[name]["pose"]) >= start + CLIP
            except (KeyError, IndexError, ValueError):
                usable = False
            if usable:
                keys.append(key)
                where.append((name, sentence, start))
            else:
                skipped["track too short or without grid"] += 1
    keys, where = keys[: args.clips], where[: args.clips]
    print(f"{len(keys):,d} of {len(truth):,d} clips can be scored; left out: " + ", ".join(f"{count:,d} {why}" for why, count in skipped.items()), flush=True)

    decoder = Decoder(device)
    layer = smplx.SMPLXLayer(str(args.smplx), gender="NEUTRAL", use_pca=True, num_pca_comps=12)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    draw = lambda batch: steer.sample(model, batch, stats, args.steps, args.steps, args.head_noise, args.body_noise, generator, amp)  # noqa: E731
    records: dict[str, dict] = {"recon": {}, "gen": {}, "fore": {}}
    for begin in range(0, len(keys), args.batch):
        some, spots = keys[begin : begin + args.batch], where[begin : begin + args.batch]
        load = lambda seen, shift=0: to_device(collate([clips.window(name, sentence, start + shift, seen) for name, sentence, start in spots]), device)  # noqa: E731
        zero = torch.zeros(len(some), dtype=torch.long, device=device)
        for task, seen in (() if args.codec else (("gen", 1), ("fore", 30))):
            batch = load(seen)
            head, body = draw(batch)  # anchored at the last seen frame
            if args.chain:  # 8 s: a second window from frame 45 on, given the 2 s of head path before it as seen frames
                keep, again = 2 * steer.FRAMES - CLIP, steer.FRAMES - (2 * steer.FRAMES - CLIP)  # 30 frames seen again, the window starts at frame 45
                rotation = frames.matrix(head[..., 3:])
                made = torch.cat([head[..., :3], rotation[..., 0, :], rotation[..., 1, :]], dim=-1)  # proper rotations, in the first window's anchored frame
                at = torch.arange(len(some), device=device)
                picture = batch["image"][at, batch["seen"] - 1]  # no picture exists after the last seen frame: the last one that does
                idle = torch.zeros_like(batch["body"])
                idle[..., 35] = 1.0
                second = {**batch, "pose": torch.cat([made[:, again:], made[:, -1:].expand(-1, again, -1)], dim=1), "image": picture[:, None].expand(-1, steer.FRAMES, -1),
                          "seen": torch.full_like(batch["seen"], keep), "body": idle}
                head2, body2 = draw(second)  # anchored at its frame 29, which is frame 74 of the first window
                here = made[:, -1]
                head = torch.cat([made, frames.unanchor(head2[:, keep:], here)], dim=1)
                body = torch.cat([body, torch.cat([body2[:, keep:, :32], to_ground(body2[:, keep:, 32:], here)], dim=-1)], dim=1)
            exists = torch.ones(head.shape[:2], dtype=torch.bool, device=device)
            records[task] |= in_clip_frame(torch.cat([body[..., :32], frames.anchor_root(body[..., 32:], head, zero)], dim=-1), frames.anchor(head, zero), exists, some, truth, decoder, layer, recorded_shape=args.shape == "recorded")
        first, second = load(steer.FRAMES), load(steer.FRAMES, CLIP - steer.FRAMES)
        last = steer.FRAMES - 1
        if args.codec:  # the recorded body as stored (encoded once, in the track's ground frame): only our decoder and the export act on it
            ground = [first["body"], second["body"]]
        else:
            parts = [(draw(batch)[1], batch["pose"]) for batch in (first, second)]
            ground = [torch.cat([body[..., :32], to_ground(body[..., 32:], pose[:, last])], dim=-1) for body, pose in parts]  # in the track's ground frame
        keep = 2 * steer.FRAMES - CLIP  # frames of the second window that the first already has
        body, pose = torch.cat([ground[0], ground[1][:, keep:]], dim=1), torch.cat([first["pose"], second["pose"][:, keep:]], dim=1)
        exists = torch.ones(pose.shape[:2], dtype=torch.bool, device=device)
        records["recon"] |= in_clip_frame(torch.cat([body[..., :32], frames.anchor_root(body[..., 32:], pose, zero)], dim=-1), frames.anchor(pose, zero), exists, some, truth, decoder, layer, recorded_shape=args.shape == "recorded")
        print(f"{begin + len(some):,d} of {len(keys):,d} clips", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    for task, record in records.items():
        if not record:
            continue
        with open(args.out / f"preds_ee4d_{task}.pkl", "wb") as handle:
            pickle.dump(record, handle)
    (args.out / "truth" / "uniegomotion").mkdir(parents=True, exist_ok=True)
    with open(args.out / "truth" / "uniegomotion" / "ee_val_gt_for_evaluation.pkl", "wb") as handle:
        pickle.dump({key: truth[key] for key in keys}, handle)
    (args.out / "clips.txt").write_text("\n".join(keys) + "\n")
    (args.out / "all_clips.txt").write_text("\n".join(truth) + "\n")
    print(f"wrote {args.out}; body shape: {args.shape}; " + ("the recorded body through our decoder, no model run" if args.codec else f"sampling: {args.steps} steps, starting noise {args.head_noise:g} (head path) and {args.body_noise:g} (body)"), flush=True)


def table(args) -> None:
    import joblib

    folders = {"steerv1": (args.folder, None)}
    keys = (args.folder / "clips.txt").read_text().split()
    order = {key: i for i, key in enumerate((args.folder / "all_clips.txt").read_text().split())}
    rows = np.array([order[key] for key in keys])
    for other in args.others or []:
        name, folder = other.split("=", 1)
        folders[name] = (Path(folder), rows)
    print(f"{len(keys):,d} clips; MPJPE / after alignment, cm (22 body joints, UniEgoMotion's script)")
    print(f"{'':32s} " + " ".join(f"{name:>22s}" for name in folders))
    result: dict[str, dict] = {}
    for label, task, stretches in STRETCHES:
        cells = []
        for name, (folder, pick) in folders.items():
            file = folder / f"metrics_3d_ee4d_{task}.pkl"
            if not file.is_file():
                cells.append(f"{'':>22s}")
                continue
            m = joblib.load(file)
            value = lambda key: float(np.nanmean(np.concatenate([np.ravel(np.asarray(m[key + s])[pick] if pick is not None else m[key + s]) for s in stretches])) * 100)  # noqa: E731
            result.setdefault(label, {})[name] = [value("mpjpe_body"), value("mpjpe_body_pa"), value("head_trans_error"), float(np.nanmean(np.ravel(m["sliding_pred"])))]
            cells.append(f"{value('mpjpe_body'):14.1f} / {value('mpjpe_body_pa'):5.1f}")
        print(f"{label:32s} " + " ".join(cells))
    (args.folder / "table.json").write_text(__import__("json").dumps({"clips": len(keys), "rows": result}, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    steps = parser.add_subparsers(dest="step", required=True)
    w = steps.add_parser("write")
    w.add_argument("--run", type=Path, required=True)
    w.add_argument("--truth", type=Path, required=True, help="the folder with ee_val_gt_for_evaluation.pkl of the Nymeria clips")
    w.add_argument("--smplx", type=Path, required=True)
    w.add_argument("--first", type=Path, required=True, help="json: per recording the frame (30 per second, from the start of the video) that the clips count from; "
                   "``first`` of the index of Nymeria's bodies (gray/nymeria_uem.py BODIES)")
    w.add_argument("--out", type=Path, required=True)
    w.add_argument("--data", type=Path, default=None, help="read the inputs from this data folder instead of the paths the run was trained with")
    w.add_argument("--steps", type=int, default=20)
    w.add_argument("--head-noise", type=float, default=1.0)
    w.add_argument("--body-noise", type=float, default=1.0)
    w.add_argument("--clips", type=int, default=None)
    w.add_argument("--chain", action="store_true", help="generation and forecasting over the clip's 8 s: a second window of 5 s from 3 s on, given the generated head path "
                   "of 3 to 5 s as its 30 seen frames and, for want of a picture there, the last picture the first window saw")
    w.add_argument("--codec", action="store_true", help="no model: write only preds_ee4d_recon.pkl, holding the recorded body through our encoder and decoder "
                   "(what the representation, the average shape and the export cost before any model)")
    w.add_argument("--shape", choices=("average", "recorded"), default="average", help="the body shape the predictions are written with: the average one, or the clip's "
                   "recorded person's, as UniEgoMotion's code writes its own predictions")
    w.add_argument("--batch", type=int, default=128)
    w.add_argument("--seed", type=int, default=0)
    t = steps.add_parser("table")
    t.add_argument("folder", type=Path)
    t.add_argument("--others", nargs="*", help="name=<folder> of another model's metric files over all clips of the full truth file")
    args = parser.parse_args()
    {"write": write, "table": table}[args.step](args)


if __name__ == "__main__":
    main()
