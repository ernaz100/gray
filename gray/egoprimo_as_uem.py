#!/usr/bin/env python3
"""The EgoPriMo reimplementation on the held-out Nymeria clips steerv1 is scored on (gray/steer_as_uem.py), for UniEgoMotion's metric script.

    python -m gray.egoprimo_as_uem fisheye --data <folder> --clips <steerv1 folder>/clips.txt --first <json> --out <features folder>
    python -m gray.egoprimo_as_uem write --run <run> --data <folder> --truth <folder> --smplx <folder> --first <json> --clips <clips.txt> --images <features folder> --out <folder>
    python eval/compute_3d_metrics.py --DATA_DIR <out>/truth --EXP_PATH <out> --EVAL_TASK recon     # UniEgoMotion's repository; also gen, fore
    python -m gray.egoprimo_as_uem table name=<folder> [name=<folder> ...]

The reimplementation (STEER repository, egoprimo/) makes the clip's 8 s at once: 120 tokens of 2 frames. It is given what it was
trained on:

    images          the DINOv3 class token of the whole fisheye frame squeezed to 224 x 224, one per token. **fisheye** makes them
                    from the recordings' videos as the model's cache was made (gray/pinhole.py measured a cosine of 0.996 to the
                    cache); clips of recordings without a video here are left out. ``--images`` may also point at the pinhole
                    features (<data>/pinhole), which the model was not trained on: a check only.
    head path       the track's camera poses, in the frame anchored at the clip's first one (its ``head`` input)
    text            every narration sentence that overlaps the clip, as in its training (steerv1 gets the one sentence that began last
                    before the clip); when none overlaps, the last one that began before.
    reconstruction  all images and the whole head path; forecasting: those of the first 2 s (30 tokens); generation: the first image.

The body is exported as gray/as_uem.py does for ours (same decoder, average shape). The camera path written with it is the
recorded one in every task (the model generates none); it only places the body through its first pose and does not enter the
joint errors.

**table** prints the rows of the slide for every folder at the clips all of them have.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

from gray import frames
from gray.pinhole import STEER, frames_of

CLIP = 120  # tokens: 8 s
SHOWN = {"gen": 1, "fore": 30, "recon": CLIP}
ROWS = (("reconstruction, whole clip", "recon", ("",)), ("generation, whole clip", "gen", ("",)), ("forecasting, 2 to 8 s", "fore", ("_seg_20", "_seg_40", "_seg_60")),
        ("forecasting, whole clip", "fore", ("",)), ("generation, 0 to 2 s", "gen", ("_seg_0",)))


def places(keys: list[str], first: Path) -> list[tuple[str, int]]:
    """Per clip its recording and the track frame it starts at (as gray/steer_as_uem.py)."""
    begins = json.loads(first.read_text())
    return [(key.split("___")[0], (begins[key.split("___")[0]] + int(key.split("___")[1]) + 3 * int(key.rsplit("_start_", 1)[1])) // 2) for key in keys]


@torch.no_grad()
def fisheye(args) -> None:
    sys.path.insert(0, str(args.dinov3))
    from dinov3.hub.backbones import dinov3_vits16  # the hub loader: STEER's own needs torchmetrics

    device = "cuda"
    backbone = dinov3_vits16(weights=str(args.weights)).to(device).eval()
    _dino_cls = lambda model, images: model.forward_features(images)["x_norm_clstoken"]  # noqa: E731
    last: dict[str, int] = {}
    for name, start in places(args.clips.read_text().split(), args.first):
        last[name] = max(last.get(name, 0), start + CLIP)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, count in sorted(last.items()):
        video = args.data / "videos" / name / "preview_rgb.mp4"
        if not video.is_file() or (args.out / f"{name}.npy").is_file():
            continue
        every = round(json.loads((args.data / "cache" / name / "meta.json").read_text())["video_fps"] / 15)
        features = []
        for pictures in frames_of(video, every, count, 64):
            small = torch.nn.functional.interpolate(pictures.to(device).float(), size=(224, 224), mode="bicubic", antialias=True, align_corners=False)
            features.append(_dino_cls(backbone, (small.clamp(0, 255) / 255 - mean) / std).float().half().cpu())
        features = torch.cat(features).numpy()
        if len(features) != count:
            raise RuntimeError(f"{name}: wanted {count} frames, decoded {len(features)}")
        np.save(args.out / f"{name}.tmp.npy", features)
        (args.out / f"{name}.tmp.npy").rename(args.out / f"{name}.npy")
        print(f"{name}: {count:,d} features", flush=True)


@torch.no_grad()
def write(args) -> None:
    import smplx

    from gray.as_uem import in_clip_frame
    from gray.chain import Decoder

    sys.path.insert(0, str(STEER))
    from egoprimo import train
    from egoprimo.model import EgoMotionDiT, ModelConfig

    device = "cuda"
    config = json.loads((args.run / "config.json").read_text())
    model = EgoMotionDiT(ModelConfig(**config["model"])).to(device)
    model.load_state_dict(torch.load(args.run / "best.pt", map_location=device, weights_only=True)["model"])
    model.eval()
    with open(args.truth / "ee_val_gt_for_evaluation.pkl", "rb") as handle:
        truth = pickle.load(handle)
    wanted = args.clips.read_text().split()
    feature_of = lambda name: next((p for p in (args.images / f"{name}.npy", args.images / name / "dino.npy") if p.is_file()), None)  # noqa: E731
    keys, where = [], []
    for key, (name, start) in zip(wanted, places(wanted, args.first)):
        if feature_of(name) is not None:
            keys.append(key)
            where.append((name, start))
    keys, where = keys[: args.limit], where[: args.limit]
    print(f"{len(keys):,d} of {len(wanted):,d} clips have image features in {args.images}", flush=True)
    opened: dict[str, dict] = {}

    def arrays(name: str) -> dict:
        if name not in opened:
            track = np.load(args.data / "tracks" / f"{name}.npz")
            cache = args.data / "cache" / name
            opened[name] = {"pose": track["pose"], "sentences": track["sentences"], "image": np.load(feature_of(name), mmap_mode="r"),
                            **{part: np.load(cache / f"text_{part}.npy", mmap_mode="r") for part in ("tokens", "lengths", "sentence")}}
        return opened[name]

    decoder = Decoder(device)
    layer = smplx.SMPLXLayer(str(args.smplx), gender="NEUTRAL", use_pca=True, num_pca_comps=12)
    position = torch.arange(CLIP, device=device)[None]
    records: dict[str, dict] = {task: {} for task in SHOWN}
    several = 0
    for begin in range(0, len(keys), args.batch):
        some, spots = keys[begin : begin + args.batch], where[begin : begin + args.batch]
        size = len(some)
        image, pose = torch.zeros(size, CLIP, 384), torch.zeros(size, CLIP, 9)
        texts, said = [], torch.zeros(size, 768)
        for b, (name, start) in enumerate(spots):
            a = arrays(name)
            image[b] = torch.from_numpy(np.array(a["image"][start : start + CLIP], dtype=np.float32))
            pose[b] = torch.from_numpy(np.array(a["pose"][start : start + CLIP], dtype=np.float32))
            first, last = a["sentences"][:, 0], a["sentences"][:, 1]
            overlap = np.flatnonzero((first < start + CLIP) & (last > start))
            if not len(overlap):
                overlap = np.array([max(int(np.searchsorted(first, start, side="right")) - 1, 0)])
            several += len(overlap) > 1
            texts.append(torch.from_numpy(np.concatenate([np.array(a["tokens"][i, : a["lengths"][i]], dtype=np.float32) for i in overlap])[: train.MAX_TEXT]))
            said[b] = torch.from_numpy(np.mean([np.array(a["sentence"][i], dtype=np.float32) for i in overlap], axis=0))
        text, valid = torch.zeros(size, max(len(t) for t in texts), 768), torch.zeros(size, max(len(t) for t in texts), dtype=torch.bool)
        for b, tokens in enumerate(texts):
            text[b, : len(tokens)], valid[b, : len(tokens)] = tokens, True
        head = frames.anchor(pose, torch.zeros(size, dtype=torch.long))
        batch = train.to_device({"motion": torch.zeros(size, CLIP, 36), "image": image, "head": head, "has_text": torch.ones(size, dtype=torch.bool), "text": text, "sentence": said,
                                 "text_valid": valid, "length": torch.full((size,), CLIP), "image_ok": torch.ones(size, dtype=torch.bool),
                                 "head_ok": torch.ones(size, dtype=torch.bool), "alt": torch.zeros(size, dtype=torch.bool)}, device)
        exists = torch.ones(size, CLIP, dtype=torch.bool)
        for task, shown in SHOWN.items():
            image_visible = (position < shown).expand(size, -1)
            head_visible = (position < (0 if task == "gen" else shown)).expand(size, -1)
            cond = train.conditions(batch, image_visible, head_visible, batch["has_text"])
            generator = torch.Generator(device=device).manual_seed(args.seed * 100003 + begin)
            x = torch.randn(batch["motion"].shape, generator=generator, device=device)
            for step in range(args.steps):  # as train.sample, with the shown part fixed here
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    velocity = model(x, torch.full((size,), step / args.steps, device=device), **cond)
                x = x + velocity.float() / args.steps
            body = torch.cat([x[..., :32] * config["latent_sigma"] + config["latent_mean"], x[..., 32:]], dim=-1)
            records[task] |= in_clip_frame(body, head, exists, some, truth, decoder, layer, recorded_shape=args.shape == "recorded")
        print(f"{begin + size:,d} of {len(keys):,d} clips", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    for task, record in records.items():
        with open(args.out / f"preds_ee4d_{task}.pkl", "wb") as handle:
            pickle.dump(record, handle)
    (args.out / "truth" / "uniegomotion").mkdir(parents=True, exist_ok=True)
    with open(args.out / "truth" / "uniegomotion" / "ee_val_gt_for_evaluation.pkl", "wb") as handle:
        pickle.dump({key: truth[key] for key in keys}, handle)
    (args.out / "clips.txt").write_text("\n".join(keys) + "\n")
    print(f"wrote {args.out}; {args.steps} steps; {several:,d} clips with more than one sentence", flush=True)


def table(args) -> None:
    import joblib

    folders = dict(item.split("=", 1) for item in args.folders)
    order = {}
    for name, folder in folders.items():
        listing = Path(folder) / "clips.txt"
        order[name] = {key: i for i, key in enumerate((listing if listing.is_file() else args.all).read_text().split())}
    shared = [key for key in next(iter(order.values())) if all(key in o for o in order.values())]
    with open(args.truth / "ee_val_gt_for_evaluation.pkl", "rb") as handle:
        truth = pickle.load(handle)
    lengths = {name: np.array([len(truth[key]["aria_traj_T"]) for key in o]) for name, o in order.items()}  # frames per clip, in the folder's order
    print(f"{len(shared):,d} clips that every folder has; MPJPE / after alignment, cm (22 body joints, UniEgoMotion's script)")
    print(f"{'':28s} " + " ".join(f"{name:>20s}" for name in folders))
    result: dict[str, dict] = {}
    for label, task, stretches in ROWS:
        cells = []
        for name, folder in folders.items():
            m = joblib.load(Path(folder) / f"metrics_3d_ee4d_{task}.pkl")
            def rows(key: str, stretch: str) -> np.ndarray:
                """The values of the shared clips; a later stretch has no entry for clips that end before it."""
                values = np.ravel(np.asarray(m[key + stretch]))
                if len(values) == len(order[name]):
                    return values[[order[name][k] for k in shared]]
                begins = int(stretch.rsplit("_", 1)[1])
                has = next(lengths[name] > begins + more for more in range(40) if int((lengths[name] > begins + more).sum()) == len(values))
                at = np.cumsum(has) - 1
                return values[[at[order[name][k]] for k in shared if has[order[name][k]]]]

            value = lambda key: float(np.nanmean(np.concatenate([rows(key, s) for s in stretches])) * 100)  # noqa: E731
            result.setdefault(label, {})[name] = [value("mpjpe_body"), value("mpjpe_body_pa")]
            cells.append(f"{value('mpjpe_body'):12.1f} / {value('mpjpe_body_pa'):5.1f}")
        print(f"{label:28s} " + " ".join(cells))
    if args.json:
        args.json.write_text(json.dumps({"clips": len(shared), "rows": result}, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    steps = parser.add_subparsers(dest="step", required=True)
    f = steps.add_parser("fisheye")
    f.add_argument("--data", type=Path, required=True)
    f.add_argument("--clips", type=Path, required=True)
    f.add_argument("--first", type=Path, required=True)
    f.add_argument("--out", type=Path, required=True)
    f.add_argument("--dinov3", type=Path, required=True, help="the DINOv3 repository")
    f.add_argument("--weights", type=Path, required=True, help="dinov3_vits16.pth")
    w = steps.add_parser("write")
    w.add_argument("--run", type=Path, required=True)
    w.add_argument("--data", type=Path, required=True)
    w.add_argument("--truth", type=Path, required=True)
    w.add_argument("--smplx", type=Path, required=True)
    w.add_argument("--first", type=Path, required=True)
    w.add_argument("--clips", type=Path, required=True, help="the clips to score: clips.txt of a steerv1 folder")
    w.add_argument("--images", type=Path, required=True, help="<name>.npy (fisheye) or <name>/dino.npy per recording")
    w.add_argument("--out", type=Path, required=True)
    w.add_argument("--steps", type=int, default=50)
    w.add_argument("--batch", type=int, default=128)
    w.add_argument("--limit", type=int, default=None)
    w.add_argument("--seed", type=int, default=0)
    w.add_argument("--shape", choices=("average", "recorded"), default="average", help="the body shape the predictions are written with: the average one, or the clip's "
                   "recorded one, as UniEgoMotion's code writes its own predictions")
    t = steps.add_parser("table")
    t.add_argument("folders", nargs="+", help="name=<folder with metric files>; the clips of a folder are its clips.txt, else --all")
    t.add_argument("--all", type=Path, help="the clip list of folders without clips.txt (metrics over the full truth file)")
    t.add_argument("--truth", type=Path, required=True, help="the folder with the full ee_val_gt_for_evaluation.pkl (for the clips' lengths)")
    t.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()
    {"fisheye": fisheye, "write": write, "table": table}[args.step](args)


if __name__ == "__main__":
    main()
