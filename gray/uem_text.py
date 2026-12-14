#!/usr/bin/env python3
"""UniEgoMotion with a sentence, trained on Nymeria alone: the baseline that is told where to go, as steerv1 is.

    python -m gray.uem_text code                      # a copy of UniEgoMotion's code with jobs/uem_text.patch applied
    python -m gray.uem_text only                      # <to>/nymeria-train: Nymeria's training segments alone
    python -m gray.uem_text text                      # the sentences for its loader, for training and for the held-out homes
    python -m gray.uem_text check                     # windows through the patched loader with their sentences, and one batch through the model

Why (agreed 14 Dec 2026): UniEgoMotion as released reads no text, so in Replica it is never told which object to walk to.
This gives it the sentence and nothing else: its own code, features, body representation, 8 s windows and settings.

The code on Viper (/ptmp/enazaren/uem/code) is the released one with jobs/uem_viper.patch (2 Dec 2026: training counted in
steps, a resume state every 1,000 steps, imports that are not installed there, the SMPL path); jobs/uem_text.patch goes on top.

What changes in its code (jobs/uem_text.patch, switched on by ``DATA.COND_TEXT True``; without it the code is the old one):

    the sentence    CLIP ViT-L/14 word pieces (768 numbers each, up to 77), the ones steerv1 reads. They go through a linear
                    layer the released model already has unused (``embed_text_cond``) and join the tokens its transformer
                    cross-attends to (the diffusion step and the image features).
    which sentence  the one under way at the window's first frame (owner, 14 Dec), from the track's sentence spans; of
                    several (one sentence in eighteen starts before the one before it has ended) the one that began last.
                    A window that starts where nothing is narrated has none.
    no sentence     a learned mask token in its place (also already in the released model): for windows without one, in
                    ``DATA.TEXT_MASK_PROB`` (0.1, as steerv1) of the training samples, and at sampling with
                    ``TRAIN.EVAL_NO_TEXT True``. So one training gives the row with the sentence and the row without.

The data (``only``): the Nymeria part of gray/nymeria_uem.py's mix and nothing of Ego-Exo4D.

    <to>/nymeria-train/uniegomotion/ee_train.pt, egoview_dinov2_train.pt    Nymeria's training recordings (homes not held out)
        ee_val.pt, egoview_dinov2_val.pt              links to <to>/nymeria: validation during training is on the held-out homes
        v4_beta_ee_train_stats.pt                     link to the mix's statistics, which <to>/nymeria also has, so that the
                                                      held-out clips and their truth are the ones `uem-mix-v1` was scored on
    <to>/nymeria-train/uniegomotion/text_train.{npy,pt}, text_val.{npy,pt} (links)   and   <to>/nymeria/uniegomotion/text_val.{npy,pt}

``text`` prints how many windows have a sentence under way. Format of the files: dataset/text.py in the patch.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from multiprocessing.pool import ThreadPool
from pathlib import Path

import numpy as np
import torch

from gray import nymeria_uem
from gray.nymeria_uem import SEGMENT

PATCH = Path(__file__).resolve().parent.parent / "jobs" / "uem_text.patch"
STRIDE, WINDOW = 20, 80  # UniEgoMotion's loader: a window every 2 s, 8 s long (10 per second)


def split_names(out: Path) -> dict[str, list[str]]:
    """The recordings of each split, as gray/nymeria_uem.py ``merge`` takes them."""
    held, good = nymeria_uem.held_out(), nymeria_uem.usable()
    names: dict[str, list[str]] = {"train": [], "val": []}
    for file in sorted((out / "segments").glob("*.pt")):
        name = file.stem
        if name in good and (out / "features" / f"{name}.npy").is_file():
            names["val" if name in held else "train"].append(name)
    return names


def link(target: Path, at: Path) -> None:
    if at.is_symlink() or at.exists():
        if at.is_symlink() and at.resolve() == target.resolve():
            return
        raise RuntimeError(f"{at} exists and is not a link to {target}")
    if not target.exists():
        raise RuntimeError(f"{target} is missing")
    at.symlink_to(target)


def code(args) -> None:
    if args.code.exists():
        raise RuntimeError(f"{args.code} exists; remove it or give another --code")
    shutil.copytree(args.original, args.code, symlinks=True, ignore=shutil.ignore_patterns("exp", "__pycache__", "*.pyc", "lightning_logs", "wandb"))
    done = subprocess.run(["patch", "-p1", "--no-backup-if-mismatch", "-d", str(args.code), "-i", str(PATCH)], capture_output=True, text=True)
    print(done.stdout, done.stderr, flush=True)
    if done.returncode != 0:
        raise RuntimeError(f"the patch did not apply cleanly to a copy of {args.original}; {args.code} is left as it is for a look")
    print(f"{args.code}: {args.original} with {PATCH.name}")


def only(args) -> None:
    folder = args.to / "nymeria-train" / "uniegomotion"
    if (folder / "egoview_dinov2_train.pt").exists():  # written last
        print(f"{folder} is there, left as it is", flush=True)
        return
    folder.mkdir(parents=True, exist_ok=True)
    names = split_names(args.out)["train"]
    segments, views = {}, {}

    def load(name: str) -> tuple[str, dict, np.ndarray]:
        some = torch.load(args.out / "segments" / f"{name}.pt", weights_only=False)
        for seg in some.values():
            seg["body_root_offset"] = nymeria_uem.offset(seg)
        return name, some, np.load(args.out / "features" / f"{name}.npy")

    with ThreadPool(args.workers) as pool:  # the time goes into opening 1,800 files
        for i, (name, some, seen) in enumerate(pool.imap(load, names)):
            segments.update(some)
            views[name] = torch.from_numpy(seen)[:, None]
            if i % 100 == 0:
                print(f"{i} / {len(names)} recordings", flush=True)
    hours = sum(s["num_frames"] for s in segments.values()) / 36000
    print(f"Nymeria train: {len(views)} recordings, {len(segments)} segments, {hours:.1f} h", flush=True)
    for content, name in ((segments, "ee_train.pt"), ({"feats": views, "egocam": {}}, "egoview_dinov2_train.pt")):  # a job that ends here leaves no half file
        part = folder / f"{name}.{os.uname().nodename}-{os.getpid()}.part"
        torch.save(content, part)
        part.rename(folder / name)
    held = args.to / "nymeria" / "uniegomotion"
    for name in ("ee_val.pt", "egoview_dinov2_val.pt", "v4_beta_ee_train_stats.pt"):
        link(held / name, folder / name)
    windows = sum(len(range(0, s["num_frames"] - STRIDE, STRIDE)) for s in segments.values())
    print(f"wrote {folder}: {windows:,d} training windows, an epoch of {windows // 64:,d} steps at batch 64", flush=True)


def spans(name: str, tracks: Path, cache: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Per sentence of a recording, sorted by its start: first frame, end frame (15 per second), row in the cache; and a note when it has none."""
    track, tokens, lengths = tracks / f"{name}.npz", cache / name / "text_tokens.npy", cache / name / "text_lengths.npy"
    empty = np.zeros(0, dtype=np.int64)
    if not (track.is_file() and tokens.is_file() and lengths.is_file()):
        return empty, empty, empty, "no track or no text features"
    with np.load(track) as arrays:
        sentences = arrays["sentences"].astype(np.int64).reshape(-1, 2)
    count = len(np.load(lengths, mmap_mode="r"))
    if len(sentences) != count:
        return empty, empty, empty, f"{len(sentences)} sentence spans but {count} rows of text features"
    order = np.argsort(sentences[:, 0], kind="stable")
    return sentences[order, 0], sentences[order, 1], order, ""


def under_way(begin: np.ndarray, end: np.ndarray, frame: int) -> int:
    """The sentence under way at a frame, the one begun last if several are; -1 if none. As dataset/text.py of the patch."""
    at = int(np.searchsorted(begin, frame, side="right")) - 1
    while at >= 0 and frame >= end[at]:
        at -= 1
    return at


def text(args) -> None:
    frames = json.loads((nymeria_uem.BODIES / "index.json").read_text())
    names = split_names(args.out)
    for split, folder in (("val", args.to / "nymeria" / "uniegomotion"), ("train", args.to / "nymeria-train" / "uniegomotion")):
        if (folder / f"text_{split}.pt").exists():
            print(f"{folder / f'text_{split}.pt'} exists, left as it is", flush=True)
            continue
        folder.mkdir(parents=True, exist_ok=True)
        takes, notes, total = {}, {}, 0
        for name in names[split]:
            begin, end, order, note = spans(name, args.tracks, args.cache)
            lengths = np.load(args.cache / name / "text_lengths.npy").astype(np.int64)[order] if len(order) else np.zeros(0, dtype=np.int64)
            takes[name] = {"first": int(frames[name]["first"]), "begin": begin, "end": end, "row": total + np.concatenate([[0], np.cumsum(lengths)]), "order": order}
            total += int(lengths.sum())
            if note:
                notes[name] = note
        part = folder / f"text_{split}.{os.uname().nodename}-{os.getpid()}.part.npy"
        out = np.lib.format.open_memmap(part, mode="w+", dtype=np.float16, shape=(max(total, 1), 768))

        def pieces(name: str) -> np.ndarray:
            take = takes[name]
            if not len(take["order"]):
                return np.zeros((0, 768), dtype=np.float16)
            tokens = np.load(args.cache / name / "text_tokens.npy", mmap_mode="r")
            return np.concatenate([np.asarray(tokens[row, : int(take["row"][at + 1] - take["row"][at])]) for at, row in enumerate(take["order"])])

        with ThreadPool(args.workers) as pool:
            for i, (name, rows) in enumerate(zip(takes, pool.imap(pieces, list(takes)))):
                first = int(takes[name]["row"][0])
                out[first : first + len(rows)] = rows
                if i % 100 == 0:
                    print(f"{split}: {i} / {len(takes)} recordings", flush=True)
        out.flush()
        del out
        part.rename(folder / f"text_{split}.npy")

        # how many of the loader's windows start in a sentence
        with_text = windows = 0
        for name, take in takes.items():
            count = frames[name]["frames"] // 3
            for a in range(0, count, SEGMENT):
                length = min(a + SEGMENT, count) - a
                if length < 21:
                    break
                for start in range(a, a + length - STRIDE, STRIDE):
                    windows += 1
                    with_text += under_way(take["begin"], take["end"], (take["first"] + 3 * start) // 2) >= 0
        torch.save({"takes": {name: {key: take[key] for key in ("first", "begin", "end", "row")} for name, take in takes.items()},
                    "what": "CLIP ViT-L/14 word pieces of the narration sentence under way at a window's first frame (gray/uem_text.py)"}, folder / f"text_{split}.pt")
        sentences = sum(len(t["begin"]) for t in takes.values())
        print(f"{split}: {len(takes)} recordings, {sentences:,d} sentences, {total:,d} word pieces ({total * 768 * 2 / 2**30:.1f} GB), "
              f"{total / max(sentences, 1):.1f} per sentence; {with_text:,d} of {windows:,d} windows start in a sentence ({with_text / max(windows, 1):.1%}); "
              f"{len(notes)} recordings without text", flush=True)
        for name, note in list(notes.items())[:10]:
            print(f"    {name}: {note}")
    train = args.to / "nymeria-train" / "uniegomotion"
    for name in ("text_val.npy", "text_val.pt"):
        link(args.to / "nymeria" / "uniegomotion" / name, train / name)


def check(args) -> None:
    """Windows of both splits through the patched loader, the words of their sentences, and one training batch through the model and its loss."""
    sys.path.insert(0, str(args.code))
    from config.defaults import get_cfg_defaults
    from dataset.ee4d_motion_dataset import EE4D_Motion_Dataset
    from module.uem_module import UEM_Module
    from utils.torch_utils import careful_collate_fn

    cfg = get_cfg_defaults()
    cfg.merge_from_file(str(args.code / "config" / "uem.yaml"))
    cfg.merge_from_list(["DATA.COND_TEXT", True, "DATA.DATA_DIR", str(args.to / "nymeria-train"), "TRAIN.ONLY_VALIDATE", True])
    cfg.freeze()
    kwargs = dict(repre_type=cfg.DATA.REPRE_TYPE, cond_img_feat=True, cond_traj=True, window=cfg.DATA.WINDOW, img_feat_type=cfg.DATA.IMG_FEAT_TYPE, cond_betas=False, cond_text=True)
    rng = np.random.default_rng(0)
    for split, folder in (("val", args.to / "nymeria"), ("train", args.to / "nymeria-train")):
        data = EE4D_Motion_Dataset(data_dir=str(folder), split=split, **kwargs)
        picked = rng.choice(len(data), size=args.windows, replace=False)
        rows = [data[int(i)] for i in picked]
        has = 0
        for row in rows:
            name, start = row["misc"]["seq_name"], int(row["misc"]["start_idx"])
            found = data.text.sentence(name, start)
            valid = int(row["y"]["valid_text_embs"].sum())
            has += valid > 0
            assert (found is None) == (valid == 0)
            words = "(none)"
            if found is not None:
                take = data.text.takes[found[0]]
                spoken = json.loads((args.cache / found[0] / "sentences.json").read_text())
                order = np.argsort(np.load(args.tracks / f"{found[0]}.npz")["sentences"][:, 0], kind="stable")
                words = spoken[int(order[found[1]])]["text"]
                frame = (take["first"] + int(name.split("___")[1]) + start) // 2
                words = f"[{(frame - int(take['begin'][found[1]])) / 15:.1f} s into it, {valid} word pieces] {words}"
            print(f"  {split} {name} +{start // 3 / 10:.0f} s: {words[:230]}")
        print(f"{split}: {len(data):,d} windows; {has} of {len(rows)} looked at have a sentence", flush=True)
    batch = careful_collate_fn(rows[:8])
    module = UEM_Module(cfg)
    module.train()
    x = batch["misc"]["motion"]
    t, _weights = module.schedule_sampler.sample(x.shape[0], x.device)
    losses = module.diffusion.training_losses(module.model, x, t, model_kwargs={"y": batch["y"]})
    print(f"one batch through the untrained model: loss {float(losses['loss'].mean()):.3f}; text {tuple(batch['y']['text_embs'].shape)}, "
          f"word pieces per sample {batch['y']['valid_text_embs'].sum(dim=1).tolist()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("what", choices=("code", "only", "text", "check"))
    parser.add_argument("--out", type=Path, default=Path("/ptmp/enazaren/uem/nymeria"), help="gray/nymeria_uem.py's folder (segments/, features/)")
    parser.add_argument("--to", type=Path, default=Path("/ptmp/enazaren/uem"))
    parser.add_argument("--tracks", type=Path, default=Path("/ptmp/enazaren/gray/tracks"))
    parser.add_argument("--cache", type=Path, default=nymeria_uem.CACHE, help="per recording sentences.json, text_tokens.npy, text_lengths.npy")
    parser.add_argument("--original", type=Path, default=nymeria_uem.UEM, help="UniEgoMotion's code as `uem-mix-v1` was trained with")
    parser.add_argument("--code", type=Path, default=Path("/ptmp/enazaren/uem/code-text"), help="the copy with the patch")
    parser.add_argument("--windows", type=int, default=12)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    {"code": code, "only": only, "text": text, "check": check}[args.what](args)


if __name__ == "__main__":
    main()
