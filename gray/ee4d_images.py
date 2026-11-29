#!/usr/bin/env python3
"""Our own image features for UniEgoMotion's data, from the Ego-Exo4D videos: DINOv3 of two views per frame, V-JEPA 2 of the 2 s before.

    python -m gray.ee4d_images prepare --ee4d <folder>                        # makes the (empty) files
    python -m gray.ee4d_images frames --ee4d <folder> --part 0 --parts 16     # DINOv3, take by take
    python -m gray.ee4d_images clips --ee4d <folder> --part 0 --parts 16      # V-JEPA 2, take by take

UniEgoMotion releases DINOv2 class tokens at 5 per second and no videos (gray/ee4d.py). The videos and the cameras'
calibration come with ``lab22 download egoexo4d --parts downscaled_takes/448 take_trajectory`` (<videos>/takes/<take>/
frame_aligned_videos/downscaled/448/aria*_214-1.mp4: the glasses' colour camera, 448 x 448, 30 per second, upright;
trajectory/online_calibration.jsonl). A segment is named <take>___<first frame>___<last frame>, and its frame j is video
frame first + 2 j.

Two views of a frame:

    fisheye   the frame as recorded, averaged down to 224 x 224
    pinhole   what a normal camera of 79.6 degrees would see along the same axis, as for Nymeria (gray/pinhole.py). The
              lens values are given for the sensor's 2880 pixels; the video is its middle 2816 pixels at 448.

**frames** writes, next to gray_<split>.npz and row for row the frames of that split, for each view:

    gray_<split>_<view>_dino3.npy   (N, 384) f16      DINOv3's class token
    gray_<split>_<view>_grid.npy    (N, 49, 384) f16  its patch tokens, 14 x 14 averaged to 7 x 7, rows from the top left

**clips** writes V-JEPA 2 (gray/vjepa.py: one clip of 16 frames, every fourth video frame, ending at the frame; pinhole
at 256 x 256) for every third frame of a segment, which is 5 per second as UniEgoMotion's features. Frames before the
segment come from the video; before the video's start the first frame is repeated.

    gray_<split>_vjepa_slices.npy   (K, 8, 1024) f16   each time slice averaged over the image, oldest first
    gray_<split>_vjepa_grid.npy     (K, 49, 1024) f16  the last time slice (the frame and the one before) as 7 x 7 cells
    gray_<split>_vjepa_rows.npy     (N,) i32            for every frame the row of the last clip at or before it

<ee4d>/images_done/<step>/<split>/<take>.json marks a finished take, so that a rerun goes on where it stopped.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from gray.ee4d import arrays
from gray.patches import GRID
from gray.pinhole import STEER, VIEW, frames_of
from gray.rectify import lookup, rectify
from gray.vjepa import FRAMES, MODEL, SLICES
from gray.vjepa import SIZE as CLIP_SIZE

VIDEOS = Path("/ptmp/enazaren/egoexo4d")
SPLITS = ("val", "train")
VIEWS = ("fisheye", "pinhole")
IMAGE = 224
EVERY = 3  # a clip for every third frame of a segment
STRIDE = 4  # video frames between the frames of a clip: 7.5 per second, as gray/vjepa.py
SENSOR, CUT, VIDEO = 2880, 2816, 448  # pixels: what the lens values are for, the middle part the camera records, and the video


def lens_of(take: Path) -> np.ndarray:
    """The colour camera's 15 lens values (gray/rectify.py), in pixels of the video, from the take's first calibration record."""
    with (take / "trajectory" / "online_calibration.jsonl").open() as handle:
        record = json.loads(handle.readline())
    camera = next(c for c in record["CameraCalibrations"] if c["Label"] == "camera-rgb")
    if camera["Projection"]["Name"] != "FisheyeRadTanThinPrism":
        raise ValueError(camera["Projection"]["Name"])
    lens, scale = np.array(camera["Projection"]["Params"]), VIDEO / CUT
    lens[0] *= scale
    lens[1:3] = (lens[1:3] - (SENSOR - CUT) / 2 + 0.5) * scale - 0.5
    return lens


def pinhole(frames: torch.Tensor, lens: np.ndarray, size: int) -> torch.Tensor:
    """Upright video frames (B, 3, 448, 448) -> the pinhole view (B, 3, size, size), cut out at twice the size and averaged."""
    where = lookup(lens, frames.shape[-1], True, view=VIEW, wide=2 * size, high=2 * size).to(frames)  # Aria's upright video is the sensor turned clockwise
    return torch.nn.functional.avg_pool2d(rectify(frames, where), 2)


def segments(names: np.ndarray, start: np.ndarray) -> dict[str, list[int]]:
    by_take: dict[str, list[int]] = {}
    for i, name in enumerate(names):
        by_take.setdefault(str(name).split("___")[0], []).append(i)
    return by_take


def clip_rows(start: np.ndarray) -> np.ndarray:
    """For every frame of a split the row of the last clip at or before it (clips at every third frame of a segment)."""
    counts = np.diff(start)
    kept = np.concatenate([np.arange(c) % EVERY == 0 for c in counts])
    return (np.cumsum(kept) - 1).astype(np.int32)


def files(folder: Path, split: str, step: str, count: int, mode: str) -> dict[str, np.ndarray]:
    if step == "frames":
        shapes = {f"{view}_{kind}": (count, *shape) for view in VIEWS for kind, shape in (("dino3", (384,)), ("grid", (GRID * GRID, 384)))}
    else:
        shapes = {"vjepa_slices": (count, SLICES, 1024), "vjepa_grid": (count, GRID * GRID, 1024)}
    if mode == "w+":
        return {name: np.lib.format.open_memmap(folder / f"gray_{split}_{name}.npy", mode="w+", dtype=np.float16, shape=shape) for name, shape in shapes.items()}
    return {name: np.load(folder / f"gray_{split}_{name}.npy", mmap_mode=mode) for name in shapes}


def prepare(args) -> None:
    for split in SPLITS:
        start = arrays(args.ee4d, split)[-1]
        rows = clip_rows(start)
        for step, count in (("frames", int(start[-1])), ("clips", int(rows[-1]) + 1)):
            marks = args.ee4d / "images_done" / step / split
            if not marks.is_dir():  # made once; the files are filled by many jobs
                files(args.ee4d, split, step, count, "w+")
                marks.mkdir(parents=True)
        np.save(args.ee4d / f"gray_{split}_vjepa_rows.npy", rows)
        print(f"{split}: {int(start[-1]):,d} frames, {int(rows[-1]) + 1:,d} clips")


def takes_of(args, split: str, step: str):
    """The takes of this part that are still to do: (take, rows of the split's arrays, the video frame each shows, the video, where to mark it)."""
    *_rest, names, start = arrays(args.ee4d, split)
    by_take = segments(names, start)
    takes = args.takes or sorted(by_take)[args.part :: args.parts]
    print(f"{split}: {len(takes)} takes", flush=True)
    for take in takes:
        finished = args.ee4d / "images_done" / step / split / f"{take}.json"
        if take not in by_take or (finished.exists() and not args.redo):
            continue
        rows = np.concatenate([np.arange(start[i], start[i + 1]) for i in by_take[take]])
        shown = np.concatenate([int(str(names[i]).split("___")[1]) + 2 * np.arange(start[i + 1] - start[i]) for i in by_take[take]])
        local = np.concatenate([np.arange(start[i + 1] - start[i]) for i in by_take[take]])  # the frame's number in its segment
        if args.limit is not None:
            rows, local, shown = rows[shown < args.limit], local[shown < args.limit], shown[shown < args.limit]
        order = np.argsort(shown, kind="stable")
        folder = args.videos / "takes" / take
        videos = sorted((folder / "frame_aligned_videos" / "downscaled" / "448").glob("aria*_214-1.mp4"))
        if not videos or not (folder / "trajectory" / "online_calibration.jsonl").is_file() or not len(rows):
            print(f"{split} {take}: skipped, {'no video' if not videos else 'no calibration' if len(rows) else 'no frames'}", flush=True)
            continue
        yield take, rows[order], shown[order], local[order], videos[0], lens_of(folder), finished


def mark(args, finished: Path, split: str, take: str, wanted: int, filled: int, read: int, began: float) -> None:
    complete = args.limit is None and filled == wanted
    if complete:
        finished.write_text(json.dumps({"take": take, "filled": filled, "video_frames_read": read, "seconds": round(time.time() - began)}, indent=1))
    print(f"{split} {take}: {filled:,d} of {wanted:,d} in {time.time() - began:.0f} s{'' if filled == wanted else '  (the video is shorter)'}", flush=True)


@torch.no_grad()
def frames(args) -> None:
    sys.path.insert(0, str(STEER))
    from data.nymeria.ego_encoder import DINOV3_REPO, DINOV3_WEIGHTS, _load_dinov3

    device = "cuda" if torch.cuda.is_available() else "cpu"
    backbone = _load_dinov3(DINOV3_REPO, DINOV3_WEIGHTS).to(device).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    for split in SPLITS:
        out = files(args.ee4d, split, "frames", 0, "r+")
        for take, rows, shown, _local, video, lens, finished in takes_of(args, split, "frames"):
            began, done, filled = time.time(), 0, 0
            for batch in frames_of(video, 1, int(shown[-1]) + 1, args.batch):
                low, high = np.searchsorted(shown, [done, done + len(batch)])
                if high > low:
                    wanted, which = np.unique(shown[low:high] - done, return_inverse=True)  # a frame can be in two segments
                    picked = batch[torch.from_numpy(wanted)].to(device).float()
                    into = np.argsort(rows[low:high], kind="stable")  # write in the order of the file
                    for view in VIEWS:
                        image = torch.nn.functional.avg_pool2d(picked, picked.shape[-1] // IMAGE) if view == "fisheye" else pinhole(picked, lens, IMAGE)
                        features = backbone.forward_features((image / 255 - mean) / std)
                        tokens = features["x_norm_patchtokens"].float()  # (b, 196, 384), rows of 14 patches from the top
                        side = int(round(tokens.shape[1] ** 0.5))
                        cells = torch.nn.functional.avg_pool2d(tokens.reshape(-1, side, side, tokens.shape[-1]).permute(0, 3, 1, 2), side // GRID).flatten(2).permute(0, 2, 1)
                        out[f"{view}_dino3"][rows[low:high][into]] = features["x_norm_clstoken"].half().cpu().numpy()[which[into]]
                        out[f"{view}_grid"][rows[low:high][into]] = cells.half().cpu().numpy()[which[into]]
                    filled += high - low
                done += len(batch)
            for array in out.values():
                array.flush()
            mark(args, finished, split, take, len(rows), filled, done, began)


@torch.no_grad()
def clips(args) -> None:
    from transformers import AutoModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModel.from_pretrained(args.weights).to(device).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 1, 3, 1, 1)
    side = CLIP_SIZE // 16
    for split in SPLITS:
        out = files(args.ee4d, split, "clips", 0, "r+")
        index = np.load(args.ee4d / f"gray_{split}_vjepa_rows.npy")
        for take, rows, shown, local, video, lens, finished in takes_of(args, split, "clips"):
            began = time.time()
            kept = local % EVERY == 0
            rows, shown = rows[kept], shown[kept]
            nows, which = np.unique(shown, return_inverse=True)  # the video frames a clip ends at; a frame can be in two segments
            members = [np.flatnonzero(which == k) for k in range(len(nows))] if len(nows) != len(shown) else [np.array([k]) for k in range(len(nows))]
            clip = lambda now: np.maximum(now - STRIDE * (FRAMES - 1) + STRIDE * np.arange(FRAMES), 0)  # noqa: E731
            needed = np.zeros(int(nows[-1]) + 1, dtype=bool)
            for now in nows:
                needed[clip(now)] = True
            store, done, pending = {}, 0, 0
            for batch in frames_of(video, 1, int(nows[-1]) + 1, 64):
                keep = needed[done : done + len(batch)]
                if keep.any():
                    views = pinhole(batch[torch.from_numpy(keep)].to(device).float(), lens, CLIP_SIZE).round().clamp(0, 255).to(torch.uint8).cpu()
                    for f, view in zip(np.flatnonzero(keep) + done, views):
                        store[int(f)] = view
                done += len(batch)
                while pending < len(nows) and nows[pending] < done:  # the clips whose last frame has been decoded
                    chunk = [k for k in range(pending, min(pending + args.batch, len(nows))) if nows[k] < done]
                    stacked = torch.stack([torch.stack([store[int(f)] for f in clip(nows[k])]) for k in chunk]).to(device).float()  # (b, 16, 3, S, S)
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                        tokens = model(pixel_values_videos=(stacked / 255 - mean) / std, skip_predictor=True).last_hidden_state.float()
                    tokens = tokens.reshape(len(chunk), SLICES, side, side, -1)  # time, height, width
                    grid = torch.nn.functional.adaptive_avg_pool2d(tokens[:, -1].permute(0, 3, 1, 2), GRID).flatten(2).permute(0, 2, 1).half().cpu().numpy()
                    slices = tokens.mean((2, 3)).half().cpu().numpy()
                    for n, k in enumerate(chunk):
                        out["vjepa_grid"][index[rows[members[k]]]] = grid[n]
                        out["vjepa_slices"][index[rows[members[k]]]] = slices[n]
                    pending += len(chunk)
                    oldest = int(clip(nows[pending])[0]) if pending < len(nows) else done
                    for f in [f for f in store if f < oldest]:
                        del store[f]
            for array in out.values():
                array.flush()
            mark(args, finished, split, take, len(nows), pending, done, began)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("step", choices=("prepare", "frames", "clips"))
    parser.add_argument("--takes", nargs="+", default=None, help="default: every take of the split")
    parser.add_argument("--ee4d", type=Path, required=True)
    parser.add_argument("--videos", type=Path, default=VIDEOS)
    parser.add_argument("--weights", default=MODEL, help="Hugging Face name or local folder of the V-JEPA 2 model")
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1, help="do takes part, part + parts, ... of the sorted list")
    parser.add_argument("--limit", type=int, default=None, help="only video frames before this one (a test)")
    parser.add_argument("--batch", type=int, default=None, help="frames (default 64) or clips (default 16) per pass")
    parser.add_argument("--redo", action="store_true")
    args = parser.parse_args()
    args.batch = args.batch or (16 if args.step == "clips" else 64)
    if getattr(torch.version, "hip", None):
        torch.backends.cuda.preferred_blas_library("cublas")
    {"prepare": prepare, "frames": frames, "clips": clips}[args.step](args)


if __name__ == "__main__":
    main()
