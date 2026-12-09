#!/usr/bin/env python3
"""V-JEPA 2 grids for steerv1-vjepa: per moment one clip for each number of seen frames, made of the seen frames only.

    python -m gray.vjepa_seen --part 0 --parts 16
    python -m gray.vjepa_seen --limit 8 --time <sequence id>      # a test: the first 8 moments of one recording, with timing

steerv1 is given N seen frames of a moment's 75 (5 s at 15 per second) and reads the image grid of the last seen one.
V-JEPA 2 encodes a clip as a whole: every token has looked at every frame of its clip. So the grid for N seen frames has
to come from a clip of exactly those frames; a clip of the whole moment cannot be cut to N afterwards. Per moment:

    clips    frames now .. now + T - 1 at the full 15 per second for T = 2, 4, ..., 74 (a token spans 2 frames), and for one
             seen frame that frame twice: 38 clips. The pinhole view of gray/pinhole.py (79.6 degrees) at 256 x 256.
    kept     of each clip the newest time slice: 16 x 16 tokens averaged 2 x 2 to 8 x 8 cells of 1024 numbers
             (DINOv3's grid in steerv1 is 14 x 14 averaged 2 x 2 to 7 x 7)

    <out>/<id>/grids.npy    (M, 38, 64, 1024) f16: moment, clip (index 0: one frame; index k: 2k frames), cell row by row
    <out>/<id>/nows.npy     (M,) i32: the frame each moment starts at (the row of the cache's dino.npy); no shifted starts
    <out>/<id>/meta.json    counts and timing

For N seen frames read clip N // 2 (N = 1: clip 0); an odd N and N = 75 leave out the last seen frame.
The moments are those of the navigation subset, training and held out, at the start of their sentence.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from gray.features import CACHE
from gray.pinhole import VIEW, frames_of
from gray.rectify import SEQUENCES, calibration, lookup, mounting, rectify

OUT = Path("/ptmp/enazaren/gray/vjepa-seen")
MODEL = "facebook/vjepa2-vitl-fpc64-256"
SIZE, FINE, GRID = 256, 4, 8
LONGEST = 74  # frames of the longest clip
LENGTHS = [2] + list(range(2, LONGEST + 1, 2))  # clip 0 is one frame twice
CLIPS = len(LENGTHS)


@torch.no_grad()
def encode(name: str, nows: np.ndarray, args, model, device: str) -> dict:
    began = time.time()
    folder = args.cache / name
    count = len(np.load(folder / "dino.npy", mmap_mode="r"))
    every = round(json.loads((folder / "meta.json").read_text())["video_fps"] / 15)
    nows = np.unique(nows[(nows >= 0) & (nows + LONGEST <= count)])
    if args.limit is not None:
        nows = nows[: args.limit]
    needed = np.zeros(count, dtype=bool)
    for now in nows:
        needed[now : now + LONGEST] = True
    target = args.out / name
    target.mkdir(parents=True, exist_ok=True)
    grids = np.lib.format.open_memmap(target / "grids.tmp.npy", mode="w+", dtype=np.float16, shape=(len(nows), CLIPS, GRID * GRID, 1024))
    sequence = args.videos / name
    lens, on_glasses = calibration(sequence)
    clockwise = bool(mounting(sequence, on_glasses)[0] > 0)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 1, 3, 1, 1)
    where, store, done, pending = None, {}, 0, 0
    spent = np.zeros(CLIPS)  # seconds of encoding per clip length

    def flush(upto: int) -> None:
        """Encode the clips of every pending moment whose last frame has been decoded."""
        nonlocal pending
        while pending < len(nows) and nows[pending] + LONGEST <= upto:
            chunk = [int(n) for n in nows[pending : pending + args.batch] if n + LONGEST <= upto]
            video = torch.stack([torch.stack([store[f] for f in range(n, n + LONGEST)]) for n in chunk]).to(device)  # (b, 74, 3, S, S) u8
            for k, length in enumerate(LENGTHS):
                clip = video[:, [0, 0]] if k == 0 else video[:, :length]
                tick = time.time()
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                    tokens = model(pixel_values_videos=(clip.float() / 255 - mean) / std, skip_predictor=True).last_hidden_state.float()
                side = SIZE // 16
                last = tokens.reshape(len(chunk), length // 2, side, side, -1)[:, -1].permute(0, 3, 1, 2)
                grid = torch.nn.functional.adaptive_avg_pool2d(last, GRID).flatten(2).permute(0, 2, 1).half().cpu().numpy()
                spent[k] += time.time() - tick
                grids[pending : pending + len(chunk), k] = grid
            pending += len(chunk)
            oldest = int(nows[pending]) if pending < len(nows) else count
            for f in [f for f in store if f < oldest]:
                del store[f]

    last_needed = int(nows[-1]) + LONGEST if len(nows) else 0
    for frames in frames_of(sequence / "preview_rgb.mp4", every, last_needed, 32):
        keep = needed[done : done + len(frames)]
        if keep.any():
            picked = frames[torch.from_numpy(keep)].to(device).float()
            if where is None:
                where = lookup(lens, picked.shape[-1], clockwise, view=VIEW, wide=SIZE * FINE, high=SIZE * FINE).to(device).float()
            views = torch.nn.functional.avg_pool2d(rectify(picked, where), FINE).round().clamp(0, 255).to(torch.uint8).cpu()
            for f, view in zip(np.flatnonzero(keep) + done, views):
                store[int(f)] = view
        done += len(frames)
        flush(done)
    if pending != len(nows):
        raise RuntimeError(f"{name}: decoded {done} frames, encoded {pending} of {len(nows)} moments")
    grids.flush()
    del grids
    (target / "grids.tmp.npy").rename(target / "grids.npy")
    np.save(target / "nows.npy", nows.astype(np.int32))
    result = {"sequence_id": name, "frames": count, "moments": int(len(nows)), "clips": CLIPS, "model": MODEL, "size": SIZE, "grid": GRID,
              "view_degrees": VIEW, "complete": args.limit is None, "seconds": round(time.time() - began), "encoding_seconds": round(float(spent.sum())),
              "bytes": (target / "grids.npy").stat().st_size}
    if args.time:
        result["encoding_seconds_by_frames"] = {("1" if k == 0 else str(length)): round(float(spent[k]), 2) for k, length in enumerate(LENGTHS)}
    (target / "meta.json").write_text(json.dumps(result, indent=1))
    return result


def claim(folder: Path, stale: float = 1800.0) -> bool:
    """Mark a recording as being worked on, so that jobs running side by side do not write the same files.
    A claim older than ``stale`` seconds is from a job that was stopped and is taken over."""
    folder.mkdir(parents=True, exist_ok=True)
    mark = folder / "claim"
    for _ in range(2):
        try:
            os.close(os.open(mark, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            return True
        except FileExistsError:
            try:
                if time.time() - mark.stat().st_mtime < stale:
                    return False
                mark.unlink()
            except FileNotFoundError:
                pass
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("sequences", nargs="*", help="default: every recording with a moment of the navigation subset")
    parser.add_argument("--moments", type=Path, default=Path("/ptmp/enazaren/gray/moments/moments.npz"))
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--videos", type=Path, default=SEQUENCES)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--weights", default=MODEL, help="Hugging Face name or local folder of the V-JEPA 2 model")
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None, help="only the first moments of each recording (a test)")
    parser.add_argument("--batch", type=int, default=8, help="moments per pass")
    parser.add_argument("--time", action="store_true", help="also record the encoding time per clip length, and print the totals to expect")
    parser.add_argument("--redo", action="store_true")
    parser.add_argument("--minutes", type=float, default=None, help="the job's time limit: a recording that would not finish within it is left for another job")
    args = parser.parse_args()

    from transformers import AutoModel

    if torch.version.hip:
        torch.backends.cuda.preferred_blas_library("cublas")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModel.from_pretrained(args.weights).to(device).eval()
    table = np.load(args.moments)
    by_sequence: dict[str, list[int]] = {}
    for name, now in zip(table["sequence"][table["subset"]].tolist(), table["now"][table["subset"]].tolist()):
        by_sequence.setdefault(name, []).append(now)
    total = sum(len(v) for v in by_sequence.values())
    everyone = sorted(by_sequence)
    own = everyone[args.part :: args.parts]
    names = args.sequences or own + [n for n in everyone if n not in set(own)]  # its own part first, then what others have not done
    started = time.time()
    print(f"{len(names)} recordings on {device}; {CLIPS} clips per moment, up to {LONGEST} frames; {total:,d} moments in {len(by_sequence)} recordings in all", flush=True)
    results = []
    for i, name in enumerate(names):
        finished = args.out / name / "meta.json"
        if finished.exists() and not args.redo and json.loads(finished.read_text())["complete"]:
            continue
        if args.minutes is not None:  # about 100 s to read a video of 18,000 frames, 2.5 s per moment
            need = len(np.load(args.cache / name / "dino.npy", mmap_mode="r")) / 18000 * 100 + len(by_sequence.get(name, [])) * 2.5 + 45
            if time.time() - started + need > args.minutes * 60:
                continue
        if not claim(args.out / name):
            continue
        r = encode(name, np.array(by_sequence.get(name, []), dtype=np.int64), args, model, device)
        (args.out / name / "claim").unlink(missing_ok=True)
        results.append(r)
        print(f"{i + 1}/{len(names)} {name}: {r['moments']:,d} moments in {r['seconds']} s ({r['encoding_seconds']} s encoding), {r['bytes'] / 1e6:.0f} MB", flush=True)
        if args.time:
            print("  encoding seconds by clip frames:", r["encoding_seconds_by_frames"], flush=True)
    if args.time and results:
        moments = sum(r["moments"] for r in results)
        encoding, everything, size = (sum(r[key] for r in results) / moments for key in ("encoding_seconds", "seconds", "bytes"))
        print(f"per moment: {encoding:.2f} s encoding, {everything:.2f} s with decoding up to the last moment, {size / 1e6:.2f} MB", flush=True)
        print(f"all {total:,d} moments: {total * encoding / 3600:.0f} GPU hours of encoding, {total * size / 1e9:.0f} GB "
              f"(decoding comes on top: each recording's video is read once, up to its last moment)", flush=True)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
