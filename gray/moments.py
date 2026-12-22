#!/usr/bin/env python3
"""Training samples that start where a narration sentence starts ("moments").

    python -m gray.moments --out <folder>          # build the list of moments

Nymeria's narration describes a recording in consecutive pieces of 5 s, one sentence each. A
moment is one such piece: "now" is the frame where the sentence begins, the text is that one
sentence, and the head path to predict is the 5 s it describes. The model is given the 2 s
before now.

    past     HISTORY = 30 frames up to and including now (2 s)
    future   FUTURE = 75 frames after now (5 s)

The list (moments.npz) has one row per sentence that has enough frames around it:

    sequence, sentence   the recording and the sentence's number in the cache's sentences.json
    now                  the frame where the sentence begins (index into the track and the image features)
    reach                largest horizontal distance (m) of the head from where it is at now, within the future
    going                reach >= 1 m
    walk                 the sentence mentions walking (gray.census.WALK)
    destination          the places it says the person goes to (gray.census.destinations), joined by "; "
    has_map, floor       a room map exists (gray/layout.py); share of the future path over annotated floor
    wall                 share of the future path inside a wall of the map (a check: should be 0)
    held                 the recording's location is held out (the same locations as in gray.common.split)
    subset               the navigation subset: indoor, every going moment and 12 % of the others

``Moments`` is the base of the dataset on top of the list, the tracks (gray/tracks.py), the image features
(gray/pinhole.py) and the cache's text features.
"""

from __future__ import annotations

import argparse
import csv
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from gray.census import WALK, destinations
from gray.common import CACHE
from gray.layout import Layout
from gray.tracks import to_world

HISTORY, FUTURE = 30, 75
EARLY, LATE = 5, 15  # in training now is moved by up to 5 frames before and 15 after the start of the sentence
OUT = Path("/ptmp/enazaren/gray/moments")


def held_locations(cache: Path, holdout: float = 0.15) -> set[str]:
    """The locations held out for evaluation: every k-th by name, as in gray.common.split."""
    locations = sorted({m["location"] for m in json.loads((cache / "index.json").read_text())["sequences"]})
    every = max(2, round(1 / holdout))
    return set(locations[every - 1 :: every])


def one(job: tuple[str, str, str, str]) -> dict | None:
    name, cache, tracks, maps = job
    path = Path(tracks) / f"{name}.npz"
    if not path.exists():
        return None
    track = np.load(path)
    pose, floor, valid = track["pose"], track["floor"], track["valid"]
    spoken = [s["text"] for s in json.loads((Path(cache) / name / "sentences.json").read_text())]
    layout = Layout(Path(maps) / f"{name}.npz") if (Path(maps) / f"{name}.npz").exists() else None
    rows = []
    for sentence, (begin, _end) in enumerate(track["sentences"]):
        now = int(begin)
        if now - HISTORY + 1 - EARLY < 0 or now + FUTURE + LATE >= len(pose) or not valid[now - HISTORY + 1 - EARLY : now + FUTURE + LATE + 1].all():
            continue
        future = pose[now + 1 : now + FUTURE + 1, :3]
        row = {"sentence": sentence, "now": now, "reach": float(np.hypot(future[:, 0] - pose[now, 0], future[:, 2] - pose[now, 2]).max()),
               "walk": bool(WALK.search(spoken[sentence])), "destination": "; ".join(sorted({p for p, _room in destinations(spoken[sentence])})),
               "floor": np.nan, "wall": np.nan}
        if layout is not None:
            world = to_world(future[::3].astype(np.float64), floor[now + 1 : now + FUTURE + 1 : 3, None][:, 0])
            flags = layout.flags_world(world, layout.storeys_world(world))
            row["floor"], row["wall"] = float(flags["floor"].mean()), float(flags["wall"].mean())
        rows.append(row)
    meta = json.loads((Path(cache) / name / "meta.json").read_text())
    return {"name": name, "location": meta["location"], "script": meta["script"], "rows": rows}


def build(args) -> None:
    names = sorted(p.parent.name for p in args.cache.glob("*/head.npy"))[: args.limit]
    with Pool(args.workers) as pool:
        results = [r for r in pool.imap(one, [(n, str(args.cache), str(args.tracks), str(args.maps)) for n in names], chunksize=4) if r]
    held = held_locations(args.cache)
    with args.catalog.open() as handle:
        setting = {row["script"]: row["setting"] for row in csv.DictReader(handle)}
    column = lambda key, kind: np.array([row[key] for r in results for row in r["rows"]], dtype=kind)  # noqa: E731
    per = lambda value: np.array([value(r) for r in results for _row in r["rows"]])  # noqa: E731
    reach, floor, walk = column("reach", np.float32), column("floor", np.float32), column("walk", bool)
    where = per(lambda r: setting.get(r["script"], "unknown"))
    going, has_map = reach >= args.min_reach, np.isfinite(floor)
    indoor = (where != "outdoor") & np.where(has_map, floor >= args.min_floor, where == "indoor")
    subset = indoor & (going | (np.random.default_rng(0).random(len(reach)) < args.keep_staying))
    is_held = per(lambda r: r["location"] in held)
    destination = column("destination", str)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "moments.npz", sequence=per(lambda r: r["name"]), sentence=column("sentence", np.int32), now=column("now", np.int32),
                        reach=reach, going=going, walk=walk, destination=destination, has_map=has_map, floor=floor, wall=column("wall", np.float32),
                        held=is_held, subset=subset)

    total = len(reach)
    print(f"{total:,d} moments from {sum(bool(r['rows']) for r in results)} recordings with narration ({len(results)} recordings have a track)")
    print(f"  get {args.min_reach:g} m or further within {FUTURE / 15:g} s: {going.mean():.0%}; the sentence mentions walking: {walk.mean():.0%}; "
          f"it names a destination: {(destination != '').mean():.0%}; a room map exists: {has_map.mean():.0%}")
    print(f"  text against movement: of the moments whose sentence mentions walking {going[walk].mean():.0%} go, of the others {going[~walk].mean():.0%}")
    print(f"  recorded future paths inside a wall of the map: {np.nanmean(column('wall', np.float32)):.3%} of the points (should be 0)")
    print(f"  dropped as not indoor: {(where == 'outdoor').sum():,d} from outdoor activities, {((where != 'outdoor') & has_map & (floor < args.min_floor)).sum():,d} with a map "
          f"but less than {args.min_floor:.0%} of the path over annotated floor, {((where == 'mixed') & ~has_map).sum():,d} from mixed activities without a map")
    print(f"navigation subset: {subset.sum():,d} moments; {(subset & going).sum():,d} go and {(subset & ~going).sum():,d} stay; "
          f"{(subset & ~is_held).sum():,d} for training, {(subset & is_held).sum():,d} held out ({(subset & is_held & going).sum():,d} of them go, "
          f"{(subset & is_held & has_map).sum():,d} have a map, {(subset & is_held & (destination != '')).sum():,d} name a destination)")
    print(f"wrote {args.out / 'moments.npz'}", flush=True)


class Moments(Dataset):
    """The moments of the navigation subset, for training (``held`` False) or evaluation (True): which rows of the list, and the
    folders their inputs are read from. gray/steer.py's ``Clips`` makes the items.

    ``jitter`` moves the start by -5 to +15 frames at random. ``patches``: a folder of gray/patches.py (image grids). ``body``: a
    folder of gray/body.py. ``only``: a further choice of rows. ``everything``: all moments of the split, not only the navigation
    subset. ``text``: "tokens" gives CLIP's output per word piece (up to 77, 768); "sentence" one CLIP vector per sentence; "t5"
    the T5 encoder's output per word piece, from the folder ``t5`` (both tried and parked, archive/README.md).
    """

    def __init__(self, listing: Path, tracks: Path, images: Path, cache: Path = CACHE, held: bool = False, jitter: bool = False,
                 patches: Path | None = None, only: np.ndarray | None = None, everything: bool = False, body: Path | None = None,
                 text: str = "tokens", t5: Path | None = None) -> None:
        self.table = dict(np.load(listing))
        keep = (self.table["subset"] | everything) & (self.table["held"] == held)
        self.rows = np.flatnonzero(keep if only is None else keep & only)
        self.tracks, self.images, self.cache, self.jitter, self.patches, self.body = tracks, images, cache, jitter, patches, body
        if text not in ("tokens", "sentence", "t5"):
            raise ValueError(f"text is 'tokens', 'sentence' or 't5', not {text!r}")
        if text == "t5" and t5 is None:
            raise ValueError("text 't5' needs a folder of T5 features")
        self.text, self.t5 = text, t5
        self._open: dict[str, dict] = {}

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return self.item(index)


def collate(items: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    batch = {key: torch.stack([item[key] for item in items]) for key in items[0] if key != "text"}
    longest = max(1, max(item["text"].shape[0] for item in items))
    batch["text"] = torch.zeros(len(items), longest, items[0]["text"].shape[-1])
    batch["text_valid"] = torch.zeros(len(items), longest, dtype=torch.bool)
    for i, item in enumerate(items):
        count = item["text"].shape[0]
        batch["text"][i, :count] = item["text"]
        batch["text_valid"][i, :count] = True
    return batch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--tracks", type=Path, default=Path("/ptmp/enazaren/gray/tracks"))
    parser.add_argument("--maps", type=Path, default=Path("/ptmp/enazaren/gray/layout"))
    parser.add_argument("--catalog", type=Path, default=Path("/u/enazaren/projects/STEER/data/nymeria_catalog.csv"), help="says per activity whether it is indoor, outdoor or mixed")
    parser.add_argument("--min-reach", type=float, default=1.0)
    parser.add_argument("--keep-staying", type=float, default=0.12)
    parser.add_argument("--min-floor", type=float, default=0.8)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--limit", type=int, default=None)
    build(parser.parse_args())


if __name__ == "__main__":
    main()
