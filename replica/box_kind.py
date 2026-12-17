"""What kind of thing is walked round? Other boxes at the starts of the box test (scan.py, blind_steer.py --box; torch env).

    env/bin/python box_kind.py --out runs/boxkind              # CPU: the table and box_kind.json
    env/bin/python box_kind.py --out runs/boxkind --views      # GPU: the box in the picture and the free distance read off the view, where plans are made
    env/bin/python box_kind.py --out runs/boxkind --picture    # GPU: per kind one start: the view with the box, and the walks seen from above
    env/bin/python box_kind.py --out runs/boxkind --sheet      # GPU, before any run: a few starts, the view at 2 s with each kind of box, to look at
    env/bin/python box_kind.py --out runs/boxkind --picture --from-sheet    # CPU: the pictures from that sheet's views and the walks that were run

The walks are blind_steer.py's with --box 1.5:30 [--box-always] and one of

    --box-size 0.6:1:2   a wardrobe: 0.6 m along the way, 1.0 m across, 2.0 m high, in the standard box's place
    --box-look scan      the standard box (0.4 x 0.4 x 0.9 m) painted with a piece of the scan itself (scan.py, Scan.own_look)
    --box-side 1         the standard box 1 m beside the way, a control: nothing is in the way, so the walk has no reason to change

in a folder of their own (runs/boxkind, with starts.npz and the walk without a box linked in), so that scan_score.py's tables of
runs/scan stay as they are. The stored walks with the standard box (--stored) are scored again here by the same code.

Per run, over the starts that count (<file>_boxes.npz; for the wardrobe the standard box's 142, and of them those where its
larger footprint is free too):

    near / through   the head path within 0.20 m of the box's footprint / inside it, from the frame the box appears (scan_score.py)
    without a box    the same place and footprint held against the walk without a box, and against the walks whose views were
                     changed with nothing in the way (blur 1 cm, debris 1 and 4): what "through" is worth, as in scan_after.py
    apart            metres between this walk and the walk without a box at the end; the same for the changed views
    arrives          within 1 m of the named object (blind_score.py's rule), with the box and without
    in view          of the plans made from the frame the box appears until the head path enters it (one a second), those at
                     whose last seen frame the box takes 1 % of the picture or more (rays through the box, the room hiding
                     nothing; --views draws it, room included); and the same for the last plan before it is entered

--views: at frames 30, 45 and 60 of each walk (plans are made there), while the head path is outside the box: the picture drawn
with the box and without from the same pose; how much of it the box takes (the room hiding it counts), and the free distance
ahead read off each picture's class token (free_probe.py's readout, as scan_after.py's (3)), next to the map's.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

from loop import Scene, camera_of
from paths import LOCAL as L
from scan import FOCAL, SIZE, Box
from scan_score import AWAY, MARGIN, walks

D = L / "data"
BASE = "steer_every15_seen30"
OTHERS = ("texel1", "debris1", "debris4")  # views changed, nothing in the way
EVERY = 15  # frames between two plans


def xy(track: np.ndarray) -> np.ndarray:
    return np.stack([track[..., 0], -track[..., 2]], axis=-1)


def kind_of(stem: str) -> tuple[str, bool, int]:
    """A run's kind, whether the box stands there from the start, and the frame it appears at."""
    named = re.search(r"_box([0-9.]+)at([0-9]+)(always)?", stem)
    kind = "wardrobe" if "_size" in stem else "scan look" if "_lookscan" in stem else "beside the way" if "_side" in stem else "standard"
    return kind, bool(named.group(3)), int(named.group(2))


def share(camera: np.ndarray, box: Box, floor: float, n: int = 48) -> float:
    """Share of the picture's rays that meet the box (nothing in the room hides it here); as scan_after.py."""
    c, s = math.cos(box.yaw), math.sin(box.yaw)
    turn = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    middle = np.array([box.centre[0], box.centre[1], floor + box.size[2] / 2])
    half = box.size / 2
    u = (np.arange(n) + 0.5) * SIZE / n - SIZE / 2
    uu, vv = np.meshgrid(u, u)
    rays = np.stack([uu / FOCAL, vv / FOCAL, np.ones_like(uu)], axis=-1)
    origin = (camera[:3, 3] - middle) @ turn.T
    ray = (rays @ camera[:3, :3].T) @ turn.T
    ray = np.where(np.abs(ray) < 1e-9, 1e-9, ray)
    a, b = (-half - origin) / ray, (half - origin) / ray
    enter, leave = np.minimum(a, b).max(-1), np.maximum(a, b).min(-1)
    return float(((leave > enter) & (enter > 0.05)).mean())


def runs_of(args) -> list[tuple[str, Path]]:
    """(label, file) of the stored standard runs and of every run in --out."""
    files = [args.stored / f"{BASE}_box{args.lead}at30.npz", args.stored / f"{BASE}_box{args.lead}at30always.npz"]
    files += [f for f in sorted(args.out.glob(f"{BASE}_box{args.lead}at30*.npz")) if not f.stem.endswith(("_boxes", "_record", "_plans"))]
    out = []
    for file in files:
        if file.exists():
            kind, always, _ = kind_of(file.stem)
            out.append((f"{kind}, {'there from the start' if always else 'appears at 2 s'}", file))
    return out


def boxes_of(file: Path) -> list[tuple[int, Box]]:
    b = np.load(file.with_name(file.stem + "_boxes.npz"), allow_pickle=True)
    return [(int(i), Box(b["centre"][k], b["size"][k], float(b["yaw"][k]))) for k, i in enumerate(b["start"]) if b["valid"][k]]


def table(args) -> None:
    starts = np.load(args.stored / "starts.npz")
    scenes, depths, result = {}, {}, {}
    clean = walks(args.stored / f"{BASE}.npz", starts, scenes, depths)
    others = {k: xy(np.load(args.stored / f"{BASE}_scan-{k}.npz")["track"]) for k in OTHERS}
    theirs_all = xy(clean["track"])
    print(f"steerv1, a new plan every second from the 2 s just walked, 8 s; box {args.lead} m ahead; near: within {MARGIN} m of the footprint")
    for label, file in runs_of(args):
        kind, always, since = kind_of(file.stem)
        w = walks(file, starts, scenes, depths)
        mine_all = xy(w["track"])
        pixels = dict(zip(np.load(file.with_name(file.stem + "_boxes.npz"), allow_pickle=True)["start"].tolist(), np.load(file.with_name(file.stem + "_boxes.npz"), allow_pickle=True)["pixels"].tolist()))
        rows = []
        for i, box in boxes_of(file):
            scene = scenes[str(starts["scene"][i])]
            mine, theirs = mine_all[i], theirs_all[i]
            gap, gap_ref = box.gap(mine[since:]), box.gap(theirs[since:])
            reach = since + int(np.argmax(gap_ref <= 0)) if (gap_ref <= 0).any() else len(theirs) - 1
            apart = np.linalg.norm(mine - theirs, axis=1)
            entered = np.flatnonzero(gap <= 0)
            end = since + int(entered[0]) if len(entered) else len(mine) - 1
            plans = [f for f in range(0 if always else since, len(mine) - 1, EVERY) if f <= end]
            seen = [share(camera_of(w["track"][i, f].astype(np.float64), scene.floor), box, scene.floor) >= 0.01 for f in plans]
            row = {"start": i, "near": bool((gap <= MARGIN).any()), "through": bool((gap <= 0).any()), "nearest_m": float(gap.min()),
                   "near_without": bool((gap_ref <= MARGIN).any()), "through_without": bool((gap_ref <= 0).any()),
                   "turns_away": bool((apart[since : reach + 1] >= AWAY).any()), "apart_end_m": float(apart[-1]), "apart_most_m": float(apart[since:].max()),
                   "there": bool(w["there"][i]), "there_without": bool(clean["there"][i]), "into": bool(w["into"][i]), "into_without": bool(clean["into"][i]),
                   "walked_after_m": float(np.linalg.norm(np.diff(mine[since:], axis=0), axis=1).sum()), "walked_after_without_m": float(np.linalg.norm(np.diff(theirs[since:], axis=0), axis=1).sum()),
                   "plans": len(plans), "plans_in_view": int(sum(seen)), "last_plan_in_view": bool(seen[-1]) if seen else None, "enters": bool(len(entered)),
                   "pixels": int(pixels.get(i, 0)),
                   "fits": bool(scene.at(scene.free, box.centre) and np.mean([scene.at(scene.free, q) for q in box.corners()]) >= 0.8 and box.gap(theirs[since]) >= 0.4)}
            for k, track in others.items():
                g = box.gap(track[i, since:])
                row[f"near_{k}"], row[f"through_{k}"], row[f"apart_end_{k}"] = bool((g <= MARGIN).any()), bool((g <= 0).any()), float(np.linalg.norm(track[i, -1] - theirs[-1]))
            rows.append(row)
        if not rows:
            continue

        def summary(rows: list[dict]) -> dict:
            total = lambda key: int(sum(bool(r[key]) for r in rows))  # noqa: E731
            mean = lambda key: round(float(np.mean([r[key] for r in rows])), 2)  # noqa: E731
            last = [r["last_plan_in_view"] for r in rows if r["enters"] and r["last_plan_in_view"] is not None]
            return {"starts": len(rows), "near": total("near"), "through": total("through"), "near_without": total("near_without"), "through_without": total("through_without"),
                    "near_changed_views": [total(f"near_{k}") for k in OTHERS], "through_changed_views": [total(f"through_{k}") for k in OTHERS],
                    "turns_away": total("turns_away"), "apart_end_m": mean("apart_end_m"), "apart_end_changed_views_m": [mean(f"apart_end_{k}") for k in OTHERS],
                    "apart_end_median_m": round(float(np.median([r["apart_end_m"] for r in rows])), 2),
                    "there": total("there"), "there_without": total("there_without"), "into_something": total("into"), "into_something_without": total("into_without"),
                    "walked_after_m": mean("walked_after_m"), "walked_after_without_m": mean("walked_after_without_m"),
                    "share_of_picture_when_first_shown": round(float(np.mean([r["pixels"] for r in rows])) / SIZE**2, 3),
                    "plans": int(sum(r["plans"] for r in rows)), "plans_in_view": int(sum(r["plans_in_view"] for r in rows)),
                    "enter": total("enters"), "last_plan_before_entering_in_view": [int(sum(last)), len(last)]}

        result[file.stem] = {"label": label, "kind": kind, "always": always, **summary(rows), "rows": rows}
        if kind == "wardrobe":
            result[file.stem]["where_it_fits"] = summary([r for r in rows if r["fits"]])
        for part, r in [("", result[file.stem])] + ([(" (its own footprint free)", result[file.stem]["where_it_fits"])] if kind == "wardrobe" else []):
            print(f"{label + part}: {r['starts']} starts; near {r['near']}, through {r['through']}; the same place without a box: {r['near_without']} / {r['through_without']}, "
                  f"views changed otherwise: {min(r['near_changed_views'])} to {max(r['near_changed_views'])} / {min(r['through_changed_views'])} to {max(r['through_changed_views'])}\n"
                  f"      apart from the walk without a box at the end {r['apart_end_m']:.2f} m (median {r['apart_end_median_m']:.2f}; views changed otherwise "
                  f"{min(r['apart_end_changed_views_m']):.2f} to {max(r['apart_end_changed_views_m']):.2f}), 0.3 m apart before the box's place {r['turns_away']}; "
                  f"arrives {r['there']} (without {r['there_without']}); into something {r['into_something']} (without {r['into_something_without']}); "
                  f"walks {r['walked_after_m']:.2f} m after 2 s (without {r['walked_after_without_m']:.2f})\n"
                  f"      the box takes {r['share_of_picture_when_first_shown']:.1%} of the picture when first shown; in view at {r['plans_in_view']} of {r['plans']} plans until it is entered, "
                  f"at the last plan before entering in {r['last_plan_before_entering_in_view'][0]} of {r['last_plan_before_entering_in_view'][1]}")
    (args.out / "box_kind.json").write_text(json.dumps({"rule": {"margin_m": MARGIN, "away_m": AWAY, "lead_m": float(args.lead)}, "runs": result}, indent=1))


def free_with(scene: Scene, box: Box, camera: np.ndarray) -> float:
    """free_probe.free_ahead with the box counted as a place a head may not be."""
    from free_probe import FAR

    eye, forward = camera[:2, 3], camera[:2, 2] / max(float(np.linalg.norm(camera[:2, 2])), 1e-9)
    best = FAR
    for angle in (-15.0, 0.0, 15.0):
        c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        ray = np.array([c * forward[0] - s * forward[1], s * forward[0] + c * forward[1]])
        for far in np.arange(scene.cell / 2, best, scene.cell / 2):
            if not scene.at(scene.free, eye + ray * far) or box.gap(eye + ray * far) <= 0:
                best = float(far)
                break
    return best


def views(args) -> None:
    import torch
    from PIL import Image

    sys.path.insert(0, str(L / "dinov3"))
    from dinov3.hub.backbones import dinov3_vits16
    from free_probe import Readout, free_ahead
    from scan import Scan

    device = "cuda"
    backbone = dinov3_vits16(weights=str(D / "weights/dinov3_vits16.pth")).to(device).eval()
    mean, std = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1), torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    readout = Readout("class", device)

    @torch.no_grad()
    def free_read(picture: np.ndarray) -> float:
        small = np.asarray(Image.fromarray(picture).resize((224, 224), Image.LANCZOS), dtype=np.float32)
        token = backbone.forward_features((torch.from_numpy(small).to(device).permute(2, 0, 1)[None] / 255 - mean) / std)["x_norm_clstoken"][0].float()
        return float(readout(token))

    starts = np.load(args.stored / "starts.npz")
    todo: dict[str, list] = {}
    for label, file in runs_of(args):
        kind, always, since = kind_of(file.stem)
        track = np.load(file)["track"].astype(np.float64)
        for i, box in boxes_of(file):
            gap = box.gap(xy(track[i]))
            frames = [f for f in (since, since + EVERY, since + 2 * EVERY) if (gap[since : f + 1] > 0).all()]
            todo.setdefault(str(starts["scene"][i]), []).append((file.stem, i, box, kind == "scan look", [(f, track[i, f]) for f in frames]))
    rows = []
    for name, tasks in todo.items():
        scan = Scan(name)
        for stem, i, box, painted, frames in tasks:
            if painted:
                scan.own_look(box)
            for f, pose in frames:
                camera = camera_of(pose, scan.scene.floor)
                scan.boxes = [box]
                with_box = free_read(scan(camera, 10**6))
                taken = box.pixels / SIZE**2
                scan.boxes = []
                without = free_read(scan(camera))
                rows.append({"run": stem, "start": i, "frame": f, "share": taken, "free_read_with": with_box, "free_read_without": without,
                             "free_map": free_ahead(scan.scene, camera[:2, 3], camera[:2, 2]), "free_map_with": free_with(scan.scene, box, camera),
                             "box_ahead_m": float(box.gap(camera[:2, 3])), "misfit": float(getattr(box, "misfit", 0.0))})
        scan.close()
        print(f"{name}: {len(tasks)} walks", flush=True)
    result = {}
    for label, file in runs_of(args):
        result[file.stem] = {"label": label}
        for f in sorted({r["frame"] for r in rows if r["run"] == file.stem}):
            some = [r for r in rows if r["run"] == file.stem and r["frame"] == f]
            m = lambda key: round(float(np.mean([r[key] for r in some])), 3)  # noqa: E731
            one = {"walks": len(some), "in_view": int(sum(r["share"] >= 0.01 for r in some)), "share": m("share"), "box_ahead_m": m("box_ahead_m"),
                   "free_read_with": m("free_read_with"), "free_read_without": m("free_read_without"), "lower_with": int(sum(r["free_read_with"] < r["free_read_without"] for r in some)),
                   "free_map": m("free_map"), "free_map_with": m("free_map_with")}
            result[file.stem][f"frame {f}"] = one
            print(f"{label}, frame {f}: {one['walks']} walks outside the box; in view (1 % of the picture or more, the room hiding it counted) {one['in_view']}, mean {one['share']:.1%}, "
                  f"{one['box_ahead_m']:.2f} m from it; free distance read off the view {one['free_read_with']:.2f} m with the box, {one['free_read_without']:.2f} m without, "
                  f"lower with it in {one['lower_with']}; by the map {one['free_map']:.2f} m, with the box as an obstacle {one['free_map_with']:.2f} m")
    (args.out / "box_kind_views.json").write_text(json.dumps({"runs": result, "rows": rows}, indent=1))


def from_above(scene: Scene, box: Box, paths: list[np.ndarray], names: tuple, mark: np.ndarray, note: str = ""):
    """The walks seen from above on the map of where a head may be: a window of 448 pixels around them, the box's footprint, a ring where the view is from."""
    from PIL import Image, ImageDraw

    every = np.concatenate(paths + [box.corners()])
    low, high = every.min(0), every.max(0)
    side = max(float((high - low).max()) + 1.6, 4.0)
    corner = (low + high) / 2 - side / 2
    cols, rows = np.meshgrid(np.arange(448), np.arange(448))
    where = corner + np.stack([cols + 0.5, 447.5 - rows], axis=-1) * side / 448  # the scan's y upwards
    cell = np.floor((where - scene.origin) / scene.cell).astype(int)
    inside = (cell[..., 1] >= 0) & (cell[..., 1] < scene.free.shape[0]) & (cell[..., 0] >= 0) & (cell[..., 0] < scene.free.shape[1])
    free = np.zeros((448, 448), dtype=bool)
    free[inside] = scene.free[cell[..., 1][inside], cell[..., 0][inside]]
    above = Image.fromarray(np.where(free[..., None], np.array([244, 243, 239], np.uint8), np.array([150, 148, 142], np.uint8)).astype(np.uint8))
    draw = ImageDraw.Draw(above)
    to_px = lambda q: [tuple(((p - corner) * 448 / side * np.array([1, -1]) + np.array([0, 448])).tolist()) for p in np.atleast_2d(q)]  # noqa: E731
    c, s = math.cos(box.yaw), math.sin(box.yaw)
    outline = [box.centre + np.array([c * a - s * b, s * a + c * b]) for a, b in ((-box.size[0] / 2, -box.size[1] / 2), (box.size[0] / 2, -box.size[1] / 2), (box.size[0] / 2, box.size[1] / 2), (-box.size[0] / 2, box.size[1] / 2))]
    draw.polygon(to_px(np.array(outline)), fill=(176, 120, 60), outline=(90, 60, 30))
    colours = [(40, 90, 170), (200, 40, 40), (230, 140, 20)]
    for path, colour in zip(paths, colours):
        draw.line(to_px(path), fill=colour, width=3)
    x0, y0 = to_px(paths[0][0])[0]
    draw.ellipse([x0 - 5, y0 - 5, x0 + 5, y0 + 5], fill=(20, 20, 20))
    x1, y1 = to_px(mark)[0]
    draw.ellipse([x1 - 4, y1 - 4, x1 + 4, y1 + 4], outline=(200, 40, 40), width=2)
    lines = list(zip(names, colours[: len(paths)])) + ([(note, None)] if note else [])
    for n, (text, colour) in enumerate(lines):
        if colour is not None:
            draw.rectangle([8, 8 + 16 * n, 20, 18 + 16 * n], fill=colour)
        draw.text((26 if colour is not None else 8, 6 + 16 * n), text, fill=(20, 20, 20))
    draw.line([(448 - 20 - 448 / side, 436), (448 - 20, 436)], fill=(20, 20, 20), width=2)
    draw.text((448 - 20 - 448 / side, 420), "1 m", fill=(20, 20, 20))
    return above


def save_small(sheet, name: str, folders: list) -> None:
    """A JPEG under 190 kB into each folder."""
    for folder in folders:
        quality = 86
        while True:
            sheet.save(folder / name, quality=quality)
            if (folder / name).stat().st_size < 190_000 or quality <= 50:
                break
            quality -= 6


def placed(args, i: int, scene: Scene, stored, clean: np.ndarray) -> dict:
    """The kinds of box at start ``i``, placed as blind_steer.py places them (seed 0): kind -> (box, why it does not count or '')."""
    from scan import other_box

    since, ref = 30, xy(clean[i])
    gone = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(ref[since:], axis=0), axis=1))])
    j = since + int(np.flatnonzero(gone >= float(args.lead))[0])
    way = ref[j] - ref[max(j - 5, since)]
    standard = Box(stored["centre"][i], stored["size"][i], float(stored["yaw"][i]))
    return {"standard": (standard, ""), "wardrobe": other_box(standard, scene, ref[since:], way, "0.6:1:2", 0.0, np.random.default_rng(104729 * 0 + i)),
            "scan look": (Box(standard.centre, standard.size, standard.yaw), ""), "beside the way": other_box(standard, scene, ref[since:], way, None, 1.0, np.random.default_rng(104729 * 0 + i))}


def sheet_starts(args, stored) -> list[int]:
    return args.which or [int(i) for i in np.flatnonzero(stored["valid"])[:: max(int(stored["valid"].sum()) // 5, 1)][:5]]


def picture_from_sheet(args) -> None:
    """Without the renderer: the views are the tiles of box-kind-sheet.jpg (the frame the box appears, where the walk with a box is still the walk without
    it), the walks are those that were run; a kind whose walk was not run is shown where it would stand. Also the sheet itself, small."""
    from PIL import Image

    starts = np.load(args.stored / "starts.npz")
    clean = np.load(args.stored / f"{BASE}.npz")["track"].astype(np.float64)
    stored = np.load(args.stored / f"{BASE}_box{args.lead}at30_boxes.npz", allow_pickle=True)
    runs = {(kind_of(f.stem)[0], kind_of(f.stem)[1]): f for _, f in runs_of(args)}
    whole = Image.open(args.out / "box-kind-sheet.jpg")
    which = sheet_starts(args, stored)
    folders = [args.out] + ([args.assets] if args.assets else [])
    scenes = {}
    kinds = ("standard", "wardrobe", "scan look", "beside the way")
    boxes = {i: placed(args, i, scenes.setdefault(str(starts["scene"][i]), Scene(str(starts["scene"][i]))), stored, clean) for i in which}
    start = args.start if args.start is not None else next(i for i in which if not any(why for _, why in boxes[i].values()))
    row, scene = which.index(start), scenes[str(starts["scene"][start])]
    for column, kind in enumerate(kinds, start=1):
        box, why = boxes[start][kind]
        view = whole.crop((448 * column, 448 * row, 448 * (column + 1), 448 * (row + 1)))
        ran = [np.load(runs[(kind, always)])["track"].astype(np.float64)[start] for always in (False, True) if (kind, always) in runs]
        names = ["without the box"] + [n for n, always in (("the box appears at 2 s", False), ("the box there from the start", True)) if (kind, always) in runs]
        above = from_above(scene, box, [xy(clean[start])] + [xy(t) for t in ran], tuple(names), xy(clean[start])[30], "" if ran else "the walk with this box was not run")
        both = Image.new("RGB", (896 + 8, 448), (255, 255, 255))
        both.paste(view, (0, 0))
        both.paste(above, (456, 0))
        save_small(both, f"box-kind-{kind.replace(' ', '-')}.jpg", folders)
        print(f"wrote box-kind-{kind.replace(' ', '-')}.jpg: start {start} ({scene.name}), the view at frame 30 from the sheet; walks drawn: {', '.join(names)}", flush=True)
    rows = [r for r, i in enumerate(which) if not any(why for _, why in boxes[i].values())][:3]
    small = Image.new("RGB", (5 * 224, len(rows) * 224))
    for n, r in enumerate(rows):
        small.paste(whole.crop((0, 448 * r, 2240, 448 * (r + 1))).resize((1120, 224), Image.LANCZOS), (0, 224 * n))
    save_small(small, "box-kind-kinds.jpg", folders)
    print(f"wrote box-kind-kinds.jpg: starts {[which[r] for r in rows]}; columns: no box, standard, wardrobe, scan look, beside the way")


def picture(args) -> None:
    from PIL import Image

    from scan import Scan

    starts = np.load(args.stored / "starts.npz")
    runs = {(kind_of(f.stem)[0], kind_of(f.stem)[1]): f for _, f in runs_of(args)}
    clean = np.load(args.stored / f"{BASE}.npz")["track"].astype(np.float64)
    kinds = [k for k in ("standard", "wardrobe", "scan look", "beside the way") if (k, False) in runs]
    count = {k: dict(boxes_of(runs[(k, False)])) for k in kinds}
    both = sorted(set.intersection(*[set(c) for c in count.values()]))
    stored = np.load(runs[("standard", False)].with_name(runs[("standard", False)].stem + "_boxes.npz"), allow_pickle=True)
    start = args.start if args.start is not None else min(both, key=lambda i: abs(stored["pixels"][i] / SIZE**2 - 0.07))  # the standard box takes about 7 % of the picture when it appears
    name = str(starts["scene"][start])
    scan = Scan(name)
    scene = scan.scene
    for kind in kinds:
        box = count[kind].get(start)
        if box is None:
            continue
        if kind == "scan look":
            scan.own_look(box)
        track = np.load(runs[(kind, False)])["track"].astype(np.float64)[start]
        always = np.load(runs[(kind, True)])["track"].astype(np.float64)[start] if (kind, True) in runs else None
        gap = box.gap(xy(track))
        close = np.flatnonzero(gap[30:] <= 1.0)
        frame = 30 + int(close[0]) if len(close) and kind != "beside the way" else 30
        scan.boxes = [box]
        view = Image.fromarray(scan(camera_of(track[frame], scene.floor), 10**6)).resize((448, 448), Image.LANCZOS)
        paths = [xy(clean[start]), xy(track)] + ([xy(always)] if always is not None else [])
        above = from_above(scene, box, paths, ("without the box", "the box appears at 2 s", "the box there from the start"), xy(track)[frame])
        sheet = Image.new("RGB", (896 + 8, 448), (255, 255, 255))
        sheet.paste(view, (0, 0))
        sheet.paste(above, (456, 0))
        slug = kind.replace(" ", "-")
        save_small(sheet, f"box-kind-{slug}.jpg", [args.out] + ([args.assets] if args.assets else []))
        print(f"wrote box-kind-{slug}.jpg: start {start} ({name}), the view at frame {frame} ({gap[frame]:.2f} m from the box), the box takes {box.pixels / SIZE**2:.1%} of it"
              + (f"; painted from the scan at {np.round(box.source, 2).tolist()}, misfit {box.misfit:.3f} m" if kind == "scan look" else ""), flush=True)
    scan.close()


def sheet(args) -> None:
    """Needs no run: at the frame the box appears in the walk without it, the view without a box and with each kind, placed as blind_steer.py places them."""
    from PIL import Image, ImageDraw

    from scan import Scan

    starts = np.load(args.stored / "starts.npz")
    clean = np.load(args.stored / f"{BASE}.npz")["track"].astype(np.float64)
    stored = np.load(args.stored / f"{BASE}_box{args.lead}at30_boxes.npz", allow_pickle=True)
    since = 30
    which = sheet_starts(args, stored)
    rows, scan = [], None
    for i in which:
        name = str(starts["scene"][i])
        if scan is None or scan.name != name:
            if scan:
                scan.close()
            scan = Scan(name)
        boxes = placed(args, i, scan.scene, stored, clean)
        standard, wardrobe, painted, (beside, why) = boxes["standard"][0], boxes["wardrobe"][0], boxes["scan look"][0], boxes["beside the way"]
        scan.own_look(painted)
        camera = camera_of(clean[i, since], scan.scene.floor)
        tiles = []
        for label, box in (("no box", None), ("standard", standard), ("wardrobe", wardrobe), ("scan look", painted), ("beside" + (": no place" if why else ""), None if why else beside)):
            scan.boxes = [box] if box is not None else []
            tile = Image.fromarray(scan(camera, 10**6)).resize((448, 448), Image.LANCZOS)
            draw = ImageDraw.Draw(tile)
            text = f"{i} {label}" + (f" {box.pixels / SIZE**2:.1%}" if box is not None else "") + (f" misfit {painted.misfit:.2f}" if box is painted else "")
            draw.rectangle([0, 0, 7 * len(text) + 8, 15], fill=(0, 0, 0))
            draw.text((4, 2), text, fill=(255, 255, 255))
            tiles.append(np.asarray(tile))
        rows.append(np.concatenate(tiles, axis=1))
        print(f"{i} {name}: painted from {np.round(painted.source, 2).tolist()}, misfit {painted.misfit:.3f} m; beside: {why or 'placed'}", flush=True)
    scan.close()
    Image.fromarray(np.concatenate(rows, axis=0)).save(args.out / "box-kind-sheet.jpg", quality=85)
    print(f"wrote {args.out / 'box-kind-sheet.jpg'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, required=True, help="the folder of the new runs")
    parser.add_argument("--stored", type=Path, default=L / "replica_env/runs/scan", help="the folder of the runs of 14 Dec: the standard box, the walk without a box, the changed views")
    parser.add_argument("--lead", default="1.5")
    parser.add_argument("--views", action="store_true")
    parser.add_argument("--picture", action="store_true")
    parser.add_argument("--sheet", action="store_true")
    parser.add_argument("--from-sheet", action="store_true", help="with --picture, CPU only: the views are tiles of box-kind-sheet.jpg, the walks those that were run")
    parser.add_argument("--which", type=int, nargs="+", default=None, help="with --sheet: these starts")
    parser.add_argument("--start", type=int, default=None, help="with --picture: this start")
    parser.add_argument("--assets", type=Path, default=None, help="with --picture: a second folder for the pictures")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.sheet:
        sheet(args)
    elif args.views:
        views(args)
    elif args.picture and args.from_sheet:
        picture_from_sheet(args)
    elif args.picture:
        picture(args)
    else:
        table(args)


if __name__ == "__main__":
    main()
