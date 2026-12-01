#!/usr/bin/env python3
"""Head paths one can judge by eye: per held-out moment one picture with the view, our plans, EgoPriMo's paths and where they all end.

    python -m gray.gallery --run <runs>/head-v5 --out <folder>

For some held-out moments that go 1 m or further and have a map, one picture each. ``--named`` of them are moments whose
sentence names an object the map has and where the person really walks up to it (starts 1.5 m or further away, ends within
1 m, as gray/score.py), so that one can see whether a path gets to its goal.

    view      the camera view at now with the sentence. Drawn into it, on the floor: our plans, EgoPriMo's paths and what the
              person did, as far as they are in front of the camera; and the top of the named object. Below it what the camera
              really showed 1 and 2.5 s later.
    ours      the home from above (gray/ground.py) with ``--draws`` generated paths for the recorded sentence, sampled as the
              planner is used (4 steps, half the starting noise). A path is green if it goes through nothing and red if it does
              (a point in a blocked cell while moving, as gray/score.py). The recorded path is dashed. Furniture of the
              annotated map (gray/layout.py) is outlined and labelled; the named object is blue.
    EgoPriMo  the same map with as many draws of the EgoPriMo reimplementation (--ego-run; the head joint of its body), given
              the frame at now and the sentence as in gray/versus_egoprimo.py. Dotted where a path goes through something.
              Left out when the run or STEER's code is not there.
    the end   what the camera really showed 5 s later, and the 2 m around where the person ended with the end of every path.

<out>/card-<n>.png and <out>/gallery.json (per moment: the sentence, how many paths are clear, the distance of each path's
end to the named object and to where the person ended).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import textwrap
from pathlib import Path

import numpy as np
import torch

from gray import frames
from gray.ground import Ground
from gray.head import NOW, load, sample
from gray.joint import to_device
from gray.layout import CELL, HEAD, Layout
from gray.moments import HISTORY, Moments, collate
from gray.navigate import AWAY, NEAR, targets
from gray.seen import VIEW, Seen
from gray.tracks import to_world

MOVING = 0.5  # metres per second, as gray/score.py
GREEN, RED, ORANGE, BLUE = "#0a8f0a", "#d03b3b", "#e07b00", "#1f6fd0"
SIDE = 448  # pixels of the camera view
CLOSE = 2.0  # metres around where the person ended, in the last panel


def through(ground: Ground, path: np.ndarray) -> bool:
    """Whether a path (75, 3) in the world goes through something: a point in a blocked cell while moving (points 0.2 s apart)."""
    points = path[::3]
    moving = np.linalg.norm(np.diff(points[:, :2], axis=0, prepend=points[:1, :2]), axis=1) / 0.2 > MOVING
    return bool((ground.flags(points)["blocked"] & moving).any())


def to_ground(position: np.ndarray, floor: float) -> np.ndarray:
    """World positions (..., 3), +z up -> the track's ground frame (x, height above ``floor``, z); the inverse of gray.tracks.to_world."""
    return np.stack([position[..., 0], position[..., 2] - floor, -position[..., 1]], axis=-1)


class Camera:
    """The pinhole view of gray/seen.py at one head pose (9,) of a track: where ground points lie in the picture."""

    def __init__(self, pose: np.ndarray) -> None:
        axes = frames.matrix(torch.from_numpy(pose[3:].astype(np.float64))).numpy()  # camera axes in columns
        self.centre, self.forward = pose[:3].astype(np.float64), axes[:, 2]
        # the picture is upright whichever way the sensor is mounted: its down is the sensor axis that points most downward
        self.down = min((axes[:, 0], -axes[:, 0], axes[:, 1], -axes[:, 1]), key=lambda axis: axis[1])
        self.right = np.cross(self.down, self.forward)
        self.focal = SIDE / 2 / math.tan(math.radians(VIEW) / 2)

    def pixels(self, points: np.ndarray) -> np.ndarray:
        """Ground points (N, 3) -> pixels (N, 2); NaN for points not in front of the camera."""
        offset = points - self.centre
        depth = offset @ self.forward
        depth = np.where(depth > 0.15, depth, np.nan)
        return (SIDE - 1) / 2 + self.focal * np.stack([offset @ self.right, offset @ self.down], axis=1) / depth[:, None]


def egoprimo(run: Path, batch: dict, listing: dict, cache: Path, draws: int, device: str, amp: bool) -> np.ndarray | None:
    """Head-joint paths (draws, B, 75, 3) of the EgoPriMo reimplementation in each track's ground frame, given the frame at now and the sentence.

    As gray/versus_egoprimo.py. None when the run or STEER's code is not there.
    """
    try:
        from gray.chain import Decoder
        from gray.pinhole import STEER

        sys.path.insert(0, str(STEER))
        from egoprimo import train as ego
        from egoprimo.model import EgoMotionDiT, ModelConfig

        config = json.loads((run / "config.json").read_text())
        model = EgoMotionDiT(ModelConfig(**config["model"])).to(device)
        model.load_state_dict(torch.load(run / ("best.pt" if (run / "best.pt").exists() else "last.pt"), map_location=device, weights_only=True)["model"])
        model.eval()
        decoder = Decoder(device)
    except (ImportError, FileNotFoundError) as error:
        print(f"no EgoPriMo panel: {type(error).__name__}: {error}", flush=True)
        return None
    size = batch["pose"].shape[0]
    image, sentence = torch.zeros(size, ego.TOKENS, 384), torch.zeros(size, 768)
    for b, row in enumerate(batch["row"].tolist()):
        name = str(listing["sequence"][row])
        image[b, 0] = torch.from_numpy(np.array(np.load(cache / name / "dino.npy", mmap_mode="r")[int(batch["now"][b])], dtype=np.float32))
        sentence[b] = torch.from_numpy(np.array(np.load(cache / name / "text_sentence.npy", mmap_mode="r")[int(listing["sentence"][row])], dtype=np.float32))
    given = {"motion": torch.zeros(size, ego.TOKENS, 36), "image": image, "head": torch.zeros(size, ego.TOKENS, 9), "has_text": torch.ones(size, dtype=torch.bool),
             "text": batch["text"][:, : ego.MAX_TEXT].cpu(), "sentence": sentence, "text_valid": batch["text_valid"][:, : ego.MAX_TEXT].cpu(),
             "length": torch.full((size,), ego.TOKENS), "image_ok": torch.ones(size, dtype=torch.bool), "head_ok": torch.ones(size, dtype=torch.bool)}  # a whole Nymeria window
    given = ego.to_device(given, device)
    here = batch["pose"][:, NOW].double().cpu().numpy()
    yaw = frames.heading(batch["pose"][:, NOW, 3:]).double().cpu().numpy()
    cosine, sine = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    paths = []
    for k in range(draws):
        with torch.no_grad():
            out = ego.sample(model, given, torch.ones(size, dtype=torch.long, device=device), 50, seed=1000 + k, amp=amp)
        body = torch.cat([out[..., :32] * config["latent_sigma"] + config["latent_mean"], out[..., 32:]], dim=-1)[:, 1:76]  # token 0 is the frame at now
        p = decoder.joints(body.float())[:, :, 15].double().cpu().numpy()  # the head joint, in the frame anchored at now
        paths.append(np.stack([cosine * p[..., 0] - sine * p[..., 2] + here[:, None, 0], p[..., 1], sine * p[..., 0] + cosine * p[..., 2] + here[:, None, 2]], axis=-1))
    return np.stack(paths)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ego-run", type=Path, default=Path("/ptmp/enazaren/nymeria/ego_runs/egoprimo/all-medium-v1"))
    parser.add_argument("--ground", type=Path, default=Path("/ptmp/enazaren/gray/ground"))
    parser.add_argument("--maps", type=Path, default=Path("/ptmp/enazaren/gray/layout"))
    parser.add_argument("--videos", type=Path, default=Path("/ptmp/enazaren/nymeria/sequences"))
    parser.add_argument("--data", type=Path, default=None, help="a folder with cache/, tracks/, pinhole/, grids/, moments/, ground/, layout/, videos/ and lens.json: "
                        "use it in place of the cluster's paths (a workstation copy of some held-out recordings); only recordings that are there are used")
    parser.add_argument("--moments", type=int, default=12)
    parser.add_argument("--named", type=int, default=8, help="how many of them name an object the map has that the person walks up to")
    parser.add_argument("--draws", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if getattr(torch.version, "hip", None):
        torch.backends.cuda.preferred_blas_library("cublas")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = device == "cuda"
    model, mean, std, config = load(args.run, device)
    cache, tracks, images, grids, moments = Path(config["cache"]), Path(config["tracks"]), Path(config["images"]), Path(config["patches"]), Path(config["moments"])
    lens = None
    if args.data is not None:
        root = args.data.expanduser()
        cache, tracks, images, grids, moments = root / "cache", root / "tracks", root / "pinhole", root / "grids", root / "moments" / "moments.npz"
        args.ground, args.maps, args.videos, lens = root / "ground", root / "layout", root / "videos", root / "lens.json"
    listing = dict(np.load(moments))
    usable = listing["has_map"] & listing["going"]
    if args.data is not None:
        there = {n for n in set(listing["sequence"].tolist()) if (grids / n / "patches.npy").exists() and (images / n / "dino.npy").exists()
                 and (tracks / f"{n}.npz").exists() and (cache / n / "text_tokens.npy").exists() and (args.videos / n / "preview_rgb.mp4").exists()}
        usable &= np.isin(listing["sequence"], sorted(there))
    data = Moments(moments, tracks, images, cache, held=True, patches=grids, only=usable)
    location = {m["sequence_id"]: m["location"] for m in json.loads((cache / "index.json").read_text())["sequences"]}
    opened: dict[tuple[str, str], object] = {}

    def recording(name: str) -> tuple[list, dict, Layout | None]:
        """The sentences, the track and the annotated map (None if there is none) of one recording."""
        if name not in opened:
            layout = Layout(args.maps / f"{name}.npz") if (args.maps / f"{name}.npz").exists() else None
            opened[name] = (json.loads((cache / name / "sentences.json").read_text()), dict(np.load(tracks / f"{name}.npz")), layout)
        return opened[name]

    def goal(row: int) -> tuple[np.ndarray, np.ndarray, str] | None:
        """World positions (N, 2) and top heights (N,) of the cells of the objects the sentence of a moment names, and what the map calls them; None if it has none."""
        name, now = str(listing["sequence"][row]), int(listing["now"][row])
        sentences, track, layout = recording(name)
        if layout is None:
            return None
        d = layout.data
        window = int(np.abs(d["floor_z"] - track["floor"][now]).argmin())  # a cached window on the same storey, as gray/score.py
        cells = targets(layout, window, sentences[int(listing["sentence"][row])]["text"])
        if cells is None:
            return None
        at = np.floor((cells - d["origin"]) / CELL).astype(int)
        numbers = d["furniture"][int(d["level"][window])][at[:, 1], at[:, 0]] - 1
        return cells, d["furniture_high"][numbers], " / ".join(sorted({str(c).lower() for c in d["furniture_category"][numbers]}))

    # moments whose named object the person really walks up to, then others
    rng = np.random.default_rng(args.seed)
    aimed, plain, looked = [], [], 0
    for i in rng.permutation(len(data)):
        row = int(data.rows[i])
        if len(aimed) >= args.named and len(plain) >= args.moments - args.named:
            break
        if listing["destination"][row] != "" and len(aimed) < args.named and looked < 5000:
            looked += 1
            found = goal(row)
            if found is not None:
                track, now = recording(str(listing["sequence"][row]))[1], int(listing["now"][row])
                gap = [float(np.linalg.norm(found[0] - to_world(track["pose"][f, :3], track["floor"][f])[:2], axis=1).min()) for f in (now, now + 75)]
                if gap[0] >= AWAY and gap[1] <= NEAR:
                    aimed.append(int(i))
                    continue
        if len(plain) < args.moments - args.named:
            plain.append(int(i))
    picked = aimed + plain + [int(i) for i in rng.permutation(len(data)) if i not in aimed and i not in plain][: args.moments - len(aimed) - len(plain)]
    print(f"{len(aimed)} moments with a named object the person walks up to ({looked:,d} sentences with a destination looked at), {len(picked) - len(aimed)} others", flush=True)
    batch = to_device(collate([data[i] for i in picked]), device)
    size = len(picked)
    generator = torch.Generator(device=device)
    plans = []
    for k in range(args.draws):
        generator.manual_seed(1000 + k)
        plans.append(sample(model, batch, mean, std, 4, generator, amp, temperature=0.5))
    plans = torch.stack(plans).double().cpu().numpy()  # (K, B, 75, 3) ground frame
    theirs = egoprimo(args.ego_run, batch, listing, cache, args.draws, device, amp)
    pose = batch["pose"].double().cpu().numpy()
    seen = Seen(args.videos, lens)
    args.out.mkdir(parents=True, exist_ok=True)
    report = []
    length = lambda path: float(np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1).sum())  # noqa: E731

    for b in range(size):
        row = int(batch["row"][b])
        name, now = str(listing["sequence"][row]), int(batch["now"][b])
        sentences, track, layout = recording(name)
        sentence, floor = sentences[int(listing["sentence"][row])]["text"], track["floor"]
        ground = Ground(args.ground / f"{location[name]}.npz")
        d = ground.data
        past = to_world(pose[b, :HISTORY, :3], floor[now - HISTORY + 1 : now + 1])
        future = to_world(pose[b, HISTORY:, :3], floor[now + 1 : now + 1 + pose.shape[1] - HISTORY])
        here, end = past[-1], future[-1]
        mine = [to_world(p, floor[now]) for p in plans[:, b]]
        other = [to_world(p, floor[now]) for p in theirs[:, b]] if theirs is not None else []
        level = int(np.abs(here[2] - HEAD - d["levels"]).argmin())
        image = np.full((*d["free"].shape[1:], 3), 255, dtype=np.uint8)
        image[d["free"][level]] = (206, 236, 206)
        image[d["steady"][level]] = (232, 150, 140)
        image[d["wall"][level]] = (20, 20, 20)
        extent = (d["origin"][0], d["origin"][0] + image.shape[1] * CELL, d["origin"][1], d["origin"][1] + image.shape[0] * CELL)
        everything = np.concatenate([future[:, :2], *[p[:, :2] for p in mine + other]])
        half = max(2.5, float(np.abs(everything - here[:2]).max()) + 0.6)
        found = goal(row)
        cells = found[0] if found is not None else None
        named = found[2] if found is not None else ""
        pieces = None  # the furniture of the annotated map on this storey
        if layout is not None:
            m = layout.data
            pieces = m["furniture"][int(m["level"][int(np.abs(m["floor_z"] - floor[now]).argmin())])]
        yaw = float(frames.heading(batch["pose"][b : b + 1, NOW, 3:]))
        angle = math.degrees(math.atan2(-math.cos(yaw), -math.sin(yaw))) - 90
        hits, other_hits = [through(ground, p) for p in mine], [through(ground, p) for p in other]
        to_goal = lambda paths: [float(np.linalg.norm(cells - p[-1, :2], axis=1).min()) for p in paths] if cells is not None else None  # noqa: E731
        ends, other_ends = to_goal(mine), to_goal(other)

        def room(axis, title, centre=here[:2], reach=half, labels=6.5):
            axis.imshow(image, origin="lower", extent=extent, interpolation="nearest")
            if pieces is not None:
                m = layout.data
                x, y = m["origin"][0] + (np.arange(pieces.shape[1]) + 0.5) * CELL, m["origin"][1] + (np.arange(pieces.shape[0]) + 0.5) * CELL
                axis.contour(x, y, pieces > 0, levels=[0.5], colors="0.3", linewidths=0.5)
                inside = (np.abs(x - centre[0]) < reach)[None] & (np.abs(y - centre[1]) < reach)[:, None]
                for number in np.unique(pieces[inside & (pieces > 0)]):
                    rows_, cols = np.nonzero((pieces == number) & inside)
                    if len(rows_) < 12 or str(m["furniture_category"][number - 1]).lower() == "anything":
                        continue
                    axis.text(x[cols].mean(), y[rows_].mean(), str(m["furniture_category"][number - 1]).lower(), fontsize=labels, color="0.15", ha="center", va="center", clip_on=True)
            if cells is not None:
                axis.scatter(cells[:, 0], cells[:, 1], s=4, color=BLUE, alpha=0.35, linewidths=0)
            axis.plot(past[:, 0], past[:, 1], color="0.5", linewidth=2)
            axis.scatter(here[0], here[1], marker=(3, 0, angle), s=230, color="black", edgecolor="white", zorder=6)
            axis.set(xlim=(centre[0] - reach, centre[0] + reach), ylim=(centre[1] - reach, centre[1] + reach), xticks=[], yticks=[])
            axis.set_aspect("equal")
            axis.set_title(title, fontsize=11, loc="left")

        def line(axis, path, **style):
            axis.plot(np.append(here[0], path[:, 0]), np.append(here[1], path[:, 1]), **style)
            axis.scatter(path[-1, 0], path[-1, 1], color=style.get("color"), s=22, zorder=5)

        def reached(distances):
            return f"; {sum(e <= NEAR for e in distances)} end within {NEAR:g} m of the {named}" if distances is not None else ""

        figure = plt.figure(figsize=(25, 7.6))
        grid = figure.add_gridspec(4, 19, hspace=0.35, wspace=0.6)

        # the camera view at now, with the paths on the floor and the top of the named object
        view = figure.add_subplot(grid[:3, 0:5])
        try:
            view.imshow(seen.view(name, now, SIDE))
            camera = Camera(pose[b, NOW])
            if found is not None:
                top = camera.pixels(to_ground(np.concatenate([cells, found[1][:, None]], axis=1), floor[now]))
                view.scatter(top[:, 0], top[:, 1], s=7, color=BLUE, alpha=0.45, linewidths=0)

            def trail(path, **style):
                on_floor = to_ground(path, floor[now]) * np.array([1.0, 0.0, 1.0])
                view.plot(*camera.pixels(on_floor).T, **style)

            for path, hit in zip(other, other_hits):
                trail(path, color=ORANGE, linewidth=1.6, alpha=0.9, linestyle=":" if hit else "-")
            for path, hit in zip(mine, hits):
                trail(path, color=RED if hit else GREEN, linewidth=1.8, alpha=0.9)
            trail(future, color="white", linewidth=3.2)
            trail(future, color="black", linewidth=1.8, linestyle="--")
            view.set(xlim=(0, SIDE - 1), ylim=(SIDE - 1, 0))
        except Exception as error:  # noqa: BLE001
            view.text(0.1, 0.5, f"no frame: {type(error).__name__}")
        view.axis("off")
        view.set_title("camera view now, the paths drawn on the floor" + (f"; blue: the {named}" if named else ""), fontsize=11, loc="left")
        later = figure.add_subplot(grid[3, 0:5])
        try:
            later.imshow(np.concatenate([seen.view(name, now + ahead, 224) for ahead in (15, 37)], axis=1))
        except Exception:  # noqa: BLE001
            pass
        later.axis("off")
        later.set_title("what the camera really showed 1 and 2.5 s later", fontsize=9, loc="left")

        # our plans
        clear = sum(not h for h in hits)
        ours_axis = figure.add_subplot(grid[:, 5:10])
        room(ours_axis, f"ours: {clear} of {len(hits)} go through nothing{reached(ends)}")
        for path, hit in zip(mine, hits):
            line(ours_axis, path, color=RED if hit else GREEN, linewidth=2.2, alpha=0.9)
        line(ours_axis, future, color="black", linewidth=2.2, linestyle="--")
        ours_axis.plot([], [], color=GREEN, linewidth=2.2, label="plan, clear")
        ours_axis.plot([], [], color=RED, linewidth=2.2, label="plan, goes through something")
        ours_axis.plot([], [], color="black", linewidth=2.2, linestyle="--", label="what the person did")
        if cells is not None:
            ours_axis.scatter([], [], s=30, color=BLUE, alpha=0.5, label=f"named: {named}")
        ours_axis.legend(fontsize=9, loc="upper right", framealpha=0.9)

        # EgoPriMo's paths
        ego_axis = figure.add_subplot(grid[:, 10:15])
        if other:
            room(ego_axis, f"EgoPriMo (reimplemented): {sum(not h for h in other_hits)} of {len(other)} go through nothing{reached(other_ends)}")
            for path, hit in zip(other, other_hits):
                line(ego_axis, path, color=ORANGE, linewidth=2.2, alpha=0.9, linestyle=":" if hit else "-")
            line(ego_axis, future, color="black", linewidth=2.2, linestyle="--")
            ego_axis.plot([], [], color=ORANGE, linewidth=2.2, label="its head, clear")
            ego_axis.plot([], [], color=ORANGE, linewidth=2.2, linestyle=":", label="its head, goes through something")
            ego_axis.plot([], [], color="black", linewidth=2.2, linestyle="--", label="what the person did")
            ego_axis.legend(fontsize=9, loc="upper right", framealpha=0.9)
        else:
            ego_axis.axis("off")
            ego_axis.text(0.5, 0.5, "EgoPriMo's paths: not available here", ha="center", va="center", fontsize=11, color="0.4")

        # the end: what the camera showed, and where every path ends
        last = figure.add_subplot(grid[:2, 15:19])
        try:
            last.imshow(seen.view(name, now + 75, SIDE))
        except Exception:  # noqa: BLE001
            pass
        last.axis("off")
        last.set_title("what the camera really showed at the end (5 s)", fontsize=11, loc="left")
        close = figure.add_subplot(grid[2:, 15:19])
        room(close, f"where the paths end ({CLOSE:g} m around the person's end)", centre=end[:2], reach=CLOSE, labels=8)
        close.plot(future[:, 0], future[:, 1], color="black", linewidth=1.5, linestyle="--")
        close.add_patch(plt.Circle(end[:2], NEAR, fill=False, color="black", linewidth=0.8, linestyle=":"))
        outside = 0
        for paths, marks, colour, marker in ((other, other_hits, ORANGE, "D"), (mine, hits, None, "o")):
            for path, hit in zip(paths, marks):
                outside += bool(np.abs(path[-1, :2] - end[:2]).max() > CLOSE)
                close.scatter(path[-1, 0], path[-1, 1], s=46, marker=marker, color=colour or (RED if hit else GREEN), edgecolor="white", linewidths=0.6, zorder=5)
        close.scatter(end[0], end[1], s=170, marker="*", color="black", edgecolor="white", zorder=6)
        close.set_xlabel(f"star: the person; circles: ours; diamonds: EgoPriMo; dotted: {NEAR:g} m" + (f"; {outside} ends outside" if outside else ""), fontsize=8)

        figure.suptitle("\n".join(textwrap.wrap(f"\"{sentence}\"", 160)[:2]), fontsize=15, x=0.125, ha="left", y=0.99)
        figure.savefig(args.out / f"card-{b:02d}.png", dpi=70, bbox_inches="tight", facecolor="white")
        plt.close(figure)
        apart = lambda paths: [float(np.linalg.norm(p[-1, :2] - end[:2])) for p in paths]  # noqa: E731
        report.append({"card": f"card-{b:02d}.png", "sequence": name, "location": location[name], "sentence": sentence, "named": named, "draws": len(hits),
                       "clear": clear, "end_to_named_m": ends, "end_to_recorded_end_m": apart(mine), "travel_m": [length(p) for p in mine],
                       "egoprimo_clear": sum(not h for h in other_hits) if other else None, "egoprimo_end_to_named_m": other_ends,
                       "egoprimo_end_to_recorded_end_m": apart(other) if other else None, "egoprimo_travel_m": [length(p) for p in other] if other else None,
                       "recorded_through": through(ground, future), "recorded_end_to_named_m": to_goal([future]), "recorded_travel_m": length(future)})
        print(f"{b}: {location[name]} ours {clear}/{len(hits)} clear" + (f", EgoPriMo {sum(not h for h in other_hits)}/{len(other)}" if other else "") + reached(ends)
              + f"; \"{sentence[:60]}\"", flush=True)
    (args.out / "gallery.json").write_text(json.dumps(report, indent=1))
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
