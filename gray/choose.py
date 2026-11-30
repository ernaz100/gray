#!/usr/bin/env python3
"""Can the comparator choose among drawn head paths, as a world model does in a planner?

    python -m gray.choose --head <runs>/head-v5 --token <runs>/compare-v2 --grid <runs>/compare-v3

Navigation World Models (Bar et al., arXiv 2412.03572) proposes several paths, lets a world model imagine what the camera
would show along each, and keeps the best. Here the head-path model (gray/head.py) draws 8 paths per held-out moment at
the planner's setting, the comparators (gray/compare.py) imagine the views along each, and one draw is kept. Nothing is
trained. Among 8 draws one nearly always goes through nothing (gray/score.py); the question is whether it can be picked
without the truth. There is no goal image as in NWM, so a draw is rated by (lower is better):

    sure, token     how uncertain the comparator of the class token is about the views along the path: the log of its
                    predicted variance, averaged over the 75 frames and the 384 values. A path into a wall is one it
                    has never seen walked
    sure, grid      the same for the comparator of the image grid (15 frames, 49 cells, 64 components)
    free, now       how far the path leaves the free distances the head-path model predicts at now (as gray/score.py)
    free, imagined  the same, but the free distances are estimated again after 1, 2, 3 and 4 s from the imagined views
                    (the predicted class tokens as the past frames, the predicted grid as the image at that time) and the
                    poses of the path; each estimate judges the second of path that follows it
    short           the draw that gets least far: a control, since both uncertainty and collisions grow with the distance

Each is also applied only among the draws that get 1 m or further, where there is one, so that a rule cannot win by
choosing to stay. Reported for the chosen draw: goes through something (gray/score.py), gets 1 m or further, how far it
gets, and where the sentence names an object whether it ends within 1 m of it. Also how well each rating tells a draw
that goes through something from one that does not: over all draws, and between two draws of the same moment.

Writes <out>/choose.json and, per moment and draw, <out>/choose.npz.
"""

from __future__ import annotations

import argparse
import json
import resource
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from gray import compare, frames
from gray.ground import Ground
from gray.head import NOW, anchored, free_guess, load, sample
from gray.joint import to_device
from gray.layout import Layout
from gray.moments import FUTURE, HISTORY, Moments, collate
from gray.navigate import AWAY, GOES, NEAR, targets
from gray.probe import area
from gray.tracks import to_world

MOVING = 0.5  # metres per second, as gray/score.py
AGAIN = (15, 30, 45, 60)  # frames after now at which the free distances are estimated again from the imagined views
RATINGS = ("sure, token", "sure, grid", "free, now", "free, imagined", "short")


@torch.no_grad()
def imagine(model: compare.Comparator, scale: dict, batch: dict, poses: torch.Tensor, amp: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """What the comparator expects along ``poses`` (B, 105, 9; anchored at now, metres): its prediction and the log of its variance."""
    seen = torch.ones(poses.shape[0], HISTORY, dtype=torch.bool, device=poses.device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        mean, spread = model((poses - scale["pose_mean"]) / scale["pose_std"], (batch["image"] - scale["image_mean"]) / scale["image_std"], seen,
                             batch["text"], batch["text_valid"], batch["patches"])
    return mean.float(), spread.float()


def outside(poses: torch.Tensor, at: int, guess: torch.Tensor, first: int, last: int) -> torch.Tensor:
    """How far the path leaves the free distances ``guess`` (B, 32) estimated at index ``at`` of ``poses`` (B, 105, 9): metres summed
    over every third frame from ``first`` to ``last`` frames after now (the points gray/score.py checks)."""
    index = torch.arange(first, last, 3, device=poses.device) + NOW  # frame f after now is at NOW + f
    step = poses[:, index, :3] - poses[:, at : at + 1, :3]
    yaw = frames.heading(poses[:, at, 3:])[:, None]
    forward = -torch.sin(yaw) * step[..., 0] + torch.cos(yaw) * step[..., 2]
    left = torch.cos(yaw) * step[..., 0] + torch.sin(yaw) * step[..., 2]
    ray = torch.round(torch.atan2(left, forward) / (2 * torch.pi / 16)).long() % 16
    return (torch.hypot(forward, left) - guess[:, :16].gather(1, ray)).clamp_min(0).sum(1)


def pairs(score: np.ndarray, hit: np.ndarray) -> tuple[float, int]:
    """Among the draws of one moment: in how many pairs of a clear and a colliding draw the clear one is rated better (ties half), and the pairs."""
    clear, bad = score[~hit], score[hit]
    if len(clear) == 0 or len(bad) == 0:
        return 0.0, 0
    return float((clear[:, None] < bad[None]).sum() + 0.5 * (clear[:, None] == bad[None]).sum()), len(clear) * len(bad)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--head", type=Path, required=True)
    parser.add_argument("--token", type=Path, required=True, help="a comparator of the class token (gray/compare.py)")
    parser.add_argument("--grid", type=Path, required=True, help="a comparator of the image grid (gray/compare.py --target grid)")
    parser.add_argument("--out", type=Path, default=Path("/ptmp/enazaren/gray/runs/choose"))
    parser.add_argument("--maps", type=Path, default=Path("/ptmp/enazaren/gray/layout"))
    parser.add_argument("--ground", type=Path, default=Path("/ptmp/enazaren/gray/ground"))
    parser.add_argument("--moments", type=int, default=3000)
    parser.add_argument("--draws", type=int, default=8)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    if torch.version.hip:
        torch.backends.cuda.preferred_blas_library("cublas")
    hard = resource.getrlimit(resource.RLIMIT_NOFILE)[1]
    resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = device == "cuda"
    model, mean, std, config = load(args.head, device)
    token, token_scale, _ = compare.load(args.token, device)
    grid, grid_scale, _ = compare.load(args.grid, device)
    if token.grid or not grid.grid:
        raise SystemExit("--token must be a comparator of the class token and --grid one of the image grid")
    cache = Path(config["cache"])
    listing = dict(np.load(config["moments"]))
    data = Moments(Path(config["moments"]), Path(config["tracks"]), Path(config["images"]), cache, held=True, patches=Path(config["patches"]), only=listing["has_map"])
    picked = np.random.default_rng(0).permutation(len(data))[: args.moments]  # the moments of gray/score.py
    loader = DataLoader(Subset(data, picked.tolist()), batch_size=args.batch_size, num_workers=args.workers, collate_fn=collate)
    print(f"{len(picked):,d} held-out moments with a room map, {args.draws} draws each, {args.steps} sampling step(s), noise times {args.temperature:g}", flush=True)

    layouts: dict[str, Layout] = {}
    grounds: dict[str, Ground] = {}
    floors: dict[str, np.ndarray] = {}
    spoken: dict[str, list[str]] = {}
    location = {m["sequence_id"]: m["location"] for m in json.loads((cache / "index.json").read_text())["sequences"]}

    def sentence_of(row: int) -> str:
        name = str(listing["sequence"][row])
        if name not in spoken:
            spoken[name] = [s["text"] for s in json.loads((cache / name / "sentences.json").read_text())]
        return spoken[name][int(listing["sentence"][row])]

    def blocked(ground: Ground, world: np.ndarray) -> bool:
        """Moves through a blocked cell (gray/score.py); ``world``: points 0.2 s apart."""
        moving = np.linalg.norm(np.diff(world[:, :2], axis=0, prepend=world[:1, :2]), axis=1) / 0.2 > MOVING
        return bool((ground.flags(world)["blocked"] & moving).any())

    generator = torch.Generator(device=device)
    columns = {key: [] for key in ("row", "going", "hit", "reach", "recorded_hit", "gap", "gap_start", "gap_recorded", "recorded_sure_token", "recorded_sure_grid") + RATINGS}
    done = 0
    for batch in loader:
        batch = to_device(batch, device)
        size = batch["pose"].shape[0]
        past = anchored(batch)  # (B, 105, 9); the frames after now are the recorded ones
        guess = free_guess(model, batch, mean, std, amp)  # (B, 32)
        here = batch["pose"][:, NOW]
        yaw = frames.heading(here[:, 3:])
        c, s = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
        rating = {key: [] for key in RATINGS}
        drawn = []
        for draw in range(args.draws):
            generator.manual_seed(1000 + draw)  # the draws of gray/score.py
            future = sample(model, batch, mean, std, args.steps, generator, amp, temperature=args.temperature, poses=True)  # (B, 75, 9) anchored at now
            poses = torch.cat([past[:, :HISTORY], future], dim=1)
            views, spread = imagine(token, token_scale, batch, poses, amp)  # (B, 75, 384)
            cells, cell_spread = imagine(grid, grid_scale, batch, poses, amp)  # (B, 15, 49, 64)
            rating["sure, token"].append(spread.mean((1, 2)))
            rating["sure, grid"].append(cell_spread.mean((1, 2, 3)))
            rating["free, now"].append(outside(poses, NOW, guess, 1, FUTURE + 1))
            # the free distances again at later times, from what the comparators expect the camera to show by then
            images = torch.cat([batch["image"], views * token_scale["image_std"] + token_scale["image_mean"]], dim=1)  # (B, 105, 384)
            total = outside(poses, NOW, guess, 1, AGAIN[0] + 1)
            for number, later in enumerate(AGAIN):
                window = poses[:, later : later + HISTORY]
                picture = (cells[:, later // compare.EVERY - 1] * grid_scale["cell_std"]) @ grid_scale["cell_basis"].T + grid_scale["cell_mean"]
                then = {"pose": torch.cat([window, window[:, -1:].expand(-1, FUTURE, -1)], dim=1), "image": images[:, later : later + HISTORY],
                        "text": batch["text"], "text_valid": batch["text_valid"], "patches": picture}
                until = AGAIN[number + 1] if number + 1 < len(AGAIN) else FUTURE
                total = total + outside(poses, NOW + later, free_guess(model, then, mean, std, amp), later + 1, until + 1)
            rating["free, imagined"].append(total)
            drawn.append(torch.stack([c * future[..., 0] - s * future[..., 2] + here[:, None, 0], future[..., 1], s * future[..., 0] + c * future[..., 2] + here[:, None, 2]], dim=-1))
        recorded = {"recorded_sure_token": imagine(token, token_scale, batch, past, amp)[1].mean((1, 2)), "recorded_sure_grid": imagine(grid, grid_scale, batch, past, amp)[1].mean((1, 2, 3))}
        drawn = torch.stack(drawn, dim=1).double().cpu().numpy()  # (B, K, 75, 3) ground frame
        pose = batch["pose"].double().cpu().numpy()
        for b in range(size):
            row = int(batch["row"][b])
            name, now = str(listing["sequence"][row]), int(batch["now"][b])
            if name not in layouts:
                layouts[name] = Layout(args.maps / f"{name}.npz")
                floors[name] = np.load(Path(config["tracks"]) / f"{name}.npz")["floor"]
            if location[name] not in grounds:
                grounds[location[name]] = Ground(args.ground / f"{location[name]}.npz")
            layout, floor, ground = layouts[name], floors[name], grounds[location[name]]
            start = to_world(pose[b, NOW, :3], floor[now])
            truth = to_world(pose[b, HISTORY:, :3], floor[now + 1 : now + 1 + FUTURE])
            world = to_world(drawn[b], floor[now])  # (K, 75, 3)
            reach = np.hypot(world[..., 0] - start[0], world[..., 1] - start[1]).max(1)
            columns["row"].append(row)
            columns["going"].append(bool(listing["going"][row]))
            columns["hit"].append([blocked(ground, path[::3]) for path in world])
            columns["reach"].append(reach)
            columns["recorded_hit"].append(blocked(ground, truth[::3]))
            window = int(np.abs(layout.data["floor_z"] - floor[now]).argmin())
            named = targets(layout, window, sentence_of(row))
            gap = lambda point: float(np.linalg.norm(named - point[:2], axis=1).min())  # noqa: E731
            columns["gap"].append([gap(path[-1]) for path in world] if named is not None else [np.nan] * args.draws)
            columns["gap_start"].append(gap(start) if named is not None else np.nan)
            columns["gap_recorded"].append(gap(truth[-1]) if named is not None else np.nan)
        for key in RATINGS[:-1]:
            columns[key].append(torch.stack(rating[key], dim=1).double().cpu().numpy())
        for key, value in recorded.items():
            columns[key].append(value.double().cpu().numpy())
        done += size
        print(f"  {done:,d} moments", flush=True)

    a = {key: np.concatenate(value) if key in RATINGS[:-1] or key.startswith("recorded_sure") else np.array(value) for key, value in columns.items() if key != "short"}
    a["short"] = a["reach"]
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(args.out / "choose.npz", **{key.replace(", ", "_"): value for key, value in a.items()})

    result = {"moments": len(a["row"]), "draws": args.draws, "steps": args.steps, "temperature": args.temperature,
              "head": str(args.head), "token": str(args.token), "grid": str(args.grid)}
    far = a["reach"] >= GOES  # (N, K)
    aimed = np.isfinite(a["gap_start"]) & (a["gap_recorded"] <= NEAR) & (a["gap_start"] >= AWAY)
    for title, part in (("moments that go 1 m or further", a["going"]), ("all moments", np.ones_like(a["going"]))):
        hit, reach, gap = a["hit"][part], a["reach"][part], a["gap"][part]
        rows = np.arange(part.sum())
        table = {"any draw": {"blocked": float(hit.mean()), "goes": float(far[part].mean()), "reach_m": float(reach.mean()), "named": float((gap[aimed[part]] <= NEAR).mean())},
                 "best of the draws (needs the truth)": {"blocked": float(hit.min(1).mean())},
                 "recorded": {"blocked": float(a["recorded_hit"][part].mean())}}
        for key in RATINGS:
            for among in (False, True):
                score = a[key][part].copy()
                if among:  # only draws that get 1 m or further, where there is one
                    score[~far[part] & far[part].any(1, keepdims=True)] = np.inf
                pick = score.argmin(1)
                table[key + (", among the draws that go" if among else "")] = {
                    "blocked": float(hit[rows, pick].mean()), "goes": float(far[part][rows, pick].mean()), "reach_m": float(reach[rows, pick].mean()),
                    "named": float((gap[rows, pick][aimed[part]] <= NEAR).mean())}
        print(f"\n{title} ({int(part.sum()):,d}; {int(aimed[part].sum())} name an object the person reaches)\n"
              f"  {'how the draw is chosen':52s} goes through something   gets 1 m or further   gets, m   ends at the named object")
        for label, v in table.items():
            print(f"  {label:52s} {v['blocked']:21.1%}" + (f" {v['goes']:21.1%} {v['reach_m']:9.2f} {v['named']:25.1%}" if "goes" in v else ""))
        tells = {}
        for key in RATINGS:
            score = a[key][part]
            won, count = map(sum, zip(*(pairs(score[i], hit[i]) for i in rows)))
            moving = far[part]
            tells[key] = {"all draws": area(score.ravel(), hit.ravel()), "draws that go": area(score[moving], hit[moving]),
                          "same moment": won / max(count, 1), "pairs": int(count)}
        print("  does a worse rating go with going through something? (0.5: no, 1: always)   all draws   draws that go   two draws of the same moment")
        for key, v in tells.items():
            print(f"  {key:76s} {v['all draws']:9.2f} {v['draws that go']:15.2f} {v['same moment']:30.2f}")
        result[title] = {"choice": table, "tells": tells}
    going = a["going"]
    sure = {key: {"recorded": float(a["recorded_sure_" + key][going].mean()), "drawn, clear": float(a["sure, " + key][going][~a["hit"][going]].mean()),
                  "drawn, goes through something": float(a["sure, " + key][going][a["hit"][going]].mean())} for key in ("token", "grid")}
    print("\nmean log variance along the path, moments that go: " + "; ".join(f"{key}: " + ", ".join(f"{k} {v:.3f}" for k, v in value.items()) for key, value in sure.items()))
    result["log variance"] = sure
    (args.out / "choose.json").write_text(json.dumps(result, indent=1))
    print(f"\nwrote {args.out / 'choose.json'}", flush=True)


if __name__ == "__main__":
    main()
