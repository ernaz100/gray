"""A plan critic for steerv2: a small head on the frozen model that reads a finished head path and says how much of it lies
where a head cannot be, and how much nearer to the named object it gets (torch env; step 1 of the reward design, DESIGN.md).

    env/bin/python critic.py starts  --out runs/critic                    # starts in the Replica scenes that are not test apartments
    env/bin/python critic.py collect --out runs/critic --minutes 17       # walks there: 8 plans drawn each second, each labelled on the map
    env/bin/python critic.py nymeria --out runs/critic --moments 4000     # held-out Nymeria moments with a ground map: 8 plans each
    env/bin/python critic.py train   --data runs/critic --save <data>/runs/critic-v1
    env/bin/python blind_steer.py --out runs/blind --run steerv2-expect80 --every 15 --seen 30 --choose 8 --by critic   # or criticmap
    env/bin/python critic.py score   --out runs/blind

What it reads. steerv2 makes a plan's head path and then runs once along it for the views to expect (gray/steer2.py); what
each frame token ends as in that pass (512 numbers) has seen the frames walked, the image grid of the last view, the
sentence and the plan. The critic reads these for the last seen frame and the plan's first 3 s (45 frames), with the plan's
positions in the frame it is anchored in. The model's weights are not touched.

What it predicts, per plan:

    forbidden   per frame, whether a head cannot be there; summed over the 3 s it is the count blind_steer.py's --by oracle
                reads off the map (Replica: a blocked cell or more than 0.6 m from walkable floor; Nymeria: a blocked cell
                of gray/ground.py, frames over cells nobody walked and nothing blocks are not used)
    gain        metres by which the walking distance to the named object drops from the plan's start to its frame at 2 s,
                the quantity --by reward compares (Replica only: Nymeria's maps have no object to walk to)

Labels come only from scenes that are not test scenes: the 9 Replica scenes without "apartment" in their name, and Nymeria
recordings of the homes held out from steerv2's training (their ground maps). ``--by criticmap`` walks the plan with the
fewest predicted forbidden frames, ``--by critic`` the plan with the highest predicted gain minus ``weight`` metres per
predicted forbidden frame; the weight is set on held-out training scenes (``train``) and stored with the critic.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from paths import LOCAL as L, REPO, WORK

D = L / "data"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(L / "dinov3"))
sys.path.insert(0, str(L / "steer"))

AHEAD = 45  # frames of a plan that are judged: its first 3 s, as blind_steer.py counts forbidden frames
REACH = 29  # the frame of a plan whose walking distance to the object counts (2 s), as --by reward
DRAWN = 8  # plans per look
RATE = 15
WAY = 6  # numbers per frame that say where the plan is: position, velocity, distance from its start, length so far
TEST = "apartment"  # the test apartments have this in their name: never read here
WEIGHTS = (0.02, 0.05, 0.1, 0.2, 0.4, 0.8)


class Critic(nn.Module):
    """``states``: read what the model's frame tokens end as (else only where the plan goes); ``grid``: read the image grid of
    the last seen view as well, 49 cells that the plan's frames can look at directly."""

    def __init__(self, width: int = 512, inner: int = 192, layers: int = 2, heads: int = 4, drop: float = 0.1, states: bool = True, grid: bool = False,
                 cells: int = 49, grid_dim: int = 384) -> None:
        super().__init__()
        self.use_states, self.use_grid = states, grid
        self.state_norm = nn.LayerNorm(width)
        self.frame_in, self.view_in = nn.Linear((width if states else 0) + WAY, inner), nn.Linear(width, inner)
        if grid:
            self.grid_in = nn.Sequential(nn.LayerNorm(grid_dim), nn.Linear(grid_dim, inner))
            self.where = nn.Parameter(torch.randn(cells, inner) * 0.02)
        self.token = nn.Parameter(torch.randn(inner) * 0.02)
        self.when = nn.Parameter(torch.randn(AHEAD + 2, inner) * 0.02)
        layer = nn.TransformerEncoderLayer(inner, heads, 4 * inner, dropout=drop, activation="gelu", batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(inner)
        self.forbidden, self.gain = nn.Linear(inner, 1), nn.Linear(inner, 1)

    def forward(self, states: torch.Tensor, xz: torch.Tensor, grid: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """states (P, 1 + AHEAD, width): the last seen frame, then the plan's frames; xz (P, AHEAD, 2): the plan's positions
        in metres, anchored at the last seen frame; grid (P, 49, 384): the image grid of the last seen view
        -> per frame the logit of "a head cannot be here" (P, AHEAD), the gain (P,)."""
        states, xz = self.state_norm(states.float()), xz.float()
        step = torch.diff(xz, dim=1, prepend=torch.zeros_like(xz[:, :1]))
        way = torch.cat([xz, step * RATE, xz.norm(dim=-1, keepdim=True), step.norm(dim=-1).cumsum(1)[..., None]], dim=-1)
        view = self.view_in(states[:, :1]) if self.use_states else torch.zeros(len(xz), 1, self.token.shape[0], device=xz.device)
        tokens = torch.cat([self.token.expand(len(xz), 1, -1), view, self.frame_in(torch.cat([states[:, 1:], way], dim=-1) if self.use_states else way)], dim=1) + self.when
        if self.use_grid:
            tokens = torch.cat([tokens, self.grid_in(grid.float()) + self.where], dim=1)
        hidden = self.norm(self.blocks(tokens))
        return self.forbidden(hidden[:, 2 : 2 + AHEAD])[..., 0], self.gain(hidden[:, 0])[..., 0]


class Judge:
    """The trained critic at a look of blind_steer.py: which of the drawn plans to walk."""

    def __init__(self, folder: Path, device: str) -> None:
        saved = torch.load(folder / "critic.pt", map_location=device)
        self.net = Critic(**saved["shape"]).to(device).eval()
        self.net.load_state_dict(saved["net"])
        self.weight = float(saved["weight"])

    @torch.no_grad()
    def __call__(self, ended: torch.Tensor, path: torch.Tensor, seen: int, grid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """What steer2.sample(states=True) gives for the drawn plans, (K, 75, 512) and (K, 75, 9), the number of seen frames and
        the image grid (49, 384) the plans were made from -> the predicted forbidden frames of the first 3 s (K,) and the
        predicted gain in metres (K,)."""
        logits, gain = self.net(ended[:, seen - 1 : seen + AHEAD], path[:, seen : seen + AHEAD][..., [0, 2]], grid[None].expand(len(path), -1, -1))
        return torch.sigmoid(logits).sum(1), gain

    def pick(self, ended: torch.Tensor, path: torch.Tensor, seen: int, both: bool, grid: torch.Tensor) -> int:
        bad, gain = self(ended, path, seen, grid)
        return int((gain - self.weight * bad if both else -bad).argmax())


def load(folder: Path, device: str) -> Judge:
    return Judge(folder, device)


# ---------------------------------------------------------------------------------------------------------------------------
# data: plans drawn by the frozen model in scenes that are not test scenes, each labelled on the map


class Walker:
    """steerv2 as blind_steer.py runs it: a view's features, a sample to plan from, the plans with what their frame tokens end as."""

    def __init__(self, run: str, device: str) -> None:
        from dinov3.hub.backbones import dinov3_vits16
        from gray import steer
        from gray.scene_worker import Text

        self.device, self.amp = device, device == "cuda"
        self.model, self.stats, config = steer.load(D / "runs" / run, device)
        assert config.get("model") == "steer2" and config.get("view") != "floor", "the critic is built for a steerv2 whose view is the class token"
        self.backbone = dinov3_vits16(weights=str(D / "weights/dinov3_vits16.pth")).to(device).eval()
        self.words = Text(device, D / "clip")
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def encode(self, pictures: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """(N, 224, 224, 3) 0..255 -> class token (N, 384), grid (N, 49, 384); as blind_steer.py."""
        f = self.backbone.forward_features((torch.from_numpy(np.asarray(pictures, dtype=np.float32)).to(self.device).permute(0, 3, 1, 2) / 255 - self.mean) / self.std)
        grid = torch.nn.functional.avg_pool2d(f["x_norm_patchtokens"].float().reshape(-1, 14, 14, 384).permute(0, 3, 1, 2), 2).flatten(2).permute(0, 2, 1)
        return f["x_norm_clstoken"].float(), grid

    def given(self, poses: np.ndarray, tokens: torch.Tensor, grid: torch.Tensor, text: torch.Tensor, seen: int) -> dict:
        from gray import steer

        body = torch.zeros(1, steer.FRAMES, 36, device=self.device)
        body[..., 35] = 1.0
        return {"pose": torch.from_numpy(np.asarray(poses, dtype=np.float32)).to(self.device)[None], "image": tokens[None], "patches": grid[None], "text": text[None],
                "text_valid": torch.ones(1, text.shape[0], dtype=torch.bool, device=self.device), "seen": torch.full((1,), seen, device=self.device), "body": body}

    @torch.no_grad()
    def plans(self, batch: dict, count: int, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        """``count`` plans from one sample, drawn as blind_steer.py --choose does -> head paths (count, 75, 9) anchored at the
        last seen frame, with proper rotations, and what the frame tokens end as (count, 75, 512)."""
        from gray import frames, steer2

        several = {key: value.expand(count, *value.shape[1:]) for key, value in batch.items()}
        path, _, _, _, ended = steer2.sample(self.model, several, self.stats, 4, 1, 0.5, 0.3, generator, self.amp, states=True)
        rotation = frames.matrix(path[..., 3:])
        return torch.cat([path[..., :3], rotation[..., 0, :], rotation[..., 1, :]], dim=-1), ended


def training_scenes() -> list[str]:
    return sorted(p.stem for p in (D / "replica_hab").glob("*.npz") if TEST not in p.stem and (D / "replica" / p.stem / "mesh.ply").exists())


def field_of(scene, kind: str) -> np.ndarray:
    """Metres of walking to the nearest object of that class from every cell; off the floor the value of the nearest floor cell (as --by reward)."""
    from scipy import ndimage

    far = scene.walking_distance(scene.near(kind))
    rows, cols = ndimage.distance_transform_edt(~np.isfinite(far), return_indices=True)[1]
    return far[rows, cols]


def starts(args) -> None:
    from PIL import Image

    from blind_starts import Wide
    from loop import PHRASE, Scene, camera_of, place, upright_starts

    args.out.mkdir(parents=True, exist_ok=True)
    real = upright_starts()
    out = {k: [] for k in ("scene", "object", "sentence", "pose", "floor", "picture", "bearing")}
    for name in args.scenes or training_scenes():
        assert TEST not in name, f"{name} is a test apartment"
        scene, renderer = Scene(name), None
        rng = np.random.default_rng([args.seed, 7, sum(map(ord, name))])
        cells = {}
        for kind in [k for k in PHRASE if (scene.names == k).any()]:
            goal = scene.near(kind)
            if not goal.any():
                continue
            far = scene.walking_distance(goal)
            rows, cols = np.nonzero((far >= args.nearest) & (far <= 8.0) & (scene.clear >= 0.3))  # the test starts are 2 to 6 m off; these rooms are small
            if len(rows) >= 20:
                cells[kind] = (rows, cols)
        count = int(np.clip(round(scene.main.sum() * scene.cell**2 * args.per_m2), 40, 240)) if cells else 0
        for episode in range(count):
            kind = list(cells)[episode % len(cells)]
            at = rng.integers(len(cells[kind][0]))
            xy = scene.origin + (np.array([cells[kind][1][at], cells[kind][0][at]]) + 0.5) * scene.cell
            yaw = rng.uniform(0, 2 * math.pi)
            pose = place(real[rng.integers(len(real))].copy()[None].astype(np.float64), yaw, xy[0], -xy[1])[0]
            which = scene.names == kind
            boxes = [(math.cos(a) * c[0] - math.sin(a) * c[1], math.sin(a) * c[0] + math.cos(a) * c[1])
                     for c, a in zip(scene.centres[which], 2 * np.arctan2(scene.turns[which][:, 2], scene.turns[which][:, 3]))]
            towards = min((np.array(b) - xy for b in boxes), key=np.linalg.norm)
            bearing = math.degrees(math.acos(float(np.clip(towards @ np.array([-math.sin(yaw), -math.cos(yaw)]) / max(np.linalg.norm(towards), 1e-6), -1, 1))))
            if args.fake:
                picture = np.full((896, 896, 3), 80, np.uint8)
            else:
                renderer = renderer or Wide(name)
                picture = renderer(camera_of(pose, scene.floor))
            for key, value in (("scene", name), ("object", kind), ("sentence", f"C walks towards the {PHRASE[kind]}."), ("pose", pose), ("floor", scene.floor), ("bearing", bearing),
                               ("picture", np.asarray(Image.fromarray(picture).resize((448, 448), Image.LANCZOS)))):
                out[key].append(value)
        if renderer:
            renderer.close()
        print(f"{name:12s} {count:4d} starts, towards: {', '.join(cells)}", flush=True)
    np.savez_compressed(args.out / "starts.npz", **{k: np.array(v) for k, v in out.items()})
    print(f"wrote {args.out / 'starts.npz'}: {len(out['scene'])} starts in {len(set(out['scene']))} scenes")


def collect(args) -> None:
    from PIL import Image

    from blind_starts import Wide
    from loop import Scene, camera_of, heading, place

    device = args.device
    began = time.time()
    found = np.load(args.out / "starts.npz")
    names = [str(n) for n in found["scene"]]
    assert not any(TEST in n for n in names), "a test apartment among the starts"
    done = set()
    for file in args.out.glob("plans_replica_*.npz"):
        done |= set(np.load(file)["start"].tolist())
    walker = Walker(args.run, device)
    small = lambda picture: np.asarray(Image.fromarray(picture).resize((224, 224), Image.LANCZOS))  # noqa: E731
    todo = [i for i in range(len(names)) if i not in done and (not args.scenes or names[i] in args.scenes)]
    share = {name: sum(names[i] == name for i in todo) / max(len(todo), 1) for name in dict.fromkeys(names[i] for i in todo)}
    keys = ("states", "xz", "grid", "forbidden", "gain", "start", "frame", "seen", "pick", "scene")
    walks, spent, looks, bad_all, gain_all = 0, 0.0, 0, [], []
    for name, part in share.items():
        rows = {key: [] for key in keys}
        scene, renderer = Scene(name), (None if args.fake else Wide(name))
        fields, budget, scene_began = {}, spent + args.minutes * 60 * part, time.time()
        for i in [j for j in todo if names[j] == name]:
            if spent + time.time() - scene_began > budget or (args.limit is not None and walks >= args.limit):
                break
            kind, pose0 = str(found["object"][i]), found["pose"][i].astype(np.float64)
            if kind not in fields:
                fields[kind] = field_of(scene, kind)
            metres = lambda q: float(fields[kind][tuple(np.clip(scene.cell_of(np.array([q[0], -q[2]])), 0, np.array(fields[kind].shape) - 1))])  # noqa: E731
            text = walker.words(str(found["sentence"][i]))
            generator = torch.Generator(device=device).manual_seed(args.seed * 100003 + i)
            rng = np.random.default_rng([args.seed, i])
            by_reward = bool(rng.random() < args.reward_share)  # this walk follows the map's and the object's pick; else a plan at random
            token, grid = walker.encode(small(found["picture"][i])[None])
            track, tokens, grids = [pose0], [token[0]], [grid[0]]
            outside = 0
            while len(track) < RATE * args.seconds + 1 and outside < RATE:  # a walk that has been where no head can be for a second ends
                here, k = track[-1], min(len(track), args.seen)
                recent = np.stack(track[-k:])
                batch = walker.given(np.concatenate([recent, np.repeat(here[None], 75 - k, 0)]), torch.stack(tokens[-k:] + [tokens[-1]] * (75 - k)), grids[-1], text, k)
                path, ended = walker.plans(batch, DRAWN, generator)
                plans = [place(path[j, k:].cpu().numpy().astype(np.float64), heading(here), here[0], here[2]) for j in range(DRAWN)]
                forbidden = np.array([[not scene.at(scene.free, np.array([q[0], -q[2]])) for q in one[:AHEAD]] for one in plans])
                reach = np.array([metres(one[REACH]) for one in plans])
                bad = forbidden.sum(1)
                pick = int(np.where(bad == bad.min(), reach, np.inf).argmin()) if by_reward else int(rng.integers(DRAWN))
                for key, value in (("states", ended[:, k - 1 : k + AHEAD].half().cpu().numpy()), ("xz", path[:, k : k + AHEAD][..., [0, 2]].float().cpu().numpy()), ("forbidden", forbidden),
                                   ("grid", grids[-1].half().cpu().numpy()), ("gain", (metres(here) - reach).astype(np.float32)), ("start", i), ("frame", len(track) - 1), ("seen", k), ("pick", pick), ("scene", name)):
                    rows[key].append(value)
                views = []
                for step in range(min(args.every, RATE * args.seconds + 1 - len(track))):
                    now = plans[pick][step].copy()
                    now[1] = float(np.clip(now[1], 1.0, 2.0))
                    track.append(now)
                    outside = 0 if scene.at(scene.free, np.array([now[0], -now[2]])) else outside + 1
                    views.append(small(np.full((896, 896, 3), 80, np.uint8) if args.fake else renderer(camera_of(now, scene.floor))))
                new_tokens, new_grids = walker.encode(np.stack(views))
                tokens += list(new_tokens)
                grids += list(new_grids)
            walks += 1
        if renderer:
            renderer.close()
        spent += time.time() - scene_began
        if rows["start"]:
            forbidden = np.array(rows["forbidden"])
            np.savez(args.out / f"plans_replica_{name}_{int(began)}.npz", states=np.array(rows["states"]), xz=np.array(rows["xz"]), grid=np.array(rows["grid"]), forbidden=forbidden,
                     known=np.ones_like(forbidden), gain=np.array(rows["gain"]), place=np.array(rows["scene"]), **{key: np.array(rows[key]) for key in ("start", "frame", "seen", "pick")})
            looks += len(forbidden)
            bad_all.append(forbidden.sum(-1))
            gain_all.append(np.array(rows["gain"]))
        print(f"{name:12s} {walks:4d} walks so far, {looks:5d} looks, {time.time() - began:5.0f} s", flush=True)
    if not looks:
        print("nothing left to walk")
        return
    bad, gain = np.concatenate(bad_all), np.concatenate(gain_all)
    print(f"{walks} walks, {len(bad)} looks of {DRAWN} plans; forbidden frames per plan {bad.mean():.1f} of {AHEAD}, plans with none {np.mean(bad == 0) * 100:.0f} %, "
          f"looks where the plans differ {np.mean(bad.max(1) > bad.min(1)) * 100:.0f} %; gain {gain.mean():+.2f} m (spread within a look {gain.std(1).mean():.2f} m); "
          f"{(time.time() - began) / 60:.1f} min")


class Moments30(torch.utils.data.Dataset):
    """Held-out Nymeria moments as a walk that looks again every second sees them: mostly 2 s seen, some 1 s, some one frame."""

    def __init__(self, clips, order: np.ndarray) -> None:
        self.clips, self.order = clips, order

    def __len__(self) -> int:
        return len(self.order)

    def __getitem__(self, i: int):
        clips = self.clips
        row = int(clips.rows[self.order[i]])
        name, sentence, now = str(clips.table["sequence"][row]), int(clips.table["sentence"][row]), int(clips.table["now"][row])
        try:
            item = clips.window(name, sentence, now, (30, 30, 30, 16, 1)[i % 5], row)
        except (KeyError, IndexError, ValueError):
            return None
        whole = item["pose"].shape[0] == 75 and bool(clips._open[name]["valid"][now : now + 75].all())
        return item if whole else None


def join(items: list):
    from gray.moments import collate

    items = [item for item in items if item is not None]
    return collate(items) if items else None


def nymeria(args) -> None:
    from torch.utils.data import DataLoader

    from gray import frames, steer, steer2
    from gray.ground import Ground
    from gray.joint import to_device
    from gray.tracks import to_world

    device, began = args.device, time.time()
    amp = device == "cuda"
    model, stats, config = steer.load(D / "runs" / args.run, device)
    listing = dict(np.load(config["moments"]))
    clips = steer.Clips(Path(config["moments"]), Path(config["tracks"]), Path(config["images"]), Path(config["cache"]), held=True, patches=Path(config["patches"]),
                        only=listing["has_map"], body=Path(config["body"]), text=config.get("text", "tokens"), seen=1)
    location = {m["sequence_id"]: m["location"] for m in json.loads((Path(config["cache"]) / "index.json").read_text())["sequences"]}
    order = np.random.default_rng(args.seed).permutation(len(clips))[: int(args.moments * 1.3)]
    table = clips.table
    grounds, floors = {}, {}
    generator = torch.Generator(device=device).manual_seed(args.seed)
    rows = {key: [] for key in ("states", "xz", "grid", "forbidden", "known", "seen", "place")}
    for batch in DataLoader(Moments30(clips, order), batch_size=args.batch, num_workers=args.workers, collate_fn=join):
        if batch is None:
            continue
        batch = to_device(batch, device)
        size = len(batch["seen"])
        several = {key: value.repeat_interleave(DRAWN, dim=0) for key, value in batch.items()}
        with torch.no_grad():
            path, _, _, _, ended = steer2.sample(model, several, stats, 4, 1, 0.5, 0.3, generator, amp, states=True)
        path, ended = path.reshape(size, DRAWN, *path.shape[1:]), ended.reshape(size, DRAWN, *ended.shape[1:])
        yaw = frames.heading(batch["pose"][torch.arange(size), batch["seen"] - 1][:, 3:]).double().cpu().numpy()
        pose = batch["pose"].double().cpu().numpy()
        for b in range(size):
            k, row = int(batch["seen"][b]), int(batch["row"][b])
            name, now = str(table["sequence"][row]), int(batch["now"][b]) + k - 1
            if location[name] not in grounds:
                grounds[location[name]] = Ground(D / "ground" / f"{location[name]}.npz")
            if name not in floors:
                floors[name] = np.load(Path(config["tracks"]) / f"{name}.npz")["floor"]
            head = path[b, :, k : k + AHEAD, :3].double().cpu().numpy()  # (8, 45, 3) anchored at the last seen frame
            here, c, s = pose[b, k - 1], math.cos(yaw[b]), math.sin(yaw[b])
            ground = np.stack([c * head[..., 0] - s * head[..., 2] + here[0], head[..., 1], s * head[..., 0] + c * head[..., 2] + here[2]], axis=-1)
            flags = grounds[location[name]].flags(to_world(ground, floors[name][now]).reshape(-1, 3))
            for key, value in (("states", ended[b, :, k - 1 : k + AHEAD].half().cpu().numpy()), ("xz", path[b, :, k : k + AHEAD][..., [0, 2]].float().cpu().numpy()),
                               ("grid", batch["patches"][b].half().cpu().numpy()), ("forbidden", flags["blocked"].reshape(DRAWN, AHEAD)), ("known", (flags["blocked"] | flags["free"]).reshape(DRAWN, AHEAD)), ("seen", k), ("place", location[name])):
                rows[key].append(value)
        if len(rows["seen"]) >= args.moments:
            break
    forbidden, known = np.array(rows["forbidden"]), np.array(rows["known"])
    file = args.out / f"plans_nymeria_{len(forbidden)}.npz"
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(file, states=np.array(rows["states"]), xz=np.array(rows["xz"]), grid=np.array(rows["grid"]), forbidden=forbidden, known=known, gain=np.full(forbidden.shape[:2], np.nan, np.float32),
             place=np.array(rows["place"]), seen=np.array(rows["seen"]))
    bad = forbidden.sum(-1)
    print(f"wrote {file.name}: {len(bad)} moments of {len(set(rows['place']))} homes, {DRAWN} plans each; frames over a known cell {known.mean() * 100:.0f} %, of those blocked "
          f"{forbidden.sum() / max(known.sum(), 1) * 100:.0f} %; plans with no blocked frame {np.mean(bad == 0) * 100:.0f} %, moments where the plans differ {np.mean(bad.max(1) > bad.min(1)) * 100:.0f} %; "
          f"{(time.time() - began) / 60:.1f} min")


# ---------------------------------------------------------------------------------------------------------------------------
# training, and how well the critic ranks plans of scenes it was not trained on


def ranks(values: np.ndarray) -> np.ndarray:
    """Ranks along the last axis, ties sharing their mean rank."""
    order = values.argsort(-1).argsort(-1).astype(np.float64)
    out = order.copy()
    for row in range(values.shape[0]):
        for value in np.unique(values[row]):
            same = values[row] == value
            if same.sum() > 1:
                out[row, same] = order[row, same].mean()
    return out


def rank_correlation(guess: np.ndarray, truth: np.ndarray) -> tuple[float, int]:
    """Mean over the looks (rows) of Spearman's correlation among the drawn plans; looks whose plans all have the same truth are left out."""
    keep = truth.max(1) > truth.min(1)
    if not keep.any():
        return float("nan"), 0
    a, b = ranks(guess[keep]), ranks(truth[keep])
    a, b = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
    return float(np.mean((a * b).sum(1) / np.sqrt((a**2).sum(1) * (b**2).sum(1)).clip(1e-9))), int(keep.sum())


def area_under(score: np.ndarray, label: np.ndarray) -> float:
    """The chance that a forbidden frame gets a higher score than a free one."""
    if label.all() or not label.any():
        return float("nan")
    order = score.argsort()
    place = np.empty(len(score))
    place[order] = np.arange(1, len(score) + 1)
    return float((place[label].sum() - label.sum() * (label.sum() + 1) / 2) / (label.sum() * (~label).sum()))


def read(folder: Path) -> dict[str, np.ndarray]:
    parts = [dict(np.load(file)) for file in sorted(folder.glob("plans_*.npz"))]
    assert parts, f"no plans_*.npz in {folder}"
    out = {key: np.concatenate([p[key] for p in parts]) for key in ("states", "xz", "grid", "forbidden", "known", "gain", "place")}
    assert not any(TEST in str(p) for p in np.unique(out["place"])), "plans of a test apartment in the data"
    return out


def on_device(data: dict, device: str) -> dict[str, torch.Tensor]:
    return {key: torch.from_numpy(data[key]).to(device) for key in ("states", "xz", "grid", "forbidden", "known", "gain")}


def inputs(held: dict, some: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The looks ``some`` as the critic takes them: one row per plan. ``held``: the data as tensors (on_device)."""
    some = torch.from_numpy(np.asarray(some)).to(held["xz"].device)
    return held["states"][some].flatten(0, 1), held["xz"][some].flatten(0, 1), held["grid"][some][:, None].expand(-1, DRAWN, -1, -1).flatten(0, 1)


@torch.no_grad()
def predict(net: Critic, held: dict, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For the looks ``rows``: the probability per frame (N, 8, 45) and the gain (N, 8)."""
    net.eval()
    chance, gain = [], []
    for begin in range(0, len(rows), 64):
        some = rows[begin : begin + 64]
        logits, g = net(*inputs(held, some))
        chance.append(torch.sigmoid(logits).reshape(len(some), DRAWN, AHEAD).cpu().numpy())
        gain.append(g.reshape(len(some), DRAWN).cpu().numpy())
    return np.concatenate(chance), np.concatenate(gain)


def fit(held: dict, rows: np.ndarray, steps: int, device: str, seed: int, shape: dict, rank: float = 0.0) -> Critic:
    """``rank``: weight of a term that asks for the right order of the 8 plans of a look by their forbidden frames."""
    torch.manual_seed(seed)
    net = Critic(**shape).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=0.05)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 3e-4, total_steps=steps, pct_start=max(0.1, 3 / steps))
    rng = np.random.default_rng(seed)
    losses = []
    for step in range(steps):
        net.train()
        some = np.sort(rng.choice(rows, min(64, len(rows)), replace=False))
        index = torch.from_numpy(some).to(device)
        forbidden, known, gain = held["forbidden"][index].flatten(0, 1).float(), held["known"][index].flatten(0, 1).float(), held["gain"][index].flatten(0, 1)
        has = torch.isfinite(gain)
        logits, guess = net(*inputs(held, some))
        loss = (nn.functional.binary_cross_entropy_with_logits(logits, forbidden, reduction="none") * known).sum() / known.sum().clamp_min(1)
        if rank:
            said, was = (torch.sigmoid(logits) * known).sum(1).reshape(-1, DRAWN), (forbidden * known).sum(1).reshape(-1, DRAWN)
            differ = was.max(1).values > was.min(1).values
            if differ.any():  # the plans of a look as a choice: the map's choice, softened over 2 frames, against the critic's
                loss = loss + rank * -(torch.softmax(-was[differ] / 2, dim=1) * torch.log_softmax(-said[differ] / 2, dim=1)).sum(1).mean()
        if has.any():
            loss = loss + 0.5 * nn.functional.smooth_l1_loss(guess[has], gain[has].clamp(-3, 3))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        losses.append(loss.item())
        if (step + 1) % max(steps // 5, 1) == 0:
            print(f"  step {step + 1:5d} | loss {np.mean(losses[-max(steps // 5, 1):]):.4f}", flush=True)
    return net.eval()


def report(net: Critic, data: dict, held: dict, rows: np.ndarray) -> dict:
    """On looks the critic was not trained on: per frame, per look (ranking the 8 plans), and what its pick is worth on the map."""
    chance, gain = predict(net, held, rows)
    forbidden, known, true_gain = data["forbidden"][rows], data["known"][rows], data["gain"][rows]
    bad_true, bad_guess = (forbidden & known).sum(-1).astype(np.float64), (chance * known).sum(-1)
    correlation, differing = rank_correlation(-bad_guess, -bad_true)
    row = np.arange(len(rows))
    pick = bad_guess.argmin(1)
    out = {"looks": int(len(rows)), "frames_forbidden_share": float(forbidden[known].mean()), "frame_area_under_curve": area_under(chance[known], forbidden[known]),
           "looks_where_plans_differ": differing, "rank_correlation_forbidden": correlation,
           "forbidden_frames_of": {"the critic's pick": float(bad_true[row, pick].mean()), "the first plan": float(bad_true[:, 0].mean()), "the map's pick": float(bad_true.min(1).mean())},
           "pick_is_among_the_map's_best": float((bad_true[row, pick] == bad_true.min(1)).mean()), "first_is_among_the_map's_best": float((bad_true[:, 0] == bad_true.min(1)).mean())}
    has = np.isfinite(true_gain).all(1)
    if has.any():
        g, t, b, bg = gain[has], true_gain[has], bad_true[has], bad_guess[has]
        r = np.arange(len(g))
        out["rank_correlation_gain"], out["looks_with_an_object"] = rank_correlation(g, t)[0], int(has.sum())
        out["gain_m_of"] = {"the critic's pick by gain": float(t[r, g.argmax(1)].mean()), "the first plan": float(t[:, 0].mean()), "the best plan": float(t.max(1).mean())}
        reward = np.where(b == b.min(1, keepdims=True), t, -np.inf).argmax(1)  # --by reward: of the plans with the fewest forbidden frames, the largest gain
        out["by_map_and_object"] = {"forbidden_frames": float(b[r, reward].mean()), "gain_m": float(t[r, reward].mean())}
        only = bg.argmin(1)
        out["by_forbidden_only"] = {"forbidden_frames": float(b[r, only].mean()), "gain_m": float(t[r, only].mean())}
        out["by_weight"] = {}
        for weight in WEIGHTS:
            both = (g - weight * bg).argmax(1)
            out["by_weight"][f"{weight:g}"] = {"forbidden_frames": float(b[r, both].mean()), "gain_m": float(t[r, both].mean())}
    return out


def said(name: str, r: dict) -> None:
    f, q = r["forbidden_frames_of"], chr(39)
    print(f"  held out, {name}: {r['looks']} looks; per frame, area under the curve {r['frame_area_under_curve']:.3f} ({r['frames_forbidden_share'] * 100:.0f} % of frames forbidden); among the 8 plans of a look, "
          f"rank correlation with the map's count {r['rank_correlation_forbidden']:.2f} ({r['looks_where_plans_differ']} looks where they differ); forbidden frames of the critic's pick "
          f"{f['the critic' + q + 's pick']:.2f}, the first plan {f['the first plan']:.2f}, the map's pick {f['the map' + q + 's pick']:.2f}", flush=True)
    if "by_weight" in r:
        g = r["gain_m_of"]
        print(f"     gain: rank correlation {r['rank_correlation_gain']:.2f}; gain of the critic's pick {g['the critic' + q + 's pick by gain']:+.2f} m, the first plan {g['the first plan']:+.2f}, the best {g['the best plan']:+.2f}; "
              f"by map and object: {r['by_map_and_object']['forbidden_frames']:.2f} frames, {r['by_map_and_object']['gain_m']:+.2f} m; by the critic's forbidden frames only: "
              f"{r['by_forbidden_only']['forbidden_frames']:.2f} frames, {r['by_forbidden_only']['gain_m']:+.2f} m; gain minus w per forbidden frame: "
              + ", ".join(f"w {w}: {v['forbidden_frames']:.2f} / {v['gain_m']:+.2f}" for w, v in r["by_weight"].items()), flush=True)


def train(args) -> None:
    """Each variant is fitted without the held-out places and reported on them; the one whose pick has the fewest forbidden
    frames there (relative to the first plan, mean over Replica and Nymeria) is fitted again on every place and saved."""
    device = args.device
    data = read(args.data)
    places, home = np.unique(data["place"]), np.char.startswith(data["place"].astype(str), "Loc_")
    held = np.isin(data["place"], args.hold)
    parts = {"replica": np.flatnonzero(held & ~home), "nymeria": np.flatnonzero(held & home)}
    result = {"places": {str(p): int((data["place"] == p).sum()) for p in places}, "held_out": args.hold, "looks": int(len(held)), "plans_per_look": DRAWN, "steps": args.steps, "variants": {}}
    print(f"{len(held):,d} looks of {DRAWN} plans from {len(places)} places ({', '.join(f'{p} {n}' for p, n in result['places'].items())}); held out: {', '.join(args.hold)} ({int(held.sum())} looks)", flush=True)
    began, fits, cost = time.time(), {}, {}
    tensors = on_device(data, device)
    for variant in args.variants:  # e.g. states, states+grid, grid, states+grid+rank
        words = variant.split("+")
        shape = {"width": data["states"].shape[-1], "inner": args.inner, "layers": args.layers, "heads": 4, "drop": 0.1, "states": "states" in words, "grid": "grid" in words}
        rank = 0.5 if "rank" in words else 0.0
        print(f"{variant}:", flush=True)
        net = fit(tensors, np.flatnonzero(~held), args.steps, device, args.seed, shape, rank)
        reports = {name: report(net, data, tensors, rows) for name, rows in parts.items() if len(rows)}
        for name, r in reports.items():
            said(name, r)
        q = chr(39)
        cost[variant] = float(np.mean([r["forbidden_frames_of"]["the critic" + q + "s pick"] / max(r["forbidden_frames_of"]["the first plan"], 1e-6) for r in reports.values()])) if reports else 0.0
        fits[variant], result["variants"][variant] = (net, shape, rank), {"held_out": reports, "pick_over_first": cost[variant]}
    best = min(cost, key=cost.get) if not args.take else args.take
    net, shape, rank = fits[best]
    weight = 0.1
    r = result["variants"][best]["held_out"].get("replica")
    if r and "by_weight" in r:
        # the weight: the largest gain among those whose pick has at most 15 % (and 0.1 frames) more forbidden frames than picking by forbidden frames alone
        allowed = {float(w): v for w, v in r["by_weight"].items() if v["forbidden_frames"] <= 1.15 * r["by_forbidden_only"]["forbidden_frames"] + 0.1}
        weight = max(allowed, key=lambda w: allowed[w]["gain_m"]) if allowed else max(WEIGHTS)
    print(f"taken: {best} (its pick has {cost[best]:.2f} of the first plan's forbidden frames on the held-out places); weight {weight:g} m per forbidden frame", flush=True)
    whole = fit(tensors, np.arange(len(held)), args.steps, device, args.seed, shape, rank)  # the critic that is used: fitted on every place
    args.save.mkdir(parents=True, exist_ok=True)
    result |= {"taken": best, "weight": weight, "shape": shape, "minutes": round((time.time() - began) / 60, 1), "parameters": int(sum(p.numel() for p in whole.parameters()))}
    torch.save({"net": whole.state_dict(), "shape": shape, "weight": weight, "variant": best, "without_held_out": net.state_dict()}, args.save / "critic.pt")
    (args.save / "critic.json").write_text(json.dumps(result, indent=1))
    print(f"wrote {args.save / 'critic.pt'}: {best}, {result['parameters']:,d} numbers, fitted on all {len(held):,d} looks; {result['minutes']} min for all fits")


def score(args) -> None:
    from prompt_score import measures, summary

    found = np.load(args.out / "starts.npz")
    behind = found["bearing"] > 90
    scenes, depths, result = {}, {}, {}
    rows = [("the first", "first"), ("the fewest forbidden frames in 3 s, by the map", "oracle"), ("among those, the nearest to the object after 2 s, by the map", "reward"),
            ("the critic: the fewest predicted forbidden frames", "criticmap"), ("the critic: predicted gain minus forbidden frames", "critic")]
    print(f"{'of 8 plans drawn each second, walked is':64s}{'into something':>15s}{'within 1 m':>11s}{'still there':>12s}{'behind (' + str(int(behind.sum())) + ')':>13s}{'ahead (' + str(int((~behind).sum())) + ')':>12s}"
          f"{'into: behind':>13s}{'ahead':>6s}")
    for title, label in rows:
        file = args.out / f"{args.stem}_choose{DRAWN}{label}.npz"
        if not file.exists():
            continue
        m = measures(np.load(file), found, scenes, depths)
        a, b, c = summary(m, np.ones(len(behind), bool)), summary(m, behind), summary(m, ~behind)
        result[label] = {"all": a, "object_behind": b, "object_ahead": c}
        print(f"{title:64s}{a['into_something']:15d}{a['within_1m']:11d}{a['stays_within_1m']:12d}{b['within_1m']:13d}{c['within_1m']:12d}{b['into_something']:13d}{c['into_something']:6d}")
    (args.out / "critic_score.json").write_text(json.dumps(result, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    steps = parser.add_subparsers(dest="step", required=True)
    s = steps.add_parser("starts")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--scenes", nargs="*", default=None)
    s.add_argument("--per-m2", type=float, default=10.0, help="starts per square metre of floor (40 to 240 a scene)")
    s.add_argument("--nearest", type=float, default=1.0, help="metres of walking from the object, at least")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--fake", action="store_true", help="no renderer: grey pictures, for a test of the code")
    c = steps.add_parser("collect")
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--run", default="steerv2-expect80")
    c.add_argument("--minutes", type=float, default=17.0, help="walk for about this long, each scene its share; starts already walked are skipped, so it can be run again")
    c.add_argument("--scenes", nargs="*", default=None)
    c.add_argument("--every", type=int, default=15)
    c.add_argument("--seen", type=int, default=30)
    c.add_argument("--seconds", type=int, default=8)
    c.add_argument("--reward-share", type=float, default=0.6, help="share of walks that follow the map's and the object's pick; the others walk a plan at random")
    c.add_argument("--limit", type=int, default=None)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--device", default="cuda")
    c.add_argument("--fake", action="store_true")
    n = steps.add_parser("nymeria")
    n.add_argument("--out", type=Path, required=True)
    n.add_argument("--run", default="steerv2-expect80")
    n.add_argument("--moments", type=int, default=4000)
    n.add_argument("--batch", type=int, default=32)
    n.add_argument("--workers", type=int, default=6)
    n.add_argument("--seed", type=int, default=0)
    n.add_argument("--device", default="cuda")
    t = steps.add_parser("train")
    t.add_argument("--data", type=Path, required=True)
    t.add_argument("--save", type=Path, default=D / "runs" / "critic-v1")
    t.add_argument("--hold", nargs="*", default=["hotel_0", "room_1", "Loc_39"], help="places kept out of the first fit, to see how it ranks plans of places it has not seen")
    t.add_argument("--variants", nargs="+", default=["states", "states+grid", "states+grid+rank", "grid"], help="what the critic reads: the model's frame tokens (states), the image grid of "
                   "the last view (grid), and whether a ranking term is added (rank)")
    t.add_argument("--take", default=None, help="save this variant and not the one that does best on the held-out places")
    t.add_argument("--steps", type=int, default=4000)
    t.add_argument("--inner", type=int, default=192)
    t.add_argument("--layers", type=int, default=2)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    r = steps.add_parser("score")
    r.add_argument("--out", type=Path, default=WORK / "runs/blind")
    r.add_argument("--stem", default="steerv2-expect80_every15_seen30")
    args = parser.parse_args()
    {"starts": starts, "collect": collect, "nymeria": nymeria, "train": train, "score": score}[args.step](args)


if __name__ == "__main__":
    main()
