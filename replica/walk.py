"""steerv1 (gray/steer.py) on the 216 starts of the blind baselines in Replica (torch env).

    env/bin/python walk.py --out runs/blind --every 75    # one look: the first view and the sentence, 5 s, made once
    env/bin/python walk.py --out runs/blind --every 15    # looks again every second (also 30, 45, 60), 8 s
    env/bin/python walk.py --out runs/agent --every 15 --seen 30 --seconds 16 --run steerv3 --sentences waypoint    # a point to be at, chosen each second (chooser.py)
    env/bin/python walk.py --out runs/blind --every 1     # streaming: a new view and a new plan at every frame, 8 s

Every plan is made from one frame: the model is given the camera's pose and view at that frame (N = 1) and the sentence,
and plans the 5 s after it (head path: 4 steps, half the noise). The first ``--every`` frames of the plan are walked as
planned, wherever they go (no step is refused, as blind_ours.py), the view is drawn at each, and the next plan starts from
the last. The sentence's clock starts anew with each plan.

The body. One look: the body of the same sample, made along the plan (4 steps, noise 0.3). Looking again: the body is made
afterwards along the walked head path with every frame seen (the camera's views along it are known by then), as two windows
of 5 s, frames 0 to 74 and 45 to 119; the second gives the frames from 75 on. steerv1 has no body input, so the two windows
do not know of each other.

Writes steer_once.npz / steer_every<n>.npz in the form of blind_ours.py (joints, skinning matrices, head path).

A cheaper scan, and things that are suddenly there (scan.py; supervisor's list, 14 Dec):

    --scan texel:4 | vertex | holes:15 | debris:4     every view, the first included, as that scan would show it (files end in _scan-<kind><level>)
    --box 1.5:30                                      a box on the floor from frame 30 on, 1.5 m further along the way the same walk takes without it
                                                      (the clean result of the same settings is read for that); --box-always: there from the start.
                                                      Files end in _box<lead>at<frame>[always]; <file>_boxes.npz says where each box stands and whether
                                                      the start counts (the walk goes that far, the place is free, the box is not at the walker's feet).
    --box-size 0.6:1:2 | --box-look scan | --box-side 1   with --box, another kind of box at the same starts: a wardrobe, the scan's own colours, or beside
                                                      the way as a control (scan.py; scored by box_kind.py)
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage

from starts import Wide
from scene import RATE, Scene, camera_of, heading, place
from paths import LOCAL as L, REPO

D = L / "data"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(L / "dinov3"))
sys.path.insert(0, str(L / "steer"))
from gray import frames, steer, steer2  # noqa: E402
from gray.frames import to_ground  # noqa: E402
from gray.mesh import Mesh, about_up  # noqa: E402
from gray.text import Text  # noqa: E402

FRAMES = steer.FRAMES


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--every", type=int, required=True, help="frames walked of each plan (15 per second); 75 or more: one plan, 5 s")
    parser.add_argument("--seen", type=int, default=1, help="how many of the frames just walked each plan is given as seen frames (poses and views); fewer while fewer exist")
    parser.add_argument("--seconds", type=int, default=8, help="how long, when it looks again")
    parser.add_argument("--run", default="steerv1")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--part", default=None, help="<k>/<n>: only the k-th of n equal stretches of the starts (k from 0), so that n processes can share the work; the last one to finish "
                        "puts the parts together. A start's walk does not depend on which part it is in")
    parser.add_argument("--handover", action="store_true", help="looking again: the second window of the body keeps the first window's body on the 2 s they share (files end in _handover)")
    parser.add_argument("--mismatch", type=float, default=None, help="steerv2: a new plan as soon as the view differs from the one expected along the plan by more than this "
                        "(squared error per number, standardized), and at the latest after --every frames; inf only records the mismatches (files end in _mismatch<value>)")
    parser.add_argument("--trigger", choices=("raw", "step", "error", "free", "near"), default="raw", help="with --mismatch, the value held against it: the mismatch itself; divided by its mean at "
                        "this many frames into a plan (from the record of --mismatch inf); divided by the error the model expects there (gray/steer2_error.py); the free distance ahead read off the "
                        "expected view minus that read off the real one, metres (free_probe.py); minus the free distance read off the real view (no expectation: a control)")
    parser.add_argument("--choose", type=int, default=1, help="steerv2: draw this many plans each time and walk one of them")
    parser.add_argument("--critic", default="critic-v1", help="with --by critic or criticmap: the run folder of critic.py's trained plan critic")
    parser.add_argument("--by", choices=("first", "free", "oracle", "reward", "critic", "criticmap"), default="first", help="critic / criticmap: the pick of a trained critic that sees no "
                        "map (critic.py): by predicted gain towards the object minus predicted forbidden frames / by the fewest predicted forbidden frames. Else, with --choose: the first drawn; the one whose expected views show the most free distance ahead "
                        "(the smallest value of its first 2 s); the one with the fewest of its first 3 s where a head may not be, by the map; reward: among those, the one "
                        "nearest to the named object by walking distance after 2 s (map and object place: what a reward would favour, not available to a robot)")
    parser.add_argument("--least", type=int, default=5, help="with --mismatch: frames walked of a plan before a mismatch can end it")
    parser.add_argument("--plans", type=int, nargs="+", default=None, help="only these starts, and only their plans: every plan's head path, for walk_render.py (steer_<label>_plans.npz)")
    parser.add_argument("--scan", default=None, help="the views as a cheaper scan shows them: texel:<cm>, vertex, holes:<percent>, debris:<per cubic metre> (scan.py)")
    parser.add_argument("--box", default=None, help="<metres>:<frame>: a box appears at that frame, that far along the way the walk takes without it")
    parser.add_argument("--box-always", action="store_true", help="with --box: the box stands there from the start")
    parser.add_argument("--box-size", default=None, help="with --box: <along>:<across>:<height> in metres in place of 0.4:0.4:0.9, e.g. 0.6:1:2 for a wardrobe; the starts that count "
                        "stay those of the standard box (files end in _size<...>; box_kind.py)")
    parser.add_argument("--box-look", choices=("cardboard", "scan"), default="cardboard", help="with --box: plain cardboard, or the scan's own colours from the furniture or wall nearest to it "
                        "(scan.py, Scan.own_look; files end in _lookscan)")
    parser.add_argument("--box-side", type=float, default=0.0, help="with --box: the box stands this many metres beside the way, where the walk does not pass: a control (files end in _side<m>)")
    parser.add_argument("--views", action="store_true", help="steerv2 with --mismatch: keep for every walked frame the picture, its class token, the token the plan expected there "
                        "and the one it drew (in 20 steps from full noise, not 1) (<file>_views.npz). "
                        "Use a folder of its own with --plans: the record file of the same name is written too")
    parser.add_argument("--sentences", choices=("fixed", "oracle", "oracle-once", "oracle-sides", "waypoint", "astra"), default="fixed", help="who says the sentence when a plan is made (chooser.py): "
                        "fixed: the start's own sentence throughout; oracle...: by the map and the object's place, the ceiling for any chooser; waypoint: by the map as well, but a point to be at in 2 s and where to look there, for steerv3 (a new one with every plan); astra: a vision-language model "
                        "behind an API, a dry run unless --allow-api. Files end in _<who><frames>; <file>_log/<start>/ holds the views and choices")
    parser.add_argument("--sentence-every", type=int, default=30, help="with --sentences: frames between two choices (a choice is made when a plan is made)")
    parser.add_argument("--allow-api", action="store_true", help="--sentences astra: really send the views to the API (needs the key in the environment); without it nothing leaves the machine")
    parser.add_argument("--api-model", default="gpt-6.3-astra")
    parser.add_argument("--api-url", default="https://api.openai.com/v1/chat/completions")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY", help="the environment variable that holds the key")
    args = parser.parse_args()
    assert args.seen + args.every <= FRAMES or args.every >= FRAMES, "a plan has 75 frames: seen + every must fit"
    from data.nymeria import to_actionplan as ap
    from dinov3.hub.backbones import dinov3_vits16
    from egoprimo.codec import MotionCodec

    device = "cuda"
    starts = np.load(args.out / "starts.npz")
    count = min(len(starts["scene"]), args.limit or 10**9)
    model, stats, _config = steer.load(D / "runs" / args.run, device)
    floor = _config.get("view") == "floor"  # steerv2-floor: a frame's view is the mean of the lower-middle cells of its grid
    watch, v2 = args.mismatch is not None, args.mismatch is not None or args.choose > 1
    assert not args.views or (watch and not floor), "--views needs --mismatch and a model whose view is the class token"
    base = (f"every{args.every}" + (f"_seen{args.seen}" if args.seen > 1 else ""))
    stem = "steer" if args.run == "steerv1" else args.run  # another run's files carry its name
    readout = error_head = table = None
    if v2:
        from free_probe import Readout, free_ahead
        from gray import steer2_error

        readout = Readout("floor" if floor else "class", device)
        judge = None
        if args.by.startswith("critic") or (args.plans is not None and args.choose > 1 and (D / "runs" / args.critic / "critic.pt").exists()):
            import critic

            judge = critic.load(D / "runs" / args.critic, device)
        if (D / "runs" / args.run / "error_head.pt").exists():
            error_head = steer2_error.load(D / "runs" / args.run, device)
        if args.trigger == "step":  # the mean mismatch at each number of frames into a plan, recorded without acting on it
            seen_before = np.load(args.out / f"{stem}_{base}_mismatchinf_record.npz")["walked"]
            table = np.array([seen_before[seen_before[:, 1] == s, 2].mean() for s in range(1, FRAMES + 1) if (seen_before[:, 1] == s).any()])
        assert args.trigger != "error" or error_head is not None, "no error_head.pt in the run folder"
    scan_kind, scan_level = (args.scan.split(":")[0], float(args.scan.split(":")[1]) if ":" in args.scan else 0.0) if args.scan else ("full", 0.0)
    changed = args.scan is not None or args.box is not None
    assert not changed or args.every < FRAMES, "--scan and --box are for walks that look again"
    suffix = (f"_scan-{scan_kind}{scan_level:g}" if args.scan else "")
    lead = since = None
    reference = boxes_out = None
    if args.box:
        from scan import Box, other_box

        lead, since = float(args.box.split(":")[0]), int(args.box.split(":")[1])
        suffix += f"_box{lead:g}at{since}" + ("always" if args.box_always else "")
        suffix += (f"_size{args.box_size.replace(':', 'x')}" if args.box_size else "") + (f"_look{args.box_look}" if args.box_look != "cardboard" else "") + (f"_side{args.box_side:g}" if args.box_side else "")
        ref_label = base + (f"_{'mismatch' if args.trigger == 'raw' else args.trigger}{args.mismatch:g}" if watch else "")
        reference = np.load(args.out / f"{stem}_{ref_label}.npz")["track"]  # the same walk without a box
        boxes_out = {key: [] for key in ("start", "valid", "centre", "yaw", "size", "since", "pixels", "why")}
    if changed:
        from scan import Scan
    codec, mesh = MotionCodec().to(device), Mesh(ap.MODEL, ap.rodrigues)
    backbone = dinov3_vits16(weights=str(D / "weights/dinov3_vits16.pth")).to(device).eval()
    words = Text(device, D / "clip")
    norm_mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    norm_std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def encode(pictures: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """(N, 224, 224, 3) 0..255 -> class token (N, 384), grid (N, 49, 384)."""
        f = backbone.forward_features((torch.from_numpy(np.asarray(pictures, dtype=np.float32)).to(device).permute(0, 3, 1, 2) / 255 - norm_mean) / norm_std)
        grid = torch.nn.functional.avg_pool2d(f["x_norm_patchtokens"].float().reshape(-1, 14, 14, 384).permute(0, 3, 1, 2), 2).flatten(2).permute(0, 2, 1)
        return (steer2.floor_of(grid) if floor else f["x_norm_clstoken"].float()), grid

    def small(picture: np.ndarray) -> np.ndarray:
        return np.asarray(Image.fromarray(picture).resize((224, 224), Image.LANCZOS))

    def body_out(whole: torch.Tensor, pose: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """A body (T, 36) in the frame anchored at ``pose`` -> joints (2T, 22, 3) and skinning matrices (2T, 22, 3, 4) in the track's frame."""
        whole = whole[None].float()
        with torch.no_grad():
            smpl = ap.streamer272_to_smpl(codec.decode_with_root(whole[..., :32], whole[..., 32:]).cpu())
        start = whole[0, 0, 32:].cpu()
        skin = about_up(mesh.skin(smpl["poses"][0].double().numpy(), smpl["joints"][0, :, 0].double().numpy()), float(torch.atan2(start[2], start[3])), *start[:2].tolist())
        skin = about_up(skin, heading(pose), float(pose[0]), float(pose[2]))
        return np.einsum("tjab,jb->tja", skin[..., :3], mesh.rest) + skin[..., 3], skin

    def given(poses: torch.Tensor, tokens: torch.Tensor, grid: torch.Tensor, text: torch.Tensor, seen: int) -> dict:
        """A sample of gray/steer.py: poses (75, 9) in the track's frame and image tokens (75, 384), of which the first ``seen`` count; the grid of the last seen frame."""
        body = torch.zeros(1, FRAMES, 36, device=device)
        body[..., 35] = 1.0
        return {"pose": poses[None], "image": tokens[None], "patches": grid[None], "text": text[None], "text_valid": torch.ones(1, text.shape[0], dtype=torch.bool, device=device),
                "seen": torch.full((1,), seen, device=device), "body": body}

    def proper(head: torch.Tensor) -> torch.Tensor:
        rotation = frames.matrix(head[..., 3:])
        return torch.cat([head[..., :3], rotation[..., 0, :], rotation[..., 1, :]], dim=-1)

    once = args.every >= FRAMES
    total = FRAMES if once else RATE * args.seconds  # frames of the result, the start included
    say = say_label = None  # --sentences: the chooser asked for a sentence when a plan is made; None: the start's own sentence throughout
    if args.sentences != "fixed":
        import json

        import chooser
        from scene import PHRASE

        assert not once and args.plans is None, "--sentences is for walks that look again"
        if args.sentences == "waypoint":
            args.sentence_every = args.every
            assert args.seen + chooser.IN <= FRAMES and args.every <= chooser.IN and not v2
        say, say_label = chooser.make(args), f"_{args.sentences}{args.sentence_every}"
    longer = f"_{args.seconds}s" if not once and args.seconds != 8 else ""  # walks of another length than 8 s say so in their file name
    said_out = {}  # start -> the choices of its walk
    joints_out, skin_out = np.zeros((count, 2 * total, 22, 3), np.float32), np.zeros((count, 2 * total, 22, 3, 4), np.float32)
    track_out = np.zeros((count, total + 1, 9), np.float32)
    scene, renderer = None, None
    zero = torch.zeros(1, dtype=torch.long, device=device)
    record = {}  # steerv2 watched: start -> (plans made, per walked frame: see ``differs`` below)
    drawn = []  # per plan: start, the frame it was made at, its place among those drawn, per drawn plan the score and the frames where a head may not be, the plan seen from above
    kept = {}  # start -> (the frame each plan was made at, the plans (P, 75, 9) in the track's frame, NaN where a plan has ended, the walked track)
    fields = {}  # --by reward: (scene, object class) -> metres of walking to the object from every cell
    looked = []  # --views, per walked frame: start, frame, frames into its plan, the plan's number, picture, its class token, the token expected, the token drawn
    part, of = map(int, args.part.split("/")) if args.part else (0, 1)
    assert args.part is None or (args.plans is None and args.box is None and not v2), "--part is for plain walks"
    mine = range(count * part // of, count * (part + 1) // of)
    for i in mine if args.plans is None else args.plans:
        name, pose0 = str(starts["scene"][i]), starts["pose"][i].astype(np.float64)
        text = words(str(starts["sentence"][i]))
        said, shown, log = [], starts["picture"][i], None  # --sentences: this walk's choices, the picture last drawn, the walk's folder
        generator = torch.Generator(device=device).manual_seed(args.seed * 100003 + i)
        if changed and (scene is None or scene.name != name):
            if renderer:
                renderer.close()
            scene, renderer = Scene(name), Scan(name, scan_kind, scan_level)
        box = None
        if args.box:  # where the walk without a box is ``lead`` metres further on than at ``since``
            renderer.boxes = []
            ref = np.stack([reference[i, :, 0], -reference[i, :, 2]], axis=-1)  # the scan's (x, y)
            gone = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(ref[since:], axis=0), axis=1))])
            reached = np.flatnonzero(gone >= lead)
            why = ""
            if not len(reached):
                why = "the walk does not go that far"
            else:
                j = since + int(reached[0])
                way = ref[j] - ref[max(j - 5, since)]
                box = Box(ref[j], yaw=math.atan2(way[1], way[0]) + float(np.random.default_rng(args.seed * 7919 + i).uniform(-0.6, 0.6)), since=0 if args.box_always else since)
                if np.linalg.norm(ref[j] - ref[since]) < 0.7 * lead:
                    why = "the way there bends back"
                elif not scene.at(scene.free, box.centre) or np.mean([scene.at(scene.free, q) for q in box.corners()]) < 0.8:
                    why = "the place is not free"
                elif box.gap(ref[since]) < 0.4:
                    why = "at the walker's feet"
                if not why and (args.box_size or args.box_side):  # another kind of box, at the starts where the standard one counts
                    box, why = other_box(box, scene, ref[since:], way, args.box_size, args.box_side, np.random.default_rng(args.seed * 104729 + i))
            boxes_out["start"].append(i)
            boxes_out["valid"].append(not why)
            boxes_out["why"].append(why)
            boxes_out["centre"].append(box.centre if box is not None else np.full(2, np.nan))
            boxes_out["yaw"].append(box.yaw if box is not None else np.nan)
            boxes_out["size"].append(box.size if box is not None else np.full(3, np.nan))
            boxes_out["since"].append(box.since if box is not None else -1)
            if why:
                box = None
            else:
                renderer.boxes = [box]
                if args.box_look == "scan":
                    renderer.own_look(box)
        first_changed = args.scan is not None or (box is not None and box.since == 0)  # else the stored first view, as the walk without it
        token, grid = encode(small(renderer(camera_of(pose0, scene.floor), 0) if first_changed else starts["picture"][i])[None])
        as_tensor = lambda poses: torch.from_numpy(np.asarray(poses, dtype=np.float32)).to(device)  # noqa: E731
        if once:
            batch = given(as_tensor(np.repeat(pose0[None], FRAMES, 0)), token.expand(FRAMES, -1), grid[0], text, 1)
            path, body = steer.sample(model, batch, stats, 4, 4, 0.5, 0.3, generator, True)  # anchored at the start
            joints_out[i], skin_out[i] = body_out(body[0], pose0)
            walked = np.concatenate([pose0[None], place(proper(path)[0, 1:].cpu().numpy().astype(np.float64), heading(pose0), pose0[0], pose0[2])])
            track_out[i] = np.concatenate([walked, walked[-1:].repeat(total + 1 - len(walked), 0)])
            continue
        if scene is None or scene.name != name:
            if renderer:
                renderer.close()
            if (D / "replica" / name / "mesh.ply").exists():
                scene, renderer = Scene(name), Wide(name)
            else:  # a scene that only Habitat draws, with colours per vertex (the office scan, office/)
                from scan import Flat

                scene, renderer = Scene(name), Flat(name, lit=True)
        draw = (lambda camera, frame: renderer(camera, frame)) if changed else (lambda camera, frame: renderer(camera))  # noqa: E731
        track, tokens, grids = [pose0], [token[0]], [grid[0]]
        made_at, made, differs = [], [], []
        tried = []  # --plans with --choose: per look every drawn plan's first 3 s, the one walked, the map's forbidden frames and what the critic predicts for each
        seen_pixels = 0
        while len(track) < total + 1:
            here, k = track[-1], min(len(track), args.seen)
            if say is not None and (not said or len(track) - 1 - said[-1]["frame"] >= args.sentence_every):  # a new sentence for this plan and those after it
                frame, phrase = len(track) - 1, PHRASE[str(starts["object"][i])]
                log = args.out / f"{stem}_{base}{suffix}{say_label}{longer}_log" / f"{i:03d}"
                choice = say({"object": str(starts["object"][i]), "phrase": phrase, "picture": shown, "seconds": frame / RATE, "frame": frame, "history": list(said),
                              "pose": here, "scene": scene, "log": log})
                said.append({"frame": frame, "seconds": frame / RATE, "sentence": chooser.sentence(choice["kind"], phrase), **choice})
                log.mkdir(parents=True, exist_ok=True)
                Image.fromarray(shown).resize((384, 384), Image.LANCZOS).save(log / f"view_{frame:03d}.jpg", quality=80)
                text = words(said[-1]["sentence"])
            recent = np.stack(track[-k:])
            batch = given(as_tensor(np.concatenate([recent, np.repeat(here[None], FRAMES - k, 0)])), torch.stack(tokens[-k:] + [tokens[-1]] * (FRAMES - k)), grids[-1], text, k)
            if not v2:
                known = None
                if args.sentences == "waypoint":  # the head pose to be at in 2 s, given among those the model has to produce
                    goal, given_at = batch["pose"].clone(), torch.zeros(1, FRAMES, dtype=torch.bool, device=device)
                    at = k - 1 + said[-1]["in"]
                    goal[0, at], given_at[0, at] = as_tensor(say.pose(said[-1])), True
                    known = (goal, given_at)
                path = steer.sample(model, batch, stats, 4, 1, 0.5, 0.3, generator, True, known_head=known)[0]  # anchored at the last seen frame; the body of a plan is not used here
                plan = place(proper(path)[0, k:].cpu().numpy().astype(np.float64), heading(here), here[0], here[2])
                if known is not None:
                    said[-1]["plan"] = np.stack([plan[: said[-1]["in"], 0], -plan[: said[-1]["in"], 2]], axis=-1).round(3).tolist()  # up to the waypoint, the scan's (x, y)
            else:  # steerv2: with each plan, the view to expect at each of its frames (one pass along the generated head path)
                several = {key: value.expand(args.choose, *value.shape[1:]) for key, value in batch.items()}
                # the plan's own views are not used for walking; with --views they are drawn properly (the same random numbers are used up either way)
                path, _, sampled, expected, ended = steer2.sample(model, several, stats, 4, 20 if args.views else 1, 0.5, 1.0 if args.views else 0.3, generator, True, states=True)
                plans = [place(proper(path)[j, k:].cpu().numpy().astype(np.float64), heading(here), here[0], here[2]) for j in range(args.choose)]
                free_expected = readout(expected[:, k:])  # (drawn, frames of the plan) metres
                score = free_expected[:, :30].min(1).values.cpu().numpy()
                bad = np.array([sum(not scene.at(scene.free, np.array([q[0], -q[2]])) for q in one[:45]) for one in plans])
                pick = {"first": 0, "free": int(score.argmax()), "oracle": int(bad.argmin()), "reward": 0}.get(args.by, 0)
                if args.by.startswith("critic"):  # what the plans' frame tokens ended as, read by the critic
                    pick = judge.pick(ended, path, k, args.by == "critic", grids[-1])
                if args.by == "reward":  # by the map and the object's place: of the plans with the fewest forbidden frames, the one nearest to the object after 2 s
                    key = (name, str(starts["object"][i]))
                    if key not in fields:
                        far = scene.walking_distance(scene.near(key[1]))
                        rows_near, cols_near = ndimage.distance_transform_edt(~np.isfinite(far), return_indices=True)[1]
                        fields[key] = far[rows_near, cols_near]  # off the floor: the value of the nearest floor cell
                    reach = []
                    for one in plans:
                        row, col = scene.cell_of(np.array([one[min(29, len(one) - 1)][0], -one[min(29, len(one) - 1)][2]]))
                        reach.append(fields[key][np.clip(row, 0, fields[key].shape[0] - 1), np.clip(col, 0, fields[key].shape[1] - 1)])
                    pick = int(np.where(bad == bad.min(), np.array(reach), np.inf).argmin())
                if args.plans is not None and args.choose > 1:  # for the film of the choice (critic_film.py)
                    judged = judge(ended, path, k, grids[-1]) if judge is not None else None
                    nothing = np.full(args.choose, np.nan, np.float32)
                    tried.append((np.stack([one[:45] for one in plans]).astype(np.float32), pick, bad.astype(np.int32),
                                  judged[0].float().cpu().numpy() if judged else nothing, judged[1].float().cpu().numpy() if judged else nothing))
                plan, free_expected = plans[pick], free_expected[pick].cpu().numpy()
                error_expected = error_head(ended[pick, k:])[:, 0].detach().exp().cpu().numpy() if error_head is not None else np.full(len(plan), np.nan)
                told = (expected[pick, k:].cpu().numpy(), sampled[pick, k:].cpu().numpy())  # class tokens as DINOv3 gives them
                expected = (expected[pick, k:] - stats["image_mean"]) / stats["image_std"]
                before = (tokens[-1] - stats["image_mean"]) / stats["image_std"]  # the view the plan was made from
                flat = np.full((FRAMES, 2), np.nan, np.float32)
                flat[: len(plan)] = plan[:, [0, 2]]
                drawn.append((i, len(track) - 1, pick, score, bad, flat))
            made_at.append(len(track) - 1)
            made.append(np.concatenate([plan, np.full((FRAMES - len(plan), 9), np.nan)]))
            views = []
            for step in range(min(args.every, total + 1 - len(track))):
                now = plan[step].copy()
                now[1] = float(np.clip(now[1], 1.0, 2.0))
                track.append(now)
                shown = draw(camera_of(now, scene.floor), len(track) - 1)
                views.append(small(shown))
                if box is not None and len(track) - 1 == max(box.since, 1):
                    seen_pixels = box.pixels  # how much of the picture the box takes when it is first shown (of 896 x 896)
                if watch:  # look at every frame: is this the view the plan expected here?
                    new_tokens, new_grids = encode(views[-1][None])
                    tokens += list(new_tokens)
                    grids += list(new_grids)
                    real = (new_tokens[0] - stats["image_mean"]) / stats["image_std"]
                    raw, repeat, free_real = float(((real - expected[step]) ** 2).mean()), float(((real - before) ** 2).mean()), float(readout(new_tokens[0]))
                    value = {"raw": raw, "step": raw / table[min(step, len(table) - 1)] if table is not None else raw, "error": raw / float(error_expected[step]),
                             "free": float(free_expected[step]) - free_real, "near": -free_real}[args.trigger]
                    # the frame, frames into its plan, the mismatch, the same against the view the plan was made from, the error the model expects,
                    # free distance ahead read off the expected and off the real view, the value held against the threshold, the plan's number
                    differs.append((len(track) - 1, step + 1, raw, repeat, float(error_expected[step]), float(free_expected[step]), free_real, value, len(drawn) - 1))
                    if args.views:
                        looked.append((i, len(track) - 1, step + 1, len(drawn) - 1, views[-1], new_tokens[0].cpu().numpy(), told[0][step], told[1][step]))
                    if step + 1 >= args.least and value > args.mismatch:
                        break
            if not watch:
                new_tokens, new_grids = encode(np.stack(views))
                tokens += list(new_tokens)
                grids += list(new_grids)
        if args.box:
            boxes_out["pixels"].append(seen_pixels if box is not None else 0)
        if watch:
            record[i] = (len(made_at), np.array(differs, dtype=np.float32))
        if args.plans is not None:
            kept[i] = (np.array(made_at), np.stack(made).astype(np.float32), np.stack(track)[: total + 1].astype(np.float32), tried)
            continue
        walked, seen_tokens = as_tensor(np.stack(track)), torch.stack(tokens)  # (total + 1, 9), (total + 1, 384)
        parts = []
        firsts = list(range(0, total - FRAMES, FRAMES)) + [total - FRAMES]  # windows with every frame seen; frame 0 is the start. 8 s: frames 0 to 74 and 45 to 119
        assert not args.handover or len(firsts) == 2, "--handover is written for two windows (walks of up to 10 s)"
        if say is not None:
            said_out[i], walk = said, np.stack(track)[: total + 1]
            (log / "walk.json").write_text(json.dumps({"start": i, "scene": name, "object": str(starts["object"][i]), "who": args.sentences, "choices": said,
                                                       "x_height_z": walk[:, :3].round(3).tolist(), "heading_deg": [round(math.degrees(heading(p)), 1) for p in walk],
                                                       "head_to_object_m": np.round(scene.to_object(np.stack([walk[:, 0], -walk[:, 2]], axis=-1), str(starts["object"][i])), 2).tolist()}))
        for first in firsts:
            if say is not None:  # the body of a window is made with the sentence said for most of its frames
                held = np.searchsorted(np.array([c["frame"] for c in said]), np.arange(first, first + FRAMES), side="right") - 1
                text = words(said[int(np.bincount(held).argmax())]["sentence"])
            batch = given(walked[first : first + FRAMES], seen_tokens[first : first + FRAMES], grids[first + FRAMES - 1], text, FRAMES)
            known = None
            if args.handover and parts:  # the frames this window shares with the one before keep that window's body
                shared = FRAMES - first
                kept = torch.arange(FRAMES, device=device)[None] < shared
                known = (torch.cat([parts[0][:, first:], torch.zeros(1, FRAMES - shared, 36, device=device)], dim=1), kept)
            body = steer.sample(model, batch, stats, 4, 4, 0.5, 0.3, generator, True, known_body=known)[1]  # anchored at the window's last frame
            parts.append(torch.cat([body[..., :32], to_ground(body[..., 32:], walked[first + FRAMES - 1][None])], dim=-1))
        whole = torch.cat([parts[0]] + [part[:, FRAMES - (b - a) :] for part, a, b in zip(parts[1:], firsts, firsts[1:])], dim=1)  # (1, total, 36), root in the track's frame
        whole = torch.cat([whole[..., :32], frames.anchor_root(whole[..., 32:], walked[None, :total], zero)], dim=-1)
        joints_out[i], skin_out[i] = body_out(whole[0], pose0)
        track_out[i] = np.stack(track)[: total + 1]
        if (i + 1) % 24 == 0:
            print(f"{i + 1} of {count}", flush=True)
    if renderer:
        renderer.close()
    label = "once" if once else base
    label += suffix
    label += (say_label or "") + longer
    label += "_handover" if args.handover else ""
    label += f"_choose{args.choose}{args.by}" if args.choose > 1 else ""
    if watch:
        label += f"_{'mismatch' if args.trigger == 'raw' else args.trigger}{args.mismatch:g}"
    if v2 and drawn:
        plans = np.array([r[0] for r in record.values()]) if watch else np.zeros(0)
        values = np.concatenate([r[1] for r in record.values()]) if watch else np.zeros((0, 9), np.float32)
        np.savez_compressed(args.out / f"{stem}_{label}_record.npz", start=np.array(list(record)), plans=plans, walked=values, plan_start=np.array([d[0] for d in drawn]),
                            plan_at=np.array([d[1] for d in drawn]), plan_pick=np.array([d[2] for d in drawn]), plan_score=np.stack([d[3] for d in drawn]),
                            plan_bad=np.stack([d[4] for d in drawn]), plan_xz=np.stack([d[5] for d in drawn]))
    if watch:
        print(f"{plans.mean():.2f} plans per walk (fewest {plans.min()}, most {plans.max()}); mismatch at quantiles 10 to 90 %: "
              + " ".join(f"{q:.2f}" for q in np.quantile(values[:, 2], np.arange(1, 10) / 10))
              + "; mean by frames into the plan 1-5 / 6-15 / 16-30 / 31+: " + " / ".join(f"{values[(values[:, 1] > a) & (values[:, 1] <= b), 2].mean():.2f}" if ((values[:, 1] > a) & (values[:, 1] <= b)).any() else "-" for a, b in ((0, 5), (5, 15), (15, 30), (30, 99))))
    if args.box:
        np.savez_compressed(args.out / f"{stem}_{label}_boxes.npz", **{key: np.array(value) for key, value in boxes_out.items()})
        print(f"boxes: {int(np.sum(boxes_out['valid']))} of {len(boxes_out['valid'])} starts count; the others: " + ", ".join(f"{w} {boxes_out['why'].count(w)}" for w in sorted(set(boxes_out["why"])) if w))
    if args.views:
        names = ("start", "frame", "step", "plan", "picture", "real", "expected", "drawn")
        np.savez_compressed(args.out / f"{stem}_{label}_views.npz", **{name: np.array([row[j] for row in looked]) for j, name in enumerate(names)})
        print(f"wrote {stem}_{label}_views.npz: {len(looked)} frames of {len({row[0] for row in looked})} walks")
    if args.plans is not None:
        more = {}
        if all(v[3] for v in kept.values()):  # every drawn plan of every look: (starts, looks, drawn, 45, 9), the pick, the map's count and the critic's two predictions
            for at, key in enumerate(("tried", "tried_pick", "tried_forbidden", "tried_predicted", "tried_gain")):
                more[key] = np.stack([np.stack([look[at] for look in v[3]]) for v in kept.values()])
        np.savez_compressed(args.out / f"{stem}_{label}_plans.npz", start=np.array(list(kept)), made_at=np.stack([v[0] for v in kept.values()]),
                            plans=np.stack([v[1] for v in kept.values()]), track=np.stack([v[2] for v in kept.values()]), **more)
        print(f"wrote {stem}_{label}_plans.npz: {len(kept)} starts, {len(made_at)} plans each")
        return
    if args.part:  # leave this part; whoever finds all of them there puts them together
        import fcntl
        import json

        piece = lambda j: args.out / f"{stem}_{label}_part{j}of{of}.npz"  # noqa: E731
        with open(args.out / f"{stem}_{label}.lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            np.savez(piece(part), joints=joints_out[mine], skin=skin_out[mine], track=track_out[mine], said=json.dumps({str(start): choices for start, choices in said_out.items()}))
            if not all(piece(j).exists() for j in range(of)):
                print(f"part {part} of {of} done")
                return
            pieces = [np.load(piece(j)) for j in range(of)]
            joints_out, skin_out, track_out = (np.concatenate([p[key] for p in pieces]) for key in ("joints", "skin", "track"))
            said_out = {int(start): choices for p in pieces for start, choices in json.loads(str(p["said"])).items()}
            assert len(joints_out) == count
            for j in range(of):
                piece(j).unlink()
    np.savez_compressed(args.out / f"{stem}_{label}.npz", joints=joints_out, skin=skin_out, track=track_out, vertices=mesh.vertices.astype(np.float32), faces=mesh.faces,
                        joints4=mesh.joints4, weights4=mesh.weights4.astype(np.float32), fps=30)
    if say is not None:
        (args.out / f"{stem}_{label}_said.json").write_text(json.dumps({str(start): choices for start, choices in said_out.items()}))
        kinds = [c["kind"] for choices in said_out.values() for c in choices]
        print(f"{args.sentences}: {len(kinds)} choices in {len(said_out)} walks: " + ", ".join(f"{kind} {kinds.count(kind)}" for kind in chooser.SENTENCES)
              + (f"; sent to the API: {say.sent}" if hasattr(say, "sent") else ""))
    travel = np.linalg.norm(np.diff(joints_out[:, :, 0, [0, 2]], axis=1), axis=-1).sum(1)
    gap = np.linalg.norm(joints_out[:, ::2, 15][:, :, [0, 2]] - track_out[:, :total, [0, 2]], axis=-1).mean()
    print(f"wrote {stem}_{label}.npz; pelvis travels {travel.mean():.2f} m on average in {total / RATE:g} s; head joint to camera, seen from above {gap * 100:.0f} cm")


if __name__ == "__main__":
    main()
