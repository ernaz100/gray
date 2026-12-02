#!/usr/bin/env python3
"""Nymeria in UniEgoMotion's data format, to train UniEgoMotion's own code on Nymeria and Ego-Exo4D together.

    python -m gray.nymeria_uem bodies   --out /ptmp/enazaren/uem/nymeria [--workers 24] [--limit 4]
    python -m gray.nymeria_uem features --out /ptmp/enazaren/uem/nymeria [--part 0 --parts 8]
    python -m gray.nymeria_uem check    --out /ptmp/enazaren/uem/nymeria --ee4d /ptmp/enazaren/uem/ee4d/ee4d_motion_uniegomotion
    python -m gray.nymeria_uem merge    --out /ptmp/enazaren/uem/nymeria --ee4d /ptmp/enazaren/uem/ee4d/ee4d_motion_uniegomotion --to /ptmp/enazaren/uem

Why: the EgoPriMo paper (arXiv 2606.08495) reports UniEgoMotion "retrained on Nymeria and processed EgoExo4D without
text conditioning". This writes Nymeria the way UniEgoMotion's loader reads Ego-Exo4D (dataset/ee4d_motion_dataset.py),
so its code trains on both without a change.

What UniEgoMotion reads per segment, and where it comes from here:

    smpl_params   SMPL-X at 10 per second: root and 21 joint rotations (6D), shape, translation, hands.
                  Nymeria gives SMPL(-H) parameters (body/xdata_smpl_neutral.npz). The 22 rotations are taken as they are;
                  the SMPL-X shape is fitted so that its rest skeleton has the lengths of the person's SMPL-H skeleton;
                  (with a ridge, so the shape values stay small); the translation puts the SMPL-X pelvis where the SMPL-H pelvis is;
                  hands are Ego-Exo4D's mean hand pose.
    kp3d          the SMPL-X joints of those parameters (UniEgoMotion's evaluate_smpl), z up
    aria_traj     the RGB camera per frame, rotation (6D) and position, in UniEgoMotion's camera axes (x right, y down,
                  z forward in the upright image; gray/ee4d.py ``OURS`` is the same relation the other way round)
    floor_height  per segment: the 5th percentile of the lower toe (in Ego-Exo4D's files the floor is there, to 2 cm)
    image feature DINOv2 ViT-L/14 with registers, class token, 5 per second, the frame resized to 336 (run/extract_img_feats.py)

Times are those of the EgoPriMo cache (STEER repository, egoprimo/preprocess.py and frames.py): frame 0 is ``first`` on the
video's 30 per second grid, and the cache's clock offsets place the body and the camera on it. A recording is cut into
segments of 60 s, named <recording>___<first frame>___<last frame> (30 per second, counted from ``first``), as
UniEgoMotion names its own.

``merge`` writes three data folders UniEgoMotion's code can be pointed at (DATA.DATA_DIR):

    <to>/mix        training: Ego-Exo4D's training segments and Nymeria's (homes of the reimplementation's training split),
                    normalisation statistics of the two together
    <to>/nymeria    validation on Nymeria's held-out homes, with the mix's statistics
    <to>/ee4d-mix   validation on Ego-Exo4D's validation split, with the mix's statistics
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from gray.pinhole import STEER

CACHE = Path("/ptmp/enazaren/nymeria/egoprimo_cache_all")
BODIES = Path("/ptmp/enazaren/nymeria/frames/nymeria")  # index.json: per recording ``first`` and the number of frames
UEM = Path("/ptmp/enazaren/uem/code")
SEGMENT = 600  # frames at 10 per second
OURS = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # the sensor's camera axes in UniEgoMotion's, as columns
SIZE = 336
RIDGE = 3e-4  # on the shape fit, in m^2 per unit of shape
EE4D = Path("/ptmp/enazaren/uem/ee4d/ee4d_motion_uniegomotion")


def recordings() -> tuple[list[dict], dict]:
    index = json.loads((CACHE / "index.json").read_text())["sequences"]
    frames = json.loads((BODIES / "index.json").read_text())
    return [m for m in index if m["sequence_id"] in frames], frames


def _body(job: tuple[dict, dict, str]) -> tuple[str, dict]:
    meta, info, out = job
    name = meta["sequence_id"]
    target = Path(out) / "segments" / f"{name}.pt"
    if target.is_file():
        return name, {}
    torch.set_num_threads(1)
    for path in (str(STEER), str(UEM)):
        if path not in sys.path:
            sys.path.insert(0, path)
    import utils.rotation_conversions as rc
    from data.nymeria import to_actionplan as ap
    from dataset.canonicalization import saved_sequence_to_full_sequence
    from dataset.smpl_utils import evaluate_smpl, get_smpl
    from egoprimo import clocks
    from egoprimo.paths import SEQUENCES
    from egoprimo.preprocess import quat_to_matrix, rgb_camera

    folder = SEQUENCES / name
    count = info["frames"] // 3
    times = (info["first"] + 3 * np.arange(count)) / 30.0 + meta["trajectory_t0"] - meta["video_offset_s"]  # device time

    with np.load(folder / "body" / "xdata_smpl_neutral.npz") as raw:
        stamps = raw["timestamps"].astype(np.float64) / 1e6
        betas = torch.from_numpy(raw["betas"][0]).float()
        orient, pose, transl = (torch.from_numpy(raw[key]).float() for key in ("global_orient", "body_pose", "transl"))
    at = np.clip(np.searchsorted(stamps, times - meta["clock_offset_s"], side="right") - 1, 0, len(stamps) - 1)
    turns = torch.cat([orient[:, None], pose.reshape(-1, 23, 3)], dim=1)[at]
    local = ap.rodrigues(turns.reshape(-1, 3)).reshape(count, 24, 3, 3)
    rest = ap.rest_joints(np.load(ap.MODEL), betas)
    pelvis = rest[0] + transl[at]  # where forward_kinematics puts the root, z up

    # the SMPL-X shape whose rest skeleton is nearest to this person's
    smpl = get_smpl()
    template, dirs = smpl.v_template.double(), smpl.shapedirs[:, :, :10].double()
    regressor = smpl.J_regressor[:22].double()
    zero, each = regressor @ template, torch.einsum("jv,vdc->jdc", regressor, dirs)
    wanted = (rest[:22] - rest[:1]).double() - (zero - zero[:1])
    design = (each - each[:1]).reshape(66, 10)  # a plain fit is ill-conditioned (shape values of 5 and more): keep them small
    shape = torch.linalg.solve(design.T @ design + RIDGE * torch.eye(10, dtype=torch.float64), design.T @ wanted.reshape(66))
    fitted = zero + each @ shape
    misfit = float(((fitted - fitted[:1]) - (rest[:22] - rest[:1]).double()).norm(dim=-1).max())
    move = pelvis - fitted[0].float()

    traj_t, traj_xyz, traj_quat, _speed = clocks.read_trajectory(folder)
    rows = np.clip(np.searchsorted(traj_t, times), 0, len(traj_t) - 1)
    device = quat_to_matrix(traj_quat[rows])
    mount, offset = rgb_camera(folder)
    camera = torch.from_numpy(device @ mount @ OURS.T).float()
    where = torch.from_numpy(traj_xyz[rows] + device @ offset).float()

    hands = torch.load(EE4D / "uniegomotion" / "v4_beta_ee_train_stats.pt", weights_only=False)["motion_mean"][207:231].float()  # Ego-Exo4D's mean hands
    saved = {"global_orient": rc.matrix_to_rotation_6d(local[:, 0]), "body_pose": rc.matrix_to_rotation_6d(local[:, 1:22]), "betas": shape.float()[None],
             "transl": move, "left_hand_pose": hands[:12].expand(count, 12).clone(), "right_hand_pose": hands[12:].expand(count, 12).clone()}
    path = torch.cat([rc.matrix_to_rotation_6d(camera), where], dim=1)
    _full_path, full = saved_sequence_to_full_sequence(path, saved, smpl)
    joints = evaluate_smpl(smpl, full)[0][:, :76].float()

    segments, floors = {}, []
    for a in range(0, count, SEGMENT):
        b = min(a + SEGMENT, count)
        if b - a < 21:
            break
        floor = float(joints[a:b, [10, 11], 2].min(dim=1).values.quantile(0.05))
        floors.append(floor)
        segments[f"{name}___{3 * a}___{3 * (b - 1)}"] = {
            "aria_traj": path[a:b].clone(), "kp3d": joints[a:b].clone(), "floor_height": floor, "num_frames": b - a, "start_idx": 3 * a, "end_idx": 3 * (b - 1),
            "smpl_params": {key: (value.clone() if key == "betas" else value[a:b].clone()) for key, value in saved.items()}}
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(segments, target.with_suffix(".part"))
    target.with_suffix(".part").rename(target)
    eyes = float((joints[:, 15] - where).norm(dim=-1).median())
    return name, {"frames": count, "segments": len(segments), "shape_misfit_cm": misfit * 100, "shape_largest": float(shape.abs().max()), "head_to_camera_cm": eyes * 100,
                  "camera_above_floor_m": float(np.median([float((s["aria_traj"][:, 8] - s["floor_height"]).median()) for s in segments.values()]))}


def bodies(args) -> None:
    from multiprocessing import Pool

    index, frames = recordings()
    jobs = [(m, frames[m["sequence_id"]], str(args.out)) for m in index][: args.limit]
    notes = {}
    with Pool(args.workers) as pool:
        for i, (name, note) in enumerate(pool.imap_unordered(_body, jobs)):
            if note:
                notes[name] = note
            if i % 25 == 0:
                print(f"{i} / {len(jobs)}  {name}: {note}", flush=True)
    if notes:
        log = args.out / "bodies.json"
        old = json.loads(log.read_text()) if log.is_file() else {}
        log.write_text(json.dumps(old | notes, indent=1))
        for key in ("shape_misfit_cm", "shape_largest", "head_to_camera_cm", "camera_above_floor_m"):
            values = np.array([n[key] for n in notes.values()])
            print(f"{key}: median {np.median(values):.2f}, worst {values.max():.2f}")
        print(f"{len(notes)} recordings, {sum(n['frames'] for n in notes.values()) / 36000:.1f} h, {sum(n['segments'] for n in notes.values())} segments", flush=True)


def features(args) -> None:
    index, frames = recordings()
    # split among the array tasks first, then leave out what is done: the other way round, tasks that start apart overlap and leave gaps
    todo = [m for m in index[args.part :: args.parts] if not (args.out / "features" / f"{m['sequence_id']}.npy").is_file()][: args.limit]
    if not todo:
        print("nothing to do")
        return
    device = "cuda"
    model = torch.hub.load(str(Path(torch.hub.get_dir()) / "facebookresearch_dinov2_main"), "dinov2_vitl14_reg", source="local").to(device).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    (args.out / "features").mkdir(parents=True, exist_ok=True)
    for n, meta in enumerate(todo):
        name = meta["sequence_id"]
        info = frames[name]
        from_first = info["first"] // 2  # the video has 15 frames per second: grid frame g is video frame g / 2
        count = (info["frames"] // 3 + 1) // 2  # one every 0.2 s
        video = Path("/ptmp/enazaren/nymeria/sequences") / name / "preview_rgb.mp4"
        command = ["ffmpeg", "-v", "error", "-i", str(video), "-vf", f"select=gte(n\\,{from_first})*not(mod(n-{from_first}\\,3)),scale={SIZE}:{SIZE}:flags=bicubic",
                   "-fps_mode", "passthrough", "-frames:v", str(count), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        size, out = SIZE * SIZE * 3, []
        with subprocess.Popen(command, stdout=subprocess.PIPE, bufsize=size * 8) as process:
            while True:
                raw = process.stdout.read(size * 192)
                if not raw:
                    break
                images = torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(-1, SIZE, SIZE, 3).to(device).permute(0, 3, 1, 2).float() / 255.0
                if n == 0 and not out:
                    from PIL import Image

                    Image.fromarray(images[0].permute(1, 2, 0).mul(255).byte().cpu().numpy()).save(args.out / "features" / f"first-frame-{name}.jpg")
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                    out.append(model.forward_features((images - mean) / std)["x_norm_clstoken"].half().cpu())
            if process.wait() != 0:
                raise RuntimeError(f"ffmpeg failed on {video}")
        tokens = torch.cat(out).numpy()
        if len(tokens) < count - 15:
            raise RuntimeError(f"{name}: wanted {count} frames, the video gave {len(tokens)}")
        if len(tokens) < count:  # the video ends up to 3 s before the body: the last feature is held
            tokens = np.concatenate([tokens, np.repeat(tokens[-1:], count - len(tokens), axis=0)])
        np.save(args.out / "features" / f"{name}.part.npy", tokens)
        (args.out / "features" / f"{name}.part.npy").rename(args.out / "features" / f"{name}.npy")
        print(f"{n + 1} / {len(todo)}  {name}: {len(tokens)} features", flush=True)


def held_out() -> set[str]:
    """Recordings of the homes the EgoPriMo reimplementation holds out (egoprimo/train.py ``split``, its run's settings)."""
    sys.path.insert(0, str(STEER))
    from egoprimo import train

    _train, val, _index = train.split(CACHE, 0.15, 0, 0.5)
    return {name for name, _window in val}


def usable() -> set[str]:
    return {m["sequence_id"] for m in recordings()[0] if m["clock_gyro_correlation"] >= 0.5}


def check(args) -> None:
    """The converted segments through UniEgoMotion's representation, next to Ego-Exo4D's statistics: a wrong axis shows here."""
    sys.path.insert(0, str(UEM))
    from dataset.canonicalization import get_a_canonicalized_segment
    from dataset.representation_utils import saved_sequence_to_repre
    from dataset.smpl_utils import evaluate_smpl, get_smpl
    from dataset.canonicalization import saved_sequence_to_full_sequence

    smpl = get_smpl()
    stats = torch.load(args.ee4d / "uniegomotion" / "v4_beta_ee_train_stats.pt", weights_only=False)
    motions, paths = [], []
    files = sorted((args.out / "segments").glob("*.pt"))
    for file in files[:: max(1, len(files) // 40)]:
        segments = torch.load(file, weights_only=False)
        for seg in list(segments.values())[::3]:
            for st in range(0, seg["num_frames"] - 80, 160):
                data = get_a_canonicalized_segment(seg["smpl_params"], seg["aria_traj"], seg["kp3d"], smpl, st, st + 79)
                motion, path = saved_sequence_to_repre("v4_beta", data["can_aria_traj"], data["can_smpl_params"], data["can_kp3d"], seg["floor_height"], smpl)
                motions.append(motion)
                paths.append(path)
    motion, path = torch.cat(motions), torch.cat(paths)
    print(f"{len(motions)} windows of Nymeria through UniEgoMotion's representation; Ego-Exo4D's training statistics next to them")
    for label, ours, key in (("camera path", path, "traj"), ("motion", motion, "motion")):
        mean, std = stats[f"{key}_mean"], stats[f"{key}_std"]
        off = (ours.mean(0) - mean).abs() / std.clamp(min=0.05)
        print(f"  {label}: {ours.shape[1]} numbers; mean differs by {off.median():.2f} deviations (median), {off.max():.2f} (worst, number {int(off.argmax())})")
        print("    ours  ", np.round(ours.mean(0)[:18].numpy(), 2).tolist())
        print("    theirs", np.round(mean[:18].numpy(), 2).tolist())
        print("    spread ours / theirs (median over numbers):", float((ours.std(0) / std.clamp(min=1e-3))[std > 1e-3].median()))
    # are Ego-Exo4D's saved joints what evaluate_smpl gives for its saved parameters? (ours are made that way)
    theirs = torch.load(args.ee4d / "uniegomotion" / "ee_val.pt", weights_only=False)
    seg = next(iter(theirs.values()))
    params = dict(seg["smpl_params"])
    _path, full = saved_sequence_to_full_sequence(seg["aria_traj"], params, smpl)
    again = evaluate_smpl(smpl, full)[0][:, :76]
    print(f"Ego-Exo4D: saved joints against the body model on the saved parameters: {float((again - seg['kp3d']).norm(dim=-1).max()) * 100:.2f} cm (worst)")


def offset(seg) -> torch.Tensor:
    """Pelvis minus translation, a key Ego-Exo4D's segments have; read when a clip is turned back into a body, unused in this representation."""
    return seg["kp3d"][0, 0] - seg["smpl_params"]["transl"][0]


def merge(args) -> None:
    sys.path.insert(0, str(UEM))
    held, good = held_out(), usable()
    ee = args.ee4d / "uniegomotion"
    parts = {"train": {}, "val": {}}
    views = {"train": {}, "val": {}}
    for file in sorted((args.out / "segments").glob("*.pt")):
        name = file.stem
        feature = args.out / "features" / f"{name}.npy"
        if name not in good or not feature.is_file():
            continue
        split = "val" if name in held else "train"
        segments = torch.load(file, weights_only=False)
        for seg in segments.values():
            seg["body_root_offset"] = offset(seg)
        parts[split].update(segments)
        views[split][name] = torch.from_numpy(np.load(feature))[:, None]
    for split in parts:
        hours = sum(s["num_frames"] for s in parts[split].values()) / 36000
        print(f"Nymeria {split}: {len(views[split])} recordings, {len(parts[split])} segments, {hours:.1f} h", flush=True)

    mix, nym, eem = (args.to / name / "uniegomotion" for name in ("mix", "nymeria", "ee4d-mix"))
    for folder in (mix, nym, eem):
        folder.mkdir(parents=True, exist_ok=True)
    torch.save(parts["val"], nym / "ee_val.pt")
    torch.save({"feats": views["val"], "egocam": {}}, nym / "egoview_dinov2_val.pt")
    torch.save({name: seg for name, seg in list(parts["train"].items())[:50]}, nym / "ee_train.pt")  # the loader's module reads both splits

    theirs = torch.load(ee / "ee_train.pt", weights_only=False)
    print(f"Ego-Exo4D train: {len(theirs)} segments, {sum(s['num_frames'] for s in theirs.values()) / 36000:.1f} h", flush=True)
    theirs.update(parts["train"])
    torch.save(theirs, mix / "ee_train.pt")
    del theirs
    seen = torch.load(ee / "egoview_dinov2_train.pt", weights_only=False)
    both = {take: value[:, :1].clone() for take, value in seen["feats"].items()}  # the class token; the registers are not read
    del seen
    both.update(views["train"])
    torch.save({"feats": both, "egocam": {}}, mix / "egoview_dinov2_train.pt")
    del both
    for name in ("ee_val.pt", "egoview_dinov2_val.pt"):  # validation during training: Ego-Exo4D's, as in the original
        for folder in (mix, eem):
            if not (folder / name).exists():
                (folder / name).symlink_to(ee / name)
    if not (eem / "ee_train.pt").exists():
        (eem / "ee_train.pt").symlink_to(nym / "ee_train.pt")
    print("wrote the folders; the statistics are next (gray.nymeria_uem stats)", flush=True)


def stats(args) -> None:
    """UniEgoMotion's normalisation statistics (dataset/ee4d_motion_dataset.py ``save_statistics``) of the mix, over a quarter of its frames, evenly spread."""
    sys.path.insert(0, str(UEM))
    from dataset.ee4d_motion_dataset import EE4D_Motion_Dataset

    data = EE4D_Motion_Dataset(data_dir=str(args.to / "mix"), split="train", repre_type="v4_beta", cond_traj=True, cond_img_feat=False, cond_betas=False,
                               window=80, img_feat_type="dinov2", do_normalization=False)
    torch.multiprocessing.set_sharing_strategy("file_system")  # thousands of tensors from the workers at once run out of file descriptors otherwise
    starts = np.array(data.idx_to_sidx_fidx)
    picked = np.flatnonzero(starts[:, 1] % 80 == 0)[::4]  # windows of 80 frames start every 20: every fourth covers each frame once; a quarter of those
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(data, picked.tolist()), batch_size=64, num_workers=args.workers, collate_fn=lambda rows: rows)
    motion, path = [], []
    for i, rows in enumerate(loader):
        for row in rows:
            valid = row["y"]["valid_frames"].bool()
            motion.append(row["misc"]["motion"][valid])
            path.append(row["misc"]["traj"][valid])
        if i % 200 == 0:
            print(f"{i * 64:,d} / {len(picked):,d}", flush=True)
    motion, path = torch.cat(motion), torch.cat(path)
    out = {}
    for key, values in (("motion", motion), ("traj", path)):
        out |= {f"{key}_mean": values.mean(0), f"{key}_std": values.std(0), f"{key}_min": values.min(0).values, f"{key}_max": values.max(0).values}
    for name in ("mix", "nymeria", "ee4d-mix"):
        torch.save(out, args.to / name / "uniegomotion" / "v4_beta_ee_train_stats.pt")
    print(f"statistics over {len(motion):,d} frames ({len(motion) / 36000:.1f} h)")


def truth(args) -> None:
    """The held-out Nymeria clips to score on, as UniEgoMotion's eval/save_gt_for_eval.py writes them for Ego-Exo4D.

    Every ``--every``-th validation window of 8 s; 10 is what eval/save_uem_preds.py takes, so the predictions have the same clips."""
    sys.path.insert(0, str(UEM))
    import joblib
    from dataset.ee4d_motion_dataset import EE4D_Motion_Dataset
    from utils.torch_utils import careful_collate_fn

    folder = args.to / "nymeria"
    file = folder / "uniegomotion" / "ee_val.pt"
    segments = torch.load(file, weights_only=False)
    if any("body_root_offset" not in seg for seg in segments.values()):  # a merge from before the key was written
        for seg in segments.values():
            seg["body_root_offset"] = offset(seg)
        torch.save(segments, file)
    del segments
    data = EE4D_Motion_Dataset(data_dir=str(folder), split="val", repre_type="v4_beta", cond_img_feat=True, cond_traj=True, window=80, img_feat_type="dinov2", cond_betas=False)
    clips = {}
    for i in range(0, len(data), args.every):
        batch = careful_collate_fn([data[i]])
        full = data.ret_to_full_sequence(batch)
        key = f"{batch['misc']['seq_name'][0]}_start_{batch['misc']['start_idx'][0] // 3}"
        assert key not in clips
        clips[key] = {"smpl_params": full["smpl_params_full"][0], "aria_traj_T": full["aria_traj_T"][0]}
        if len(clips) % 500 == 0:
            print(f"{len(clips):,d} clips", flush=True)
    joblib.dump(clips, folder / "uniegomotion" / "ee_val_gt_for_evaluation.pkl")
    print(f"{len(clips):,d} of {len(data):,d} validation windows written")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("what", choices=("bodies", "features", "check", "merge", "stats", "truth"))
    parser.add_argument("--out", type=Path, default=Path("/ptmp/enazaren/uem/nymeria"))
    parser.add_argument("--ee4d", type=Path, default=Path("/ptmp/enazaren/uem/ee4d/ee4d_motion_uniegomotion"))
    parser.add_argument("--to", type=Path, default=Path("/ptmp/enazaren/uem"))
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--every", type=int, default=10)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    {"bodies": bodies, "features": features, "check": check, "merge": merge, "stats": stats, "truth": truth}[args.what](args)


if __name__ == "__main__":
    main()
