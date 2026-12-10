"""UniEgoMotion as released in Replica with its forecasting task: it looks again (its environment, run from its code folder).

    cd local/uniegomotion && PYTHONPATH=. ../env-uem/bin/python <repo>/replica/blind_uem_fore.py --out <runs/blind> --every 20 \
        CONFIG ./config/uem.yaml TRAIN.EXP_PATH ./exp/uem_v4b_dinov2/ MODEL.CKPT_PATH last_ckpt DATA.DATA_DIR <data/ee4d>

blind_uem.py runs its generation task: the first view, 8 s at once. Here it is also given what it meets on the way, through
its forecasting task as eval/save_uem_preds.py runs it: the camera path and the views (DINOv2 class tokens) of the first 20
of a clip's 80 frames (2 of 8 s at 10 per second) are shown, the body of the whole clip comes out. It takes no text.

    0 s          generation from the first view; its first 2 s are walked
    then         every --every frames (10 per second): forecasting, shown the last 2 s of the walked camera path and the
                 views rendered there; the frames after the shown part are walked

As in blind_egoprimo_fore.py: the model makes a body and no camera path, so the camera rides on the head joint (it keeps its
offset from the joint and turns with the hips), and a forecast's body, placed by its clip's frame (the camera at the
clip's first frame), is shifted on the floor so that its head joint at the last shown frame is where the body so far has it.

Writes uem_fore<every>.npz (joints (N, 80, 22, 3), faces, the camera's path ``track`` (N, 81, 9) as the tracks of loop.py,
``made_at``) and uem_fore<every>_verts.npy, both in the canonical frame of the start as blind_uem.py's (blind_score.py puts
them into the scan), and uem_fore<every>_plans.npz for blind_render.py: every look's camera path, at 15 per second.
"""
import copy
import math
import sys
from pathlib import Path

import numpy as np
import torch

out = Path(sys.argv[sys.argv.index("--out") + 1])
del sys.argv[sys.argv.index("--out") : sys.argv.index("--out") + 2]
every = int(sys.argv[sys.argv.index("--every") + 1])
del sys.argv[sys.argv.index("--every") : sys.argv.index("--every") + 2]
limit = None
if "--limit" in sys.argv:
    limit = int(sys.argv[sys.argv.index("--limit") + 1])
    del sys.argv[sys.argv.index("--limit") : sys.argv.index("--limit") + 2]
sys.argv += ["TRAIN.ONLY_VALIDATE", "True", "TRAIN.EVAL_TASK", "fore"]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from PIL import Image  # noqa: E402

import utils.rotation_conversions as rc  # noqa: E402
from blind_score import to_scan_uem  # noqa: E402
from blind_starts import Wide  # noqa: E402
from config.defaults import get_cfg  # noqa: E402
from dataset.canonicalization import rot_trans_to_matrix, rotation_to_make_this_forward, rotation_to_make_this_forward_batch  # noqa: E402
from dataset.ee4d_motion_dataset import EE4D_Motion_Dataset, careful_collate_fn  # noqa: E402
from dataset.representation_utils import saved_sequence_to_full_sequence  # noqa: E402
from loop import Scene, camera_of, place  # noqa: E402
from module.uem_module import UEM_Module  # noqa: E402
from utils.torch_utils import to_device  # noqa: E402

T, SHOWN = 80, 20
device = torch.device("cuda")
torch.manual_seed(0)
cfg = get_cfg()
starts = np.load(out / "starts.npz")
count = min(len(starts["scene"]), limit or 10**9)
dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vitl14_reg").to(device).eval()
mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)


@torch.inference_mode()
def token_of(pictures) -> torch.Tensor:
    small = np.stack([np.asarray(Image.fromarray(p).resize((336, 336), Image.LANCZOS)) for p in pictures])
    return torch.cat([dino.forward_features((torch.from_numpy(part).to(device).permute(0, 3, 1, 2).float() / 255.0 - mean) / std)["x_norm_clstoken"].float().cpu()
                      for part in np.array_split(small, max(1, len(small) // 32))])


def path_repre(camera: torch.Tensor) -> torch.Tensor:
    """Camera matrices (n, 4, 4) in its axes, z up, the floor at 0 -> its camera path input (n, 18), not yet normalized.
    canonicalize_trajectory and the camera part of saved_sequence_to_repre_v4, without a body."""
    turn = rotation_to_make_this_forward(camera[0, :3, :3])
    shift = (turn @ (camera[0, :3, 3] * torch.tensor([-1.0, -1, 0]))[:, None])[:, 0]
    camera = rot_trans_to_matrix(turn, shift)[None] @ camera
    aria_tsfm_rot = rotation_to_make_this_forward_batch(camera[:, :3, :3])
    aria_tsfm_trans = (aria_tsfm_rot @ (camera[:, :3, 3] * torch.tensor([-1.0, -1, 0]))[..., None])[..., 0]
    aria_tsfm_T = rot_trans_to_matrix(aria_tsfm_rot, aria_tsfm_trans)
    local = aria_tsfm_T @ camera
    inverse = aria_tsfm_T.inverse()
    delta = torch.cat([inverse[:1], inverse[:-1].inverse() @ inverse[1:]], dim=0)
    return torch.cat([rc.matrix_to_rotation_6d(local[:, :3, :3]), local[:, :3, 3], rc.matrix_to_rotation_6d(delta[:, :3, :3]), delta[:, :3, 3]], dim=1)


ds = EE4D_Motion_Dataset(data_dir=cfg.DATA.DATA_DIR, split="val", repre_type=cfg.DATA.REPRE_TYPE, cond_img_feat=cfg.DATA.COND_IMG_FEAT, cond_traj=cfg.DATA.COND_TRAJ,
                         window=cfg.DATA.WINDOW, img_feat_type=cfg.DATA.IMG_FEAT_TYPE, cond_betas=cfg.DATA.COND_BETAS)
own = ds[0]
# the check of path_repre: its own first sample's camera path, made here from the saved camera, must be what the dataset gives the model
name, first = own["misc"]["seq_name"], int(own["misc"]["start_idx"]) // 3
saved = ds.motion_data[name]
raw, _ = saved_sequence_to_full_sequence(saved["aria_traj"][first : first + T].clone(), {k: (v[:1].clone() if k == "betas" else v[first : first + T].clone()) for k, v in saved["smpl_params"].items()}, ds.smpl)
floor_height = saved["floor_height"] if saved["floor_height"] != 0 else saved["kp3d"][first : first + T][:, [10, 11], 2].mean().item() - 0.02
raw[:, 2, 3] -= floor_height
print(f"camera path input made here against the dataset's, its first sample: largest difference {float((ds.normalize(path_repre(raw), 'traj') - own['misc']['traj']).abs().max()):.4f} (normalized units)", flush=True)

moulds = {task: ds.process_sample_for_task(own, task) for task in ("gen", "fore")}
model = UEM_Module.load_from_checkpoint(f"{cfg.TRAIN.EXP_PATH}/last.ckpt", cfg=cfg, map_location="cpu").to(device).eval()
FLIP = np.diag([-1.0, -1.0, 1.0])  # loop.camera_of gives right, down, forward; its camera axes are left, up, forward


def bodies(task: str, tokens: list, paths: list | None):
    """One clip per start: joints (B, 80, 22, 3) and vertices (B, 80, 10475, 3) in the clip's canonical frame.
    ``tokens``: per start the image features shown (1 for generation, 20 for forecasting); ``paths``: per start the 20 shown camera matrices."""
    batch = []
    for b in range(len(tokens)):
        sample = copy.deepcopy(moulds[task])
        sample["y"]["img_embs"] = torch.zeros_like(sample["y"]["img_embs"])
        sample["y"]["img_embs"][: len(tokens[b])] = tokens[b]
        sample["y"]["traj"] = torch.zeros_like(sample["y"]["traj"])  # zeroed so that nothing of the mould can leak
        if paths is not None:
            sample["y"]["traj"][:SHOWN] = ds.normalize(path_repre(paths[b]), "traj")
        batch.append(sample)
    size = len(batch)
    batch = careful_collate_fn(batch)
    with torch.inference_mode():
        batch["pred"]["motion"] = to_device(model.sample(to_device(batch["y"], device), size, cond_scale=cfg.TRAIN.COND_SCALE), "cpu")
    full = to_device(ds.ret_to_full_sequence(batch), "cpu")
    return np.stack([full["kp3d"][b][:, :22].numpy() for b in range(size)]).astype(np.float64), np.stack([full["verts"][b].numpy() for b in range(size)]).astype(np.float32)


to_track = lambda scan, floor: np.stack([scan[..., 0], scan[..., 2] - floor, -scan[..., 1]], axis=-1)  # noqa: E731  the scan's frame -> (x, height, z) of loop.py's tracks
hips = lambda joints: math.atan2(joints[1, 2] - joints[2, 2], joints[1, 0] - joints[2, 0])  # noqa: E731


def camera_on(joints: np.ndarray, like: np.ndarray, like_joints: np.ndarray) -> np.ndarray:
    """The camera pose (9) on a body's joints (22, 3; the track's frame), keeping the offset and turn it has in ``like`` on ``like_joints``."""
    offset = like.copy()
    offset[[0, 2]] -= like_joints[15, [0, 2]]
    pose = place(offset[None], hips(joints) - hips(like_joints), float(joints[15, 0]), float(joints[15, 2]))[0]
    pose[1] = float(np.clip(like[1] + joints[15, 1] - like_joints[15, 1], 1.0, 2.0))
    return pose


def from_scan(points: np.ndarray, camera: np.ndarray, floor: float) -> np.ndarray:
    """The inverse of blind_score.to_scan_uem."""
    f = camera[:2, 2] / np.linalg.norm(camera[:2, 2])
    turn = np.array([[-f[1], -f[0]], [f[0], -f[1]]])
    back = points.copy()
    back[..., :2] = (points[..., :2] - camera[:2, 3]) @ turn
    back[..., 2] = points[..., 2] - floor
    return back


def at_15(values: np.ndarray, times: np.ndarray, wanted: np.ndarray) -> np.ndarray:
    """Poses (n, 9) at ``times`` -> at ``wanted``, between neighbours; NaN outside."""
    result = np.stack([np.interp(wanted, times, values[:, c]) for c in range(values.shape[1])], axis=-1)
    result[(wanted < times[0] - 1e-6) | (wanted > times[-1] + 1e-6)] = np.nan
    return result


verts_out = np.lib.format.open_memmap(out / f"uem_fore{every}_verts.npy", mode="w+", dtype=np.float16, shape=(count, T, 10475, 3))
joints_out, track_out = np.zeros((count, T, 22, 3), np.float32), np.zeros((count, T + 1, 9), np.float32)
plans_out, made_out, gaps, steps = {}, None, [], []
names = [str(n) for n in starts["scene"][:count]]
for name in dict.fromkeys(names):
    rows = [i for i in range(count) if names[i] == name]
    scene, renderer = Scene(name), Wide(name)
    pose0 = [starts["pose"][i].astype(np.float64) for i in rows]
    camera0 = [camera_of(p, scene.floor) for p in pose0]
    first = token_of([starts["picture"][i] for i in rows])
    joints, verts = bodies("gen", [first[b : b + 1] for b in range(len(rows))], None)
    joints = [to_scan_uem(joints[b], camera0[b], scene.floor) for b in range(len(rows))]  # per start (80, 22, 3) in the scan
    verts = [to_scan_uem(verts[b].astype(np.float64), camera0[b], scene.floor).astype(np.float32) for b in range(len(rows))]
    track = [[p] for p in pose0]  # the camera of frame k is track[k]
    tokens = [[first[b]] for b in range(len(rows))]
    plans = [[] for _ in rows]
    ahead = [to_track(joints[b][1:], scene.floor) for b in range(len(rows))]  # the newest clip's body from the first frame not yet walked
    walked, fresh, made_at = SHOWN, SHOWN - 1, [1]
    while True:
        for b in range(len(rows)):
            plan, before, before_joints = [], track[b][-1], to_track(joints[b][len(track[b]) - 1], scene.floor)
            for now in ahead[b]:  # the camera rides on the head joint, over all that this clip has left
                plan.append(camera_on(now, before, before_joints))
                before, before_joints = plan[-1], now
            plans[b].append(np.stack(plan))
            new = plan[:fresh]
            track[b] += new
            tokens[b] += list(token_of([renderer(camera_of(p, scene.floor)) for p in new]))
        if walked >= T:
            break
        paths = []
        for b in range(len(rows)):
            shown = [camera_of(p, 0.0) for p in track[b][walked - SHOWN : walked]]
            matrices = np.stack(shown)
            matrices[:, :3, :3] = matrices[:, :3, :3] @ FLIP
            paths.append(torch.from_numpy(matrices).float())
        new_joints, new_verts = bodies("fore", [torch.stack(tokens[b][walked - SHOWN : walked]) for b in range(len(rows))], paths)
        fresh = min(every, T - walked)
        for b in range(len(rows)):
            clip_camera = camera_of(track[b][walked - SHOWN], scene.floor)
            nj = to_scan_uem(new_joints[b], clip_camera, scene.floor)
            nv = to_scan_uem(new_verts[b].astype(np.float64), clip_camera, scene.floor)
            shown_at = np.stack([camera_of(p, scene.floor)[:2, 3] for p in track[b][walked - SHOWN : walked]])
            gaps.append(np.linalg.norm(nj[:SHOWN, 15, :2] - shown_at, axis=-1))  # does it follow the path it is shown?
            shift = joints[b][walked - 1, 15, :2] - nj[SHOWN - 1, 15, :2]
            nj[..., :2] += shift
            nv[..., :2] += shift
            steps.append(np.linalg.norm(nj[SHOWN, 0, :2] - joints[b][walked - 1, 0, :2]))
            joints[b] = np.concatenate([joints[b][:walked], nj[SHOWN : SHOWN + fresh]])
            verts[b] = np.concatenate([verts[b][:walked], nv[SHOWN : SHOWN + fresh].astype(np.float32)])
            ahead[b] = to_track(nj[SHOWN:], scene.floor)
        made_at.append(walked)
        walked += fresh
    renderer.close()
    made_out = made_at
    for b, i in enumerate(rows):
        joints_out[i] = from_scan(joints[b][:T], camera0[b], scene.floor)
        verts_out[i] = from_scan(verts[b][:T].astype(np.float64), camera0[b], scene.floor).astype(np.float16)
        whole = np.stack(track[b] + track[b][-1:])[: T + 1]
        track_out[i] = whole
        made15 = [int((m - 1) * 1.5) for m in made_at]  # for blind_render.py, 15 per second: plan p's step j is the track's frame made_at[p] + 1 + j
        plans_out[i] = (np.array(made15), np.stack([at_15(plan, (m + np.arange(len(plan))) / 10, (m15 + 1 + np.arange(120)) / 15) for plan, m, m15 in zip(plans[b], made_at, made15)]),
                        at_15(whole, np.arange(T + 1) / 10, np.arange(121) / 15))
    print(f"{name}: {len(rows)} starts, {len(made_at)} looks", flush=True)
verts_out.flush()
np.savez_compressed(out / f"uem_fore{every}.npz", joints=joints_out, faces=np.asarray(ds.smpl.faces, dtype=np.int64), fps=10, track=track_out, made_at=np.array(made_out))
np.savez_compressed(out / f"uem_fore{every}_plans.npz", start=np.array(list(plans_out)), made_at=np.stack([v[0] for v in plans_out.values()]),
                    plans=np.stack([v[1] for v in plans_out.values()]).astype(np.float32), track=np.stack([v[2] for v in plans_out.values()]).astype(np.float32))
travel = np.linalg.norm(np.diff(joints_out[:, :, 0, :2], axis=1), axis=-1).sum(1)
usual = np.median(np.linalg.norm(np.diff(joints_out[:, :, 0, :2], axis=1), axis=-1))
print(f"wrote uem_fore{every}.npz; {len(made_out)} looks; pelvis travels {travel.mean():.2f} m on average in 8 s; pelvis step across a look {np.mean(steps) * 100:.1f} cm, elsewhere {usual * 100:.1f} cm (median); "
      f"head joint to the shown camera path {np.mean(gaps) * 100:.0f} cm (first shown frame {np.mean([g[0] for g in gaps]) * 100:.0f}, last {np.mean([g[-1] for g in gaps]) * 100:.0f})")
