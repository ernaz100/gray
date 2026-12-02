"""Blind baselines in Replica, step 2b (UniEgoMotion's environment, run from its code folder): the released model, given the first view.

    cd local/uniegomotion && PYTHONPATH=. ../env-uem/bin/python <repo>/replica/blind_uem.py --out <runs/blind> \
        CONFIG ./config/uem.yaml TRAIN.EXP_PATH ./exp/uem_v4b_dinov2/ MODEL.CKPT_PATH last_ckpt DATA.DATA_DIR <data/ee4d>

Its generation task as eval/save_uem_preds.py runs it: the DINOv2 class token of the first picture is the only thing shown
(every later image and the whole camera path are masked), and 8 s (80 frames at 10 per second) come out. A validation
sample of its own data is the mould the picture is put into; nothing else of that sample reaches the model.

Writes uem.npz (joints (N, 80, 22, 3) and faces) and uem_verts.npy ((N, 80, 10475, 3) f16), both in its canonical frame:
z up, the floor at 0, the first camera above the origin looking along -y. blind_score.py puts them into the scan.
"""
import copy
import sys
from pathlib import Path

import numpy as np
import torch

out = Path(sys.argv[sys.argv.index("--out") + 1])
del sys.argv[sys.argv.index("--out") : sys.argv.index("--out") + 2]
sys.argv += ["TRAIN.ONLY_VALIDATE", "True", "TRAIN.EVAL_TASK", "gen"]

from PIL import Image  # noqa: E402

from config.defaults import get_cfg  # noqa: E402
from dataset.ee4d_motion_dataset import EE4D_Motion_Dataset, careful_collate_fn  # noqa: E402
from module.uem_module import UEM_Module  # noqa: E402
from utils.torch_utils import to_device  # noqa: E402

device = torch.device("cuda")
torch.manual_seed(0)
cfg = get_cfg()
starts = np.load(out / "starts.npz")
pictures = np.stack([np.asarray(Image.fromarray(p).resize((336, 336), Image.LANCZOS)) for p in starts["picture"]])
dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vitl14_reg").to(device).eval()
mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
with torch.inference_mode():
    tokens = torch.cat([dino.forward_features((torch.from_numpy(part).to(device).permute(0, 3, 1, 2).float() / 255.0 - mean) / std)["x_norm_clstoken"].float().cpu()
                        for part in np.array_split(pictures, 8)])
del dino
ds = EE4D_Motion_Dataset(data_dir=cfg.DATA.DATA_DIR, split="val", repre_type=cfg.DATA.REPRE_TYPE, cond_img_feat=cfg.DATA.COND_IMG_FEAT, cond_traj=cfg.DATA.COND_TRAJ,
                         window=cfg.DATA.WINDOW, img_feat_type=cfg.DATA.IMG_FEAT_TYPE, cond_betas=cfg.DATA.COND_BETAS)
mould = ds.process_sample_for_task(ds[0], "gen")
own = mould["y"]["img_embs"][0]
print("feature of its own first frame: norm", float(own.norm()), "ours:", float(tokens.norm(dim=-1).mean()), "cosine to ours (mean)", float(torch.nn.functional.cosine_similarity(tokens, own[None]).mean()), flush=True)
model = UEM_Module.load_from_checkpoint(f"{cfg.TRAIN.EXP_PATH}/last.ckpt", cfg=cfg, map_location="cpu").to(device).eval()
count = len(tokens)
verts = np.lib.format.open_memmap(out / "uem_verts.npy", mode="w+", dtype=np.float16, shape=(count, 80, 10475, 3))
joints = np.zeros((count, 80, 22, 3), np.float32)
for first in range(0, count, 72):
    batch = []
    for row in range(first, min(first + 72, count)):
        sample = copy.deepcopy(mould)
        sample["y"]["img_embs"] = torch.zeros_like(sample["y"]["img_embs"])
        sample["y"]["img_embs"][0] = tokens[row]
        sample["y"]["traj"] = torch.zeros_like(sample["y"]["traj"])  # masked for this task; zeroed so that nothing of the mould can leak
        batch.append(sample)
    size = len(batch)
    batch = careful_collate_fn(batch)
    with torch.inference_mode():
        batch["pred"]["motion"] = to_device(model.sample(to_device(batch["y"], device), size, cond_scale=cfg.TRAIN.COND_SCALE), "cpu")
    full = to_device(ds.ret_to_full_sequence(batch), "cpu")
    for b in range(size):
        joints[first + b] = full["kp3d"][b][:, :22].numpy()
        verts[first + b] = full["verts"][b].numpy().astype(np.float16)
    print(f"{first + size} of {count}", flush=True)
verts.flush()
np.savez_compressed(out / "uem.npz", joints=joints, faces=np.asarray(ds.smpl.faces, dtype=np.int64), fps=10)
travel = np.linalg.norm(np.diff(joints[:, :, 0, :2], axis=1), axis=-1).sum(1)
print(f"wrote uem.npz; pelvis travels {travel.mean():.2f} m on average in 8 s, {np.median(travel):.2f} m median; lowest joint {joints[..., 2].min(axis=(1, 2)).mean():.2f} m; first head at {joints[:, 0, 15].mean(0).round(2)}")
