"""The same kind of object in Nymeria and in Replica: how alike do DINOv3 and V-JEPA 2 find the two pictures?

    env/bin/python same_object.py candidates --out runs/same_object      # pictures to choose from, with contact sheets
    env/bin/python same_object.py compare --out runs/same_object         # needs picks.json (same_object_picks.json is the one used)

Candidates. Nymeria: moments whose sentence names the object as where the person goes (moments.npz, destination), the
pinhole view 2 s into the sentence. Replica: for every object of the class a camera at head height on walkable floor,
1.5 to 2.5 m away, looking at the object's centre. Neither guarantees that the object is in the picture, so the pictures
used are chosen by eye from the sheets (picks.json).

Compare. Each picture is encoded as the models are given it: DINOv3 ViT-S/16 class token (224), and V-JEPA 2 ViT-L of
a clip that repeats the picture 16 times (256), averaged over its tokens. Reported per encoder: the cosine between
Nymeria and Replica pictures of the same class and of different classes, and how often the nearest Replica picture of
a Nymeria picture shows the same class (and the reverse), raw and after subtracting each data set's mean feature.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from paths import DATA as D, LOCAL as L, REPO

sys.path.insert(0, str(REPO))

# class -> the destinations of Nymeria's sentences that mean it, and Replica's class names
CLASSES = {
    "table": (("table", "center table", "dining table", "coffee table"), ("table",)),
    "sofa": (("sofa", "couch"), ("sofa",)),
    "bed": (("bed",), ("bed",)),
    "door": (("door", "bedroom door", "front door"), ("door",)),
    "kitchen counter": (("kitchen counter", "countertop", "counter"), ("countertop",)),
    "refrigerator": (("refrigerator", "fridge"), ("refrigerator",)),
    "sink": (("sink", "kitchen sink"), ("sink",)),
    "stairs": (("stairs", "staircase"), ("stair",)),
    "chair": (("chair",), ("chair",)),
}
PER_CLASS = 40


def sheet(pictures: np.ndarray, labels: list[str], path: Path, wide: int = 8, side: int = 224) -> None:
    high = math.ceil(len(pictures) / wide)
    out = Image.new("RGB", (wide * side, high * side), "white")
    draw = ImageDraw.Draw(out)
    for i, (picture, label) in enumerate(zip(pictures, labels)):
        x, y = (i % wide) * side, (i // wide) * side
        out.paste(Image.fromarray(picture).resize((side, side), Image.LANCZOS), (x, y))
        draw.rectangle([x, y, x + 9 * len(label) + 6, y + 18], fill="black")
        draw.text((x + 3, y + 3), label, fill="white")
    out.save(path, quality=88)


def nymeria(out: Path) -> None:
    from gray.seen import Seen

    m = np.load(D / "moments/moments.npz")
    have = sorted(p.name for p in (D / "videos").iterdir() if (p / "preview_rgb.mp4").exists())
    seen, rng = Seen(D / "videos", D / "lens.json"), np.random.default_rng(0)
    pictures, kinds, sequences, frames = [], [], [], []
    for kind, (said, _) in CLASSES.items():
        rows = np.flatnonzero(np.isin(m["sequence"], have) & np.isin(m["destination"], said))
        for r in rng.permutation(rows)[:PER_CLASS]:
            name, frame = str(m["sequence"][r]), int(m["now"][r]) + 30
            try:
                pictures.append(seen.view(name, frame, side=448))
            except Exception as error:  # a frame past the end of the video
                print("no picture", name, frame, type(error).__name__)
                continue
            kinds.append(kind), sequences.append(name), frames.append(frame)
        print("nymeria", kind, kinds.count(kind), "of", len(rows), flush=True)
    np.savez_compressed(out / "nymeria.npz", picture=np.stack(pictures), kind=np.array(kinds), sequence=np.array(sequences), frame=np.array(frames))


def replica(out: Path) -> None:
    from blind_starts import Wide
    from loop import Scene

    rng = np.random.default_rng(0)
    pictures, kinds, scenes = [], [], []
    for name in sorted(p.stem for p in (D / "replica_hab").glob("*.npz")):
        scene, renderer = Scene(name), None
        rows, cols = np.nonzero(scene.main & (scene.clear >= 0.3))
        floor = scene.origin + (np.stack([cols, rows], axis=-1) + 0.5) * scene.cell
        for kind, (_, names) in CLASSES.items():
            which = np.isin(scene.names, names)
            for centre, size, turn in zip(scene.centres[which], scene.sizes[which], scene.turns[which]):
                a = 2 * math.atan2(turn[2], turn[3])
                at = np.array([math.cos(a) * centre[0] - math.sin(a) * centre[1], math.sin(a) * centre[0] + math.cos(a) * centre[1], centre[2]])
                away = np.linalg.norm(floor - at[:2], axis=-1) - float(np.hypot(*size[:2])) / 2
                spots = floor[(away >= 1.5) & (away <= 2.5)]
                for spot in spots[rng.permutation(len(spots))[:2]]:
                    eye = np.array([spot[0], spot[1], scene.floor + 1.6])
                    forward = (at - eye) / np.linalg.norm(at - eye)
                    right = np.cross(forward, [0.0, 0.0, 1.0])
                    right /= np.linalg.norm(right)
                    camera = np.eye(4)
                    camera[:3, 0], camera[:3, 1], camera[:3, 2], camera[:3, 3] = right, np.cross(forward, right), forward, eye
                    renderer = renderer or Wide(name)
                    pictures.append(np.asarray(Image.fromarray(renderer(camera)).resize((448, 448), Image.LANCZOS)))
                    kinds.append(kind), scenes.append(name)
        if renderer:
            renderer.close()
        print("replica", name, len(pictures), flush=True)
    np.savez_compressed(out / "replica.npz", picture=np.stack(pictures), kind=np.array(kinds), scene=np.array(scenes))


def candidates(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    nymeria(out)
    replica(out)
    for source in ("nymeria", "replica"):
        d = np.load(out / f"{source}.npz")
        for kind in CLASSES:
            rows = np.flatnonzero(d["kind"] == kind)
            if len(rows):
                sheet(d["picture"][rows], [str(r) for r in rows], out / f"sheet-{source}-{kind.replace(' ', '-')}.jpg")


@torch.no_grad()
def encode(pictures: np.ndarray, device: str = "cuda") -> dict[str, torch.Tensor]:
    """(N, 448, 448, 3) u8 -> per encoder (N, width)."""
    from transformers import AutoModel

    sys.path.insert(0, str(L / "dinov3"))
    from dinov3.hub.backbones import dinov3_vits16

    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    small = lambda side: torch.from_numpy(np.stack([np.asarray(Image.fromarray(p).resize((side, side), Image.LANCZOS)) for p in pictures]))
    out = {"DINOv3 class token": [], "DINOv3 patch mean": [], "V-JEPA 2 still clip": []}
    backbone = dinov3_vits16(weights=str(D / "weights/dinov3_vits16.pth")).to(device).eval()
    for part in torch.split(small(224), 64):
        f = backbone.forward_features((part.to(device).permute(0, 3, 1, 2).float() / 255 - mean) / std)
        out["DINOv3 class token"].append(f["x_norm_clstoken"].float().cpu())
        out["DINOv3 patch mean"].append(f["x_norm_patchtokens"].float().mean(1).cpu())
    del backbone
    video = AutoModel.from_pretrained("facebook/vjepa2-vitl-fpc64-256", torch_dtype=torch.float32).to(device).eval()
    for part in torch.split(small(256), 8):
        frames = ((part.to(device).permute(0, 3, 1, 2).float() / 255 - mean) / std)[:, None].expand(-1, 16, -1, -1, -1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tokens = video(pixel_values_videos=frames, skip_predictor=True).last_hidden_state.float()
        out["V-JEPA 2 still clip"].append(tokens.mean(1).cpu())
    return {k: torch.cat(v) for k, v in out.items()}


def compare(out: Path) -> None:
    picks = json.loads((out / "picks.json").read_text())
    data = {s: np.load(out / f"{s}.npz") for s in ("nymeria", "replica")}
    rows = {s: np.array([r for kind in CLASSES for r in picks[s].get(kind, [])]) for s in data}
    kinds = {s: np.array([kind for kind in CLASSES for _ in picks[s].get(kind, [])]) for s in data}  # the class is what the eye saw, not the candidate's
    features = {s: encode(data[s]["picture"][rows[s]]) for s in data}
    same = torch.from_numpy(kinds["nymeria"][:, None] == kinds["replica"][None])
    result = {"classes": {k: [int((kinds["nymeria"] == k).sum()), int((kinds["replica"] == k).sum())] for k in CLASSES if (kinds["nymeria"] == k).any()}, "encoders": {}}
    used = list(result["classes"])
    print("pictures (Nymeria, Replica):", result["classes"], "\n")
    unit = torch.nn.functional.normalize
    for name in features["nymeria"]:
        for centred in (False, True):
            a, b = features["nymeria"][name], features["replica"][name]
            if centred:
                a, b = a - a.mean(0), b - b.mean(0)
            a, b = unit(a, dim=-1), unit(b, dim=-1)
            across = a @ b.T
            hit_n = (torch.from_numpy(kinds["replica"][across.argmax(1).numpy()] == kinds["nymeria"])).float()
            hit_r = (torch.from_numpy(kinds["nymeria"][across.argmax(0).numpy()] == kinds["replica"])).float()
            draws = np.random.default_rng(0)
            boot = []
            for _ in range(1000):
                i, j = draws.integers(len(a), size=len(a)), draws.integers(len(b), size=len(b))
                part, mask = across[i][:, j], same[i][:, j]
                boot.append(float(part[mask].mean() - part[~mask].mean()))
            # per class: the mean of its Nymeria pictures against the mean of each class's Replica pictures
            table = torch.stack([torch.stack([across[torch.from_numpy(kinds["nymeria"] == p)][:, torch.from_numpy(kinds["replica"] == q)].mean() for q in used]) for p in used])
            off = lambda x: x[~torch.eye(len(x), dtype=torch.bool)]
            entry = {"same_class": float(across[same].mean()), "other_class": float(across[~same].mean()),
                     "gap": float(across[same].mean() - across[~same].mean()), "gap_95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                     "within_nymeria": float(off(a @ a.T).mean()), "within_replica": float(off(b @ b.T).mean()), "across": float(across.mean()),
                     "nearest_nymeria_to_replica": float(hit_n.mean()), "nearest_replica_to_nymeria": float(hit_r.mean()),
                     "class_means_right": float((table.argmax(1) == torch.arange(len(used))).float().mean()), "table": table.tolist()}
            result["encoders"][name + (", centred" if centred else "")] = entry
            print(f"{name + (', each data set centred' if centred else ''):45s} same class {entry['same_class']:.3f}  other class {entry['other_class']:.3f}  "
                  f"gap {entry['gap']:.3f} ({entry['gap_95'][0]:.3f} to {entry['gap_95'][1]:.3f})  nearest shows the class: Nymeria->Replica {entry['nearest_nymeria_to_replica']:.0%}, "
                  f"Replica->Nymeria {entry['nearest_replica_to_nymeria']:.0%}  class means right {entry['class_means_right']:.0%}  "
                  f"| within Nymeria {entry['within_nymeria']:.3f}, within Replica {entry['within_replica']:.3f}, across {entry['across']:.3f}", flush=True)
    chance = float(np.mean([(kinds["replica"] == k).mean() for k in kinds["nymeria"]]))
    result["chance_nymeria_to_replica"] = chance
    print(f"\nchance for the nearest picture, Nymeria->Replica: {chance:.0%}")
    (out / "same_object.json").write_text(json.dumps(result, indent=1))
    np.savez(out / "used.npz", **{f"{s}_{k}": v for s in data for k, v in (("picture", data[s]["picture"][rows[s]]), ("kind", kinds[s]))})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("stage", choices=("candidates", "compare"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    {"candidates": candidates, "compare": compare}[args.stage](args.out)
