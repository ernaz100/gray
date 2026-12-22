"""Run gray/steer.py end to end on tiny made-up data (CPU, a few minutes).

    python tests/smoke_steer.py [arguments of gray/steer.py, e.g. --head-levels frames]

The made-up world (``make``; after a "go" sentence the head walks straight ahead for the 5 s, after a "stay"
sentence it stands; only the text tells which), with a body whose pelvis is 0.3 m behind the camera. Checked after a short
training: on the moments that go, the head path generated from one frame is far closer to the recorded one than staying;
with every frame seen the pelvis is far closer than "straight under the camera" (30 cm). The run is stopped half way and resumed.
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gray.moments import FUTURE  # noqa: E402


def make(folder: Path, recordings: int = 40, sentences: int = 14) -> dict[str, Path]:
    rng = np.random.default_rng(0)
    paths = {name: folder / name for name in ("tracks", "images", "cache")}
    rows = {key: [] for key in ("sequence", "sentence", "now", "reach", "going", "held")}
    word = rng.choice([-1.0, 1.0], size=768)  # "go" is this pattern, "stay" its negative
    view = rng.normal(size=384)  # every frame looks the same, so the images cannot be used to tell moments apart
    for r in range(recordings):
        name = f"recording{r}"
        yaw = rng.uniform(0, 2 * np.pi)
        ahead, right = np.array([-np.sin(yaw), 0.0, np.cos(yaw)]), np.array([np.cos(yaw), 0.0, np.sin(yaw)])
        axes = np.stack([np.cross(right, ahead), right, ahead], axis=1)  # camera axes in columns
        goes = rng.random(sentences) < 0.5
        count = 60 + sentences * FUTURE + 40
        position = np.zeros((count, 3))
        position[:, 1] = 1.6
        for s in range(sentences):
            begin = 60 + s * FUTURE
            if goes[s]:
                position[begin + 1 :] += ahead / 15 * np.minimum(np.arange(1, count - begin), FUTURE)[:, None]
            for key, value in (("sequence", name), ("sentence", s), ("now", begin), ("reach", 5.0 * goes[s]), ("going", goes[s]), ("held", r % 4 == 0)):
                rows[key].append(value)
        pose = np.concatenate([position, np.tile(np.concatenate([axes[0], axes[1]]), (count, 1))], axis=1).astype(np.float32)
        for path in paths.values():
            (path / name).mkdir(parents=True, exist_ok=True)
        np.savez(paths["tracks"] / f"{name}.npz", pose=pose, floor=np.zeros(count, np.float32), valid=np.ones(count, bool),
                 sentences=np.array([[60 + s * FUTURE, 60 + (s + 1) * FUTURE] for s in range(sentences)], dtype=np.int32))
        np.save(paths["images"] / name / "dino.npy", (view + 0.01 * rng.normal(size=(count, 384))).astype(np.float16))
        tokens = rng.normal(size=(sentences, 77, 768)) * 0.1 + np.where(goes, 1.0, -1.0)[:, None, None] * word
        np.save(paths["cache"] / name / "text_tokens.npy", tokens.astype(np.float16))
        np.save(paths["cache"] / name / "text_lengths.npy", rng.integers(4, 12, size=sentences).astype(np.int16))
    total = len(rows["now"])
    np.savez(folder / "moments.npz", **{key: np.array(value) for key, value in rows.items()}, subset=np.ones(total, bool), walk=np.array(rows["going"]),
             destination=np.array([""] * total), has_map=np.zeros(total, bool), floor=np.full(total, np.nan), wall=np.full(total, np.nan))
    return paths


def main() -> None:
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        paths = make(folder)
        rng = np.random.default_rng(1)
        (folder / "body").mkdir()
        for path in sorted(paths["tracks"].glob("*.npz")):
            pose = np.load(path)["pose"]
            ahead = np.stack([pose[:, 3:6], pose[:, 6:9], np.cross(pose[:, 3:6], pose[:, 6:9])], axis=1)[:, :, 2]  # where the camera looks
            speed = np.linalg.norm(np.diff(pose[:, :3], axis=0, prepend=pose[:1, :3]), axis=1) * 15
            latent = np.zeros((len(pose), 32), dtype=np.float32)
            latent[:, 0] = np.sin(np.arange(len(pose)) * 0.8) * (speed > 0.1)
            np.savez(folder / "body" / path.name, latent=latent, pelvis=(pose[:, :3] - 0.3 * ahead).astype(np.float32),
                     yaw=(-np.arctan2(ahead[:, 0], ahead[:, 2])).astype(np.float32), valid=np.ones(len(pose), bool))
            grids = folder / "grids" / path.stem
            grids.mkdir(parents=True)
            np.save(grids / "rows.npy", (np.arange(len(pose)) % 4).astype(np.int32))
            np.save(grids / "patches.npy", rng.normal(size=(4, 49, 384)).astype(np.float16))
        out = folder / "run"
        base = [sys.executable, "-m", "gray.steer", "--moments", str(folder / "moments.npz"), "--tracks", str(paths["tracks"]), "--images", str(paths["images"]),
                "--cache", str(paths["cache"]), "--body", str(folder / "body"), "--patches", str(folder / "grids"), "--save-dir", str(out), "--resume",
                "--eval-every", "800", "--save-every", "100", "--val-moments", "64", "--batch-size", "32", "--width", "96", "--layers", "2", "--heads", "4",
                "--warmup", "100", "--lr", "1e-3", "--sample-steps", "8", "--workers", "0", *sys.argv[1:]]
        for steps in ("800", "1600"):
            subprocess.run(base + ["--steps", steps], check=True, cwd=ROOT)
        log = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
        assert [entry["step"] for entry in log] == [800, 1600], log
        r = log[-1]
        print({key: round(value, 2) for key, value in r.items()})
        assert r["one_going_head_cm"] < 0.5 * r["one_going_stay_cm"], "the head path from one frame does not follow the text"
        assert r["some_going_head_cm"] < 0.5 * r["some_going_stay_cm"], "the head path from 30 frames is no better than staying"
        assert r["all_pelvis_cm"] < 0.5 * r["all_under_camera_cm"], "the body is not placed along the head path"
        print("ok")


if __name__ == "__main__":
    main()
