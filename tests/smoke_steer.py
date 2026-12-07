"""Run gray/steer.py end to end on tiny made-up data (CPU, a few minutes).

    python tests/smoke_steer.py

The made-up world of tests/smoke_head.py (after a "go" sentence the head walks straight ahead for the 5 s, after a "stay"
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
from tests.smoke_head import make  # noqa: E402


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
                "--warmup", "100", "--lr", "1e-3", "--sample-steps", "8", "--workers", "0"]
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
