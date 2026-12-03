"""Prompt the chain around in a Replica scene: a page in the browser, the models and Replica's renderer behind it (torch env).

    env/bin/python viewer.py            # then open http://127.0.0.1:8772/

The page shows the scan from outside (vertex colours, ceiling cut away) with the generated body in it, and beside it what
the head camera shows (Replica's renderer, full textures): the only pictures the models get. Put the head somewhere on the
floor, write a sentence, press Go. Then, every second, as loop.py: gray/head.py plans the head path of the next 5 s from the
frames so far (up to 2 s) and the sentence (4 steps, half the starting noise), and the first second of the plan is walked
frame by frame, each frame drawn from where the head got to. The sentence may be changed while it walks; the next plan
reads the new one.

The body (gray/motion.py, 4 steps, noise 0.3) is generated after each walked second, along the head path of that second
and the rest of the plan, with its own last 2 s as the past (none in the first second), and the first second of it is
shown. It is for looking at: nothing of the body goes back into the planner.

Steps into something (scene geometry 0.3 to 1.5 m above the floor) or off the floor people can stand on: ``slide`` takes
the part along the obstacle, ``stay`` turns but stays, ``through`` walks as planned (as blind_ours.py).

With ``--compare`` (default: compare-v2 if it is there) the comparator's surprise of each second is shown: what the camera
showed against what was expected along the planned second. "Another plan" (the button, or when the surprise is above a
level) is the remedy of loop.py --pivot: of 8 plans drawn with full noise, the one that ends furthest from where the last
would have ended.

Runs on one GPU next to the renderer (about 3 GB with a scene loaded). Listens on this machine only unless --host is given.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import torch
from PIL import Image
from scipy import ndimage

from blind_ours import root_to_world
from blind_starts import SIZE, Wide
from loop import PHRASE, RATE, Scene, camera_of, heading, place, upright_starts
from paths import LOCAL as L, REPO

D = L / "data"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(L / "dinov3"))
sys.path.insert(0, str(L / "steer"))
from gray import compare, frames, head, motion  # noqa: E402
from gray.moments import FUTURE, HISTORY  # noqa: E402
from gray.scene_worker import Mesh, Text, about_up  # noqa: E402

NOW = HISTORY - 1
BLEND = 10  # frames (of 30 per second) over which the body of a new second is joined to the last
CLEAR = 0.25  # metres from the nearest obstacle that a start keeps
PAGE = Path(__file__).with_name("viewer.html")


def to_page(points: np.ndarray) -> np.ndarray:
    """The scan's (x, y, z up) -> the page's (x, height, z): the track's frame with the floor's height added."""
    points = np.asarray(points)
    return np.stack([points[..., 0], points[..., 2], -points[..., 1]], axis=-1)


def jpeg(picture: np.ndarray) -> str:
    buffer = io.BytesIO()
    Image.fromarray(picture).save(buffer, "JPEG", quality=85)
    return base64.b64encode(buffer.getvalue()).decode()


def packed_scan(name: str) -> bytes:
    """mesh.ply for the page: counts (2 u32), lowest corner and extent (6 f32), positions as u16 of the extent, colours u8, quads u32."""
    with open(D / "replica" / name / "mesh.ply", "rb") as f:
        counts = {}
        while True:
            line = f.readline().decode().strip()
            if line.startswith("element"):
                counts[line.split()[1]] = int(line.split()[2])
            if line == "end_header":
                break
        points = np.fromfile(f, dtype=np.dtype([("p", "<f4", 3), ("n", "<f4", 3), ("c", "u1", 3)]), count=counts["vertex"])
        faces = np.fromfile(f, dtype=np.dtype([("n", "u1"), ("v", "<i4", 4)]), count=counts["face"])
    assert (faces["n"] == 4).all(), "the scan is expected to be all quads"
    position = to_page(points["p"])
    low, extent = position.min(0), np.maximum(np.ptp(position, axis=0), 1e-6)
    colours = points["c"].tobytes()
    return b"".join([np.array([counts["vertex"], counts["face"]], "<u4").tobytes(), np.concatenate([low, extent]).astype("<f4").tobytes(),
                     np.round((position - low) / extent * 65535).astype("<u2").tobytes(), b"\0" * ((-counts["vertex"] * 6) % 4),
                     colours, b"\0" * ((-len(colours)) % 4), faces["v"].astype("<u4").tobytes()])


class Chain:
    """The models, and one episode at a time."""

    def __init__(self, head_run: Path, body_run: Path, compare_run: Path | None, device: str = "cuda") -> None:
        from data.nymeria import to_actionplan as ap
        from dinov3.hub.backbones import dinov3_vits16
        from egoprimo.codec import MotionCodec

        self.device, self.ap, self.lock = device, ap, threading.Lock()
        self.planner, self.head_mean, self.head_std, _config = head.load(head_run, device)
        self.body_model, self.stats, _ = motion.load(body_run, device)
        self.comparator, self.scale = compare.load(compare_run, device)[:2] if compare_run else (None, None)
        self.codec, self.mesh = MotionCodec().to(device), Mesh(ap.MODEL, ap.rodrigues)
        self.backbone = dinov3_vits16(weights=str(D / "weights/dinov3_vits16.pth")).to(device).eval()
        self.words = Text(device, D / "clip")
        self.norm_mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.norm_std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        self.runs = " + ".join(p.name for p in (head_run, body_run, compare_run) if p)
        real = upright_starts()
        pitch = -np.degrees(np.arcsin(np.clip(real[:, 8], -1, 1)))
        self.stance = real[np.argmin(np.abs(real[:, 1] - np.median(real[:, 1])) + np.abs(pitch - np.median(pitch)) / 50)].astype(np.float64)  # an ordinary recorded head pose
        self.scene: Scene | None = None
        self.renderer: Wide | None = None
        self.sentences: dict[str, torch.Tensor] = {}
        self.episode = 0
        self.track: list[np.ndarray] = []

    # ---- the scene

    def open(self, name: str) -> None:
        if self.scene is not None and self.scene.name == name:
            return
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
        self.scene, self.track = None, []
        scene = Scene(name)
        scene.start_ok = scene.free & scene.main & (scene.clear >= CLEAR)
        scene.snap = ndimage.distance_transform_edt(~scene.start_ok, return_indices=True)[1]  # per cell, the nearest cell a start may be in
        self.renderer, self.scene = Wide(name), scene

    def describe(self) -> dict:
        scene = self.scene
        free = np.zeros(scene.free.shape + (4,), np.uint8)
        free[scene.free] = (60, 170, 90, 70)
        buffer = io.BytesIO()
        Image.fromarray(free[::-1]).save(buffer, "PNG")  # the top row is the largest y of the scan, the smallest z of the page
        kinds = [k for k in PHRASE if (scene.names == k).any()]
        high = scene.origin + np.array(scene.free.shape[::-1]) * scene.cell
        return {"scene": scene.name, "floor": scene.floor, "objects": [PHRASE[k] for k in kinds], "free_png": base64.b64encode(buffer.getvalue()).decode(),
                "free_box": [float(scene.origin[0]), float(-high[1]), float(high[0]), float(-scene.origin[1])]}  # x and z of the page: low, high

    # ---- an episode

    def encode(self, pictures: list[np.ndarray]) -> tuple[torch.Tensor, torch.Tensor]:
        """Pictures (224, 224, 3) f32 0..255 -> class tokens (N, 384), grids (N, 49, 384)."""
        with torch.no_grad():
            f = self.backbone.forward_features((torch.from_numpy(np.stack(pictures)).to(self.device).permute(0, 3, 1, 2) / 255 - self.norm_mean) / self.norm_std)
        grid = torch.nn.functional.avg_pool2d(f["x_norm_patchtokens"].float().reshape(-1, 14, 14, 384).permute(0, 3, 1, 2), 2).flatten(2).permute(0, 2, 1)
        return f["x_norm_clstoken"].float(), grid

    def look(self, pose: np.ndarray) -> tuple[np.ndarray, str]:
        """What the camera shows from a head pose: for the models (224, the 4 x 4 mean as loop.py) and for the page (448, JPEG)."""
        shot = self.renderer(camera_of(pose, self.scene.floor)).astype(np.float32)
        fine = SIZE // 224
        return shot.reshape(224, fine, 224, fine, 3).mean((1, 3)), jpeg(shot.reshape(448, SIZE // 448, 448, SIZE // 448, 3).mean((1, 3)).astype(np.uint8))

    def camera(self, pose: np.ndarray) -> list[float]:
        """Position and view direction of the camera on the page."""
        matrix = camera_of(pose, self.scene.floor)
        return [round(float(v), 4) for v in np.concatenate([to_page(matrix[:3, 3]), to_page(matrix[:3, 2])])]

    def put(self, x: float | None, z: float | None, forward: tuple[float, float] | None, seed: int) -> dict:
        """Start an episode with the head above (x, z) of the page looking along ``forward`` (x, z); without a place, somewhere at random."""
        scene = self.scene
        rng = np.random.default_rng([seed, self.episode])
        if x is None:
            rows, cols = np.nonzero(scene.start_ok & (scene.clear >= 0.5))
            pick = rng.integers(len(rows))
            row, col = int(rows[pick]), int(cols[pick])
        else:
            row, col = scene.cell_of(np.array([x, -z]))
            row, col = int(np.clip(row, 0, scene.free.shape[0] - 1)), int(np.clip(col, 0, scene.free.shape[1] - 1))
            row, col = (int(v) for v in scene.snap[:, row, col])
        xy = scene.origin + (np.array([col, row]) + 0.5) * scene.cell
        yaw = math.atan2(-forward[0], forward[1]) if forward and math.hypot(*forward) > 1e-6 else float(rng.uniform(0, 2 * math.pi))
        pose = place(self.stance[None], yaw, xy[0], -xy[1])[0]
        self.episode += 1
        self.track, self.body, self.second, self.last_end, self.pivot = [pose], [], 0, None, False
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        self.again = torch.Generator(device=self.device).manual_seed(seed + 1)
        small, shown = self.look(pose)
        token, grid = self.encode([small])
        self.tokens, self.grids = [token[0]], [grid[0]]
        return {"episode": self.episode, "camera": self.camera(pose), "picture": shown, "moved": x is not None and float(np.hypot(xy[0] - x, -xy[1] - z)) > 0.1}

    def text(self, sentence: str) -> torch.Tensor:
        if sentence not in self.sentences:
            self.sentences[sentence] = self.words(sentence) if sentence else torch.zeros(1, 768, device=self.device)
        return self.sentences[sentence]

    def step(self, sentence: str, refused: str, noise: float, level: float | None, other: bool) -> dict:
        """One second: plan 5 s, walk the first, generate the body along it."""
        began = time.time()
        scene, device, track = self.scene, self.device, self.track
        text = self.text(sentence)
        known = min(len(track), HISTORY)
        past = np.stack(track[-known:])
        past = np.concatenate([np.repeat(past[:1], HISTORY - known, 0), past])
        image = torch.stack(self.tokens[-known:])
        image = torch.cat([image[:1].expand(HISTORY - known, -1), image])
        pose = torch.from_numpy(np.concatenate([past, np.repeat(past[-1:], FUTURE, 0)]).astype(np.float32)).to(device)
        batch = {"pose": pose[None], "image": image[None], "patches": self.grids[-1][None], "text": text[None],
                 "text_valid": torch.full((1, text.shape[0]), bool(sentence), dtype=torch.bool, device=device)}
        before = track[-1]
        back = lambda plan: place(plan, heading(before), before[0], before[2])  # noqa: E731
        pivoted = (other or self.pivot) and self.last_end is not None
        with torch.no_grad():
            if pivoted:  # another plan: of several drawn with full noise, the one that ends furthest from where the last one would have
                many = {key: value.expand(8, *value.shape[1:]) for key, value in batch.items()}
                drawn = head.sample(self.planner, many, self.head_mean, self.head_std, 4, self.again, amp=True, history=known, temperature=1.0, poses=True).cpu().numpy().astype(np.float64)
                plan = max((back(d) for d in drawn), key=lambda d: float(np.hypot(*(d[-1, [0, 2]] - self.last_end))))
            else:
                plan = back(head.sample(self.planner, batch, self.head_mean, self.head_std, 4, self.generator, amp=True, history=known, temperature=noise, poses=True)[0].cpu().numpy().astype(np.float64))
        self.last_end = plan[-1, [0, 2]].copy()
        held, small, shown = 0, [], []
        for step in range(RATE):
            move = plan[step, [0, 2]] - (plan[step - 1, [0, 2]] if step else before[[0, 2]])
            now = plan[step].copy()
            if refused != "through":
                target, how = scene.step(track[-1][[0, 2]], move, refused == "slide")
                held += how != "free"
                now[[0, 2]] = target
            now[1] = float(np.clip(now[1], 1.0, 2.0))
            track.append(now)
            a, b = self.look(now)
            small.append(a)
            shown.append(b)
        token, grid = self.encode(small)
        surprise = None
        if self.comparator is not None:  # what the plan expected of this second, against what the camera showed
            both = torch.from_numpy(np.concatenate([past, plan])[None].astype(np.float32)).to(device)
            with torch.no_grad():
                expected, variance, _ = compare.predict(self.comparator, batch | {"pose": both, "target": token.new_zeros(1, FUTURE, token.shape[-1])}, self.scale, known, amp=True)
            error = (expected[:, :RATE] - (token - self.scale["image_mean"]) / self.scale["image_std"]) ** 2
            surprise = round(float((error[0] / variance[0, :RATE]).mean()), 3)
        self.pivot = level is not None and surprise is not None and surprise > level

        # the body along the walked second and the rest of the plan, anchored at the pose before the second
        taken = np.concatenate([np.stack(track[-RATE:]), plan[RATE:]])
        own = dict(batch, pose=torch.from_numpy(np.concatenate([past, taken])[None].astype(np.float32)).to(device))
        have = min(len(self.body), HISTORY)
        if have:
            before_body = torch.stack(self.body[-have:])
            before_body = torch.cat([before_body[:1].expand(HISTORY - have, -1), before_body])
            own["body"] = torch.cat([before_body, before_body[-1:].expand(FUTURE, -1)])[None]
        else:
            own["body"] = torch.zeros(1, HISTORY + FUTURE, 36, device=device)
            own["body"][..., 35] = 1.0
        own["body_known"] = torch.full((1,), bool(have), dtype=torch.bool, device=device)
        with torch.no_grad():
            drawn = motion.sample(self.body_model, own, self.stats, 4, self.generator, True, bool(have), 0.3, history=min(known, have) if have else 1)
            anchor = torch.from_numpy(before[None].astype(np.float32)).to(device)
            world = root_to_world(drawn[..., 32:], anchor)
            self.body += list(torch.cat([drawn[0, :RATE, :32], world[0, :RATE]], dim=-1))
            # decoded with the 2 s before in front, which the decoder needs as context
            whole = (torch.cat([motion.body_anchored(own)[:, :HISTORY], drawn], dim=1) if have else drawn).float()
            smpl = self.ap.streamer272_to_smpl(self.codec.decode_with_root(whole[..., :32], whole[..., 32:]).cpu())
        start = whole[0, 0, 32:].cpu()
        skin = about_up(self.mesh.skin(smpl["poses"][0].double().numpy(), smpl["joints"][0, :, 0].double().numpy()), float(torch.atan2(start[2], start[3])), *start[:2].tolist())
        lead = 2 * HISTORY if have else 0
        skin = about_up(skin, heading(before), float(before[0]), float(before[2]))
        skin[..., 1, 3] += scene.floor
        if have:  # each second is decoded on its own: what the last frame shown differs by from the same frame decoded now is faded out over BLEND frames
            skin[lead : lead + BLEND] += (self.shown - skin[lead - 1]) * (1 - np.arange(1, BLEND + 1) / (BLEND + 1))[:, None, None, None]
        skin = skin[lead : lead + 2 * RATE]
        self.shown = skin[-1].copy()

        self.tokens += list(token)
        self.grids += list(grid)
        self.second += 1
        route = np.stack([plan[:, 0], plan[:, 1] + scene.floor, plan[:, 2]], axis=1)
        return {"episode": self.episode, "second": self.second, "pictures": shown, "cameras": [self.camera(p) for p in track[-RATE:]],
                "plan": np.round(route, 3).reshape(-1).tolist(), "skin": np.round(skin, 4).reshape(-1).tolist(), "held": int(held), "surprise": surprise,
                "pivoted": bool(pivoted), "plan_m": round(float(np.hypot(*(plan[-1, [0, 2]] - before[[0, 2]]))), 2), "sentence": sentence, "took_s": round(time.time() - began, 2)}


class Handler(BaseHTTPRequestHandler):
    chain: Chain
    scenes: list[str]

    def send(self, body: bytes, kind: str, code: int = 200) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def json(self, payload: dict, code: int = 200) -> None:
        self.send(json.dumps(payload, separators=(",", ":")).encode(), "application/json", code)

    def do_GET(self) -> None:
        url = urlparse(self.path)
        query = {key: value[0] for key, value in parse_qs(url.query).items()}
        chain = self.chain
        try:
            if url.path == "/":
                self.send(PAGE.read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/api/scenes":
                self.json({"scenes": self.scenes, "runs": chain.runs, "comparator": chain.comparator is not None, "open": chain.scene.name if chain.scene else None})
            elif url.path == "/api/scan" and query.get("scene") in self.scenes:
                self.send(packed_scan(query["scene"]), "application/octet-stream")
            elif url.path == "/api/body":
                self.json(chain.mesh.static())
            else:
                self.json({"error": "unknown path"}, 404)
        except Exception as error:  # noqa: BLE001
            self.json({"error": repr(error)}, 500)

    def do_POST(self) -> None:
        chain = self.chain
        try:
            request = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            with chain.lock:
                if self.path == "/api/open":
                    if request["scene"] not in self.scenes:
                        raise ValueError("no such scene")
                    chain.open(request["scene"])
                    self.json(chain.describe())
                elif self.path == "/api/put":
                    if chain.scene is None:
                        raise ValueError("no scene is open")
                    at = request.get("at")
                    self.json(chain.put(at[0] if at else None, at[1] if at else None, request.get("forward"), int(request.get("seed", 0))))
                elif self.path == "/api/step":
                    if not chain.track or request.get("episode") != chain.episode:
                        self.json({"stale": True})
                        return
                    level = request.get("level")
                    self.json(chain.step(" ".join(str(request.get("text", "")).split()), request.get("refused", "slide"), float(request.get("noise", 0.5)),
                                         float(level) if level is not None else None, bool(request.get("other"))))
                else:
                    self.json({"error": "unknown path"}, 404)
        except Exception as error:  # noqa: BLE001  keep serving after a bad request
            print(f"request failed: {error!r}", file=sys.stderr, flush=True)
            self.json({"error": repr(error)}, 500)

    def log_message(self, pattern: str, *args) -> None:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--port", type=int, default=8772)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--head-run", type=Path, default=D / "runs/head-v5")
    parser.add_argument("--body-run", type=Path, default=D / "runs/motion-v1")
    parser.add_argument("--compare", type=Path, default=D / "runs/compare-v2", help="a comparator of the class token (gray/compare.py); 'none' for none")
    args = parser.parse_args()
    comparator = args.compare if str(args.compare) != "none" and args.compare.exists() else None
    Handler.scenes = sorted(p.stem for p in (D / "replica_hab").glob("*.npz"))
    Handler.chain = Chain(args.head_run, args.body_run, comparator)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"ready ({Handler.chain.runs}): http://{args.host}:{args.port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if Handler.chain.renderer is not None:
            Handler.chain.renderer.close()


if __name__ == "__main__":
    main()
