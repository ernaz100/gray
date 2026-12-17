#!/usr/bin/env python3
"""What steerv2 expects to see, as a video: the views kept by ``blind_steer.py --views``, through the view decoder, frame by frame (torch env, GPU, ffmpeg).

    env/bin/python view_film.py runs/views/<walks>_views.npz --starts 0 1 --out runs/views

Per walked frame three pictures side by side: what the camera saw, the picture gray/view_decoder.py draws from that view's
class token (what the decoder can show of a view at all), and the picture it draws from the token the plan expected there.
Every picture of a walk is drawn from the same noise, so what changes from frame to frame and between the two drawn pictures
is the token alone. Under them the mismatch (expected token against the camera's, in the decoder's unit, as view_show.py's
"expectation") over the walk, with the moments a new plan is made. <out>/videos/expected-<start>.mp4, 15 frames a second.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from blind_render import RATE, font
from paths import LOCAL as L, REPO

sys.path.insert(0, str(REPO))
from gray.view_decoder import SCALE, load  # noqa: E402
from gray.view_frames import autoencoder, to_picture  # noqa: E402

COLUMNS = (("The camera saw", (20, 20, 20)), ("Drawn from that view’s token", (110, 118, 130)), ("Drawn from the token the model expected", (31, 95, 174)))
SIDE, TOP, LEFT, GAP = 500, 108, 60, 40
HIGH = 2.0  # the top of the mismatch axis


def draw(model, tokens: torch.Tensor, stats: dict, noise: torch.Tensor, steps: int, guidance: float) -> torch.Tensor:
    """As view_decoder.draw_latents, with one given noise for every token."""
    given = (tokens.float() - stats["mean"]) / stats["std"]
    x = noise.expand(len(tokens), -1, -1, -1).clone()
    times = torch.linspace(1, 0, steps + 1, device=tokens.device)
    for a in range(0, len(x), 64):
        part, known = x[a : a + 64], given[a : a + 64]
        nothing = torch.ones(len(part), dtype=torch.bool, device=part.device)
        for now, then in zip(times[:-1], times[1:]):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                velocity = model(part, now.expand(len(part)), known).float()
                free = model(part, now.expand(len(part)), known, nothing).float()
                velocity = free + guidance * (velocity - free)
            part = part + (then - now) * velocity
        x[a : a + 64] = part
    return x / SCALE


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("views", type=Path, help="<walks>_views.npz of blind_steer.py --views")
    parser.add_argument("--starts", type=int, nargs="+", required=True)
    parser.add_argument("--decoder", type=Path, default=L / "steer/view-decoder-v1")
    parser.add_argument("--vae", type=Path, default=L / "data/weights/sd-vae-ft-mse")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--guidance", type=float, default=4.0)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = "cuda"
    kept = np.load(args.views)
    sentences = np.load(args.views.parent / "starts.npz")["sentence"]
    model, stats, _ = load(args.decoder, device)
    vae = autoencoder(args.vae, device)
    noise = torch.randn((1, 4, 28, 28), generator=torch.Generator(device).manual_seed(args.seed), device=device)
    for start in args.starts:
        rows = np.flatnonzero(kept["start"] == start)
        rows = rows[np.argsort(kept["frame"][rows])]
        old = kept["step"][rows]  # frames since the plan in force was made, 1 at its first frame
        real, expected = (torch.from_numpy(kept[kind][rows]).float().to(device) for kind in ("real", "expected"))
        with torch.no_grad():
            shown = [to_picture(vae, draw(model, tokens, stats, noise, args.steps, args.guidance), batch=16).round().clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy()
                     for tokens in (real, expected)]
        mismatch = (((real - expected) / stats["std"]) ** 2).mean(1).cpu().numpy()
        pictures = [kept["picture"][rows]] + shown
        count = len(rows)
        seconds = (kept["frame"][rows] - 1) / RATE
        print(f"start {start}: {count} frames; mismatch by second " + " ".join(f"{mismatch[a : a + RATE].mean():.2f}" for a in range(0, count, RATE)), flush=True)

        pages = args.out / "videos" / f"expected-{start}"
        pages.mkdir(parents=True, exist_ok=True)
        W, H = 1920, 770
        x0, x1, y0, y1 = LEFT, LEFT + 3 * SIDE + 2 * GAP, TOP + SIDE + 38, H - 22
        to_x = lambda s: x0 + (x1 - x0) * s / (count / RATE)  # noqa: E731
        to_y = lambda m: y1 - (y1 - y0) * min(float(m), HIGH) / HIGH  # noqa: E731
        title = "“" + str(sentences[start]) + "”"
        for t in range(count):
            page = Image.new("RGB", (W, H), "white")
            pen = ImageDraw.Draw(page)
            pen.text(((W - pen.textlength(title, font=font(34, True))) / 2, 8), title, font=font(34, True), fill=(20, 20, 20))
            for c, (name, colour) in enumerate(COLUMNS):
                x = LEFT + c * (SIDE + GAP)
                pen.text((x, TOP - 40), name, font=font(25, True), fill=colour)
                page.paste(Image.fromarray(pictures[c][t]).resize((SIDE, SIDE), Image.LANCZOS), (x, TOP))
            # the mismatch over the walk: grey for what is to come, blue up to now
            pen.text((x0, y0 - 30), "Mismatch between the expected view and the camera’s", font=font(19), fill=(60, 60, 60))
            pen.line([x0, y1, x1, y1], fill=(150, 150, 150), width=2)
            for value in (0.0, 1.0, HIGH):
                pen.text((x0 - 30, to_y(value) - 9), f"{value:g}", font=font(15), fill=(120, 120, 120))
            pen.line([x0, to_y(1.0), x1, to_y(1.0)], fill=(232, 232, 232), width=1)
            for a in np.flatnonzero(old == 1):
                pen.line([to_x(seconds[a]), y0, to_x(seconds[a]), y1], fill=(190, 190, 190), width=2)
                pen.text((to_x(seconds[a]) + 5, y0 - 2), "new plan", font=font(15), fill=(120, 120, 120))
            curve = [(to_x(seconds[a] + 1 / RATE), to_y(mismatch[a])) for a in range(count)]
            pen.line(curve, fill=(205, 210, 218), width=3)
            if t:
                pen.line(curve[: t + 1], fill=(31, 95, 174), width=5)
            cx, cy = curve[t]
            pen.ellipse([cx - 7, cy - 7, cx + 7, cy + 7], fill=(31, 95, 174), outline=(255, 255, 255), width=2)
            # read-outs at the right
            x = x1 + 36
            pen.text((x, TOP), f"{(t + 1) / RATE:4.1f} s", font=font(40, True), fill=(20, 20, 20))
            pen.text((x, TOP + 70), "plan made", font=font(19), fill=(90, 90, 90))
            pen.text((x, TOP + 94), f"{old[t] / RATE:.1f} s ago", font=font(28, True), fill=(20, 20, 20))
            pen.text((x, TOP + 160), "mismatch", font=font(19), fill=(90, 90, 90))
            high = mismatch[t] >= 0.8
            pen.text((x, TOP + 184), f"{mismatch[t]:.2f}", font=font(40, True), fill=(205, 60, 40) if high else (31, 95, 174))
            page.save(pages / f"{t:04d}.jpg", quality=92)
        video = args.out / "videos" / f"expected-{start}.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(RATE), "-i", str(pages / "%04d.jpg"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(video)], check=True)
        print("wrote", video, flush=True)


if __name__ == "__main__":
    main()
