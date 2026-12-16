#!/usr/bin/env python3
"""What steerv2 expects to see, as pictures: the views kept by ``blind_steer.py --views``, through the view decoder (torch env, GPU).

    env/bin/python view_show.py <walks>_views.npz --decoder <run folder> --out runs/views

For every walked frame the file holds the picture the camera took, its class token ("real"), the token the plan expected
there and the one it drew. Each of the three tokens is drawn as a picture by gray/view_decoder.py, all three from the same
noise, so that two pictures of one frame differ only by what their tokens differ in; the real token is drawn a second time
from other noise, as the measure of what the noise alone changes.

Numbers, all in the decoder's unit (squared difference per number of the token, in units of that number's spread over
views; steerv2's view error has the same form), by how many frames the plan was old:

    expectation      expected token against real token: what steerv2 gets wrong, before any decoder
    carried          per kind of token: the drawn picture, encoded by DINOv3 again, against the token it was drawn for
    to the real view per kind of token: the drawn picture, encoded again, against the real token
    told apart       is the picture drawn for the expected token nearer (encoded again) to the real token of its own frame
                     than to that of the same walk 1 s (15 frames) earlier and later? And the same without the decoder
    same noise       PSNR between the pictures for the real and for the expected token, same noise; against the PSNR between
                     two pictures for the real token from different noise

Writes <out>/views_shown.json and one sheet per walk, <out>/shown-<start>.jpg (its pictures alone: shown-<start>.npy): left
to right every ``--stride``-th walked frame; top to bottom the camera's picture, then the pictures drawn for the real, the
expected and the drawn token.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from paths import LOCAL as L, REPO

sys.path.insert(0, str(REPO))
from gray.view_decoder import draw_latents, load  # noqa: E402
from gray.view_frames import autoencoder, class_token, dino, psnr, to_picture  # noqa: E402

KINDS = ("real", "expected", "drawn")
ROWS = ("the camera\nsaw", "drawn from\nthe token of\nthat picture", "drawn from\nthe token\nsteerv2 expected", "drawn from\nthe token\nsteerv2 drew")
BANDS = ((1, 15), (16, 30), (31, 45))


def font(size: int) -> ImageFont.ImageFont:
    for path in ("/usr/share/fonts/liberation-sans-fonts/LiberationSans-Regular.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def sheet_of(tiles: np.ndarray, seconds: list[float], ages: list[float], rows: tuple[str, ...] | None = None, size: int = 19) -> Image.Image:
    """Tiles (rows, columns, 224, 224, 3) with the row names at the left and, above each column, the time walked and the plan's age."""
    rows = rows or ROWS
    side, left, top, text = tiles.shape[2], 10 * size, 3 * size, font(size)
    sheet = Image.new("RGB", (left + side * tiles.shape[1], top + side * tiles.shape[0]), "white")
    pen = ImageDraw.Draw(sheet)
    for c in range(tiles.shape[1]):
        pen.text((left + side * c + 8, size // 3), f"after {seconds[c]:.0f} s", fill="black", font=text)
        pen.text((left + side * c + 8, size // 3 + int(1.25 * size)), f"plan {ages[c]:.0f} s old", fill=(110, 110, 110), font=text)
        for r in range(tiles.shape[0]):
            sheet.paste(Image.fromarray(tiles[r, c]), (left + side * c, top + side * r))
    for r, row in enumerate(rows):
        pen.multiline_text((10, top + side * r + side // 2 - int(1.3 * size) * (row.count("\n") + 1) // 2), row, fill="black", font=text, spacing=size // 3)
    return sheet


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("views", type=Path, help="<walks>_views.npz of blind_steer.py --views")
    parser.add_argument("--decoder", type=Path, default=L / "steer/view-decoder-v1")
    parser.add_argument("--vae", type=Path, default=L / "data/weights/sd-vae-ft-mse")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--guidance", type=float, default=4.0)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--stride", type=int, default=15, help="every how many walked frames a column of the sheet")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = "cuda"
    kept = np.load(args.views)
    start, frame, old = kept["start"], kept["frame"], kept["step"]
    token = {kind: torch.from_numpy(kept[kind]).float().to(device) for kind in KINDS}
    camera = torch.from_numpy(kept["picture"]).to(device).permute(0, 3, 1, 2).float()
    model, stats, config = load(args.decoder, device)
    vae, backbone = autoencoder(args.vae, device), dino(device)

    def unit(x: torch.Tensor) -> torch.Tensor:
        return (x - stats["mean"]) / stats["std"]

    def error(a: torch.Tensor, b: torch.Tensor) -> np.ndarray:
        return ((unit(a) - unit(b)) ** 2).mean(1).cpu().numpy()

    def drawn_for(tokens: torch.Tensor, seed: int) -> torch.Tensor:
        noise = torch.Generator(device).manual_seed(seed)  # the same seed gives every frame the same noise again
        return to_picture(vae, draw_latents(model, tokens, stats, args.steps, args.guidance, True, noise), batch=16)

    def again(pictures: torch.Tensor) -> torch.Tensor:
        return torch.cat([class_token(backbone, pictures[a : a + 64]) for a in range(0, len(pictures), 64)])

    with torch.no_grad():
        picture = {kind: drawn_for(token[kind], args.seed) for kind in KINDS}
        other = drawn_for(token["real"], args.seed + 1)
        seen = {kind: again(picture[kind]) for kind in KINDS}
        check = error(again(camera), token["real"])  # the stored real token against the stored picture encoded here: about 0

    rows = {
        "expectation": error(token["expected"], token["real"]),
        **{f"carried, {kind}": error(seen[kind], token[kind]) for kind in KINDS},
        **{f"to the real view, {kind}": error(seen[kind], token["real"]) for kind in KINDS},
        "same noise, real and expected (PSNR)": psnr(picture["real"], picture["expected"]).cpu().numpy(),
        "other noise, real and real (PSNR)": psnr(picture["real"], other).cpu().numpy(),
        "camera and its token's picture (PSNR)": psnr(camera, picture["real"]).cpu().numpy(),
        "camera and the expected token's picture (PSNR)": psnr(camera, picture["expected"]).cpu().numpy(),
    }

    # told apart: against the real token of the same walk 15 frames earlier and later
    where = {(int(s), int(f)): i for i, (s, f) in enumerate(zip(start, frame))}
    real = unit(token["real"])
    apart = {"with the decoder": [], "without": []}
    for i, (s, f) in enumerate(zip(start, frame)):
        others = [where[key] for key in ((int(s), int(f) - 15), (int(s), int(f) + 15)) if key in where]
        for label, query in (("with the decoder", unit(seen["expected"][i])), ("without", unit(token["expected"][i]))):
            own = float(((query - real[i]) ** 2).mean())
            apart[label].append((old[i], [own < float(((query - real[j]) ** 2).mean()) for j in others]))

    def band(values: np.ndarray, low: int, high: int) -> float:
        return float(values[(old >= low) & (old <= high)].mean())

    def share(pairs: list, low: int, high: int) -> float:
        wins = [w for age, won in pairs if low <= age <= high for w in won]
        return float(np.mean(wins))

    result = {"file": args.views.name, "frames": int(len(start)), "walks": sorted({int(s) for s in start}), "decoder_step": config["step"],
              "guidance": args.guidance, "stored_token_check": float(check.mean()), "all": {}, "by_age": {}}
    for name, values in rows.items():
        result["all"][name] = float(values.mean())
        result["by_age"][name] = [band(values, low, high) for low, high in BANDS]
    for label, pairs in apart.items():
        result["all"][f"told apart, {label}"] = share(pairs, 1, 10**6)
        result["by_age"][f"told apart, {label}"] = [share(pairs, low, high) for low, high in BANDS]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "views_shown.json").write_text(json.dumps(result, indent=1))

    print(f"{len(start)} frames of {len(result['walks'])} walks, decoder at step {config['step']}, guidance {args.guidance:g}; "
          f"stored real token against the stored picture encoded again: {check.mean():.4f}")
    print(f"{'':48s}{'all':>8s}" + "".join(f"{f'{low}-{high}':>8s}" for low, high in BANDS) + "   frames into the plan")
    for name in result["all"]:
        print(f"{name:48s}{result['all'][name]:8.3f}" + "".join(f"{v:8.3f}" for v in result["by_age"][name]))

    shown = [camera] + [picture[kind] for kind in KINDS]
    for s in result["walks"]:
        columns = [i for i in np.flatnonzero(start == s) if frame[i] % args.stride == 0]
        tiles = torch.stack([one[columns] for one in shown]).round().clamp(0, 255).byte().permute(0, 1, 3, 4, 2).cpu().numpy()
        np.save(args.out / f"shown-{s}.npy", tiles)  # (4, columns, 224, 224, 3), to lay out again without drawing again
        sheet_of(tiles, [frame[i] / 15 for i in columns], [old[i] / 15 for i in columns]).save(args.out / f"shown-{s}.jpg", quality=92)
    print(f"wrote {args.out}/views_shown.json and {len(result['walks'])} sheets")


if __name__ == "__main__":
    main()
