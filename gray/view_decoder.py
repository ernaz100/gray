#!/usr/bin/env python3
"""A decoder for views: draws the picture that a DINOv3 class token stands for (after RCDM, Bordes et al. 2022).

    python -m gray.view_decoder --save-dir <run> --resume                                   # train
    python -m gray.view_decoder --save-dir <run> --check --draws 4                          # only score, and draw the sheets
    python -m gray.view_decoder --save-dir <run> --decode tokens.npy --out pictures.npy     # pictures for class tokens (N, 384)

steerv2 states what it expects to see as a class token, 384 numbers. To look at that, this trains a generator that draws
a 224 x 224 view given a class token. The pairs of view and token come from gray/view_frames.py (Nymeria) and
replica/view_pairs.py (rendered Replica scenes); ``--data`` takes one folder of each kind or several. One token leaves
much of a picture open, so the decoder is a generative model: draws for the same token agree in what the token fixes and
differ in the rest. Show several draws, never one alone.

As RCDM, it is a diffusion-type model conditioned on the representation and nothing else. It differs in three ways, for
cost: it works in the latent space of Stable Diffusion's autoencoder (28 x 28 x 4 for a 224 x 224 view) and not on
pixels, it is a transformer (as DiT, with the condition modulating every block) and not a U-Net, and it is trained by
flow matching. The token enters twice: added to the time embedding that modulates every block (RCDM's second way of
conditioning), and as ``PREFIX`` extra tokens the picture's tokens can attend to. In ``--drop`` (10 %) of the training
samples the token is replaced by a learned "no token", which allows guidance when drawing (``--guidance``; 1 is none).

Every ``--eval-every`` steps, on held-out views (Nymeria: the held-out locations; Replica: the test apartments), per folder:

    token error   the drawn picture is encoded by DINOv3 again: squared difference to the token asked for, per number, in
                  units of that number's spread over views. A picture with the average token scores 1.0 on average; the
                  unit is steerv2's for its view error.
    found         how often the token asked for is the nearest of all held-out tokens to the drawn picture's (RCDM's test)
    PSNR          against the real view; low by nature, the token does not fix the pixels

with, for comparison, the real view passed through the autoencoder alone (the best a decoder in this latent space can do)
and the nearest other held-out view (what looking up the most similar known view would give). A sheet of pictures is
written per folder: the real view, the view through the autoencoder, then draws for its token.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn

from gray.view_frames import SIDE, VAE, autoencoder, class_token, dino, psnr, to_picture

DIM = 384  # of the class token
SCALE = 0.18215  # Stable Diffusion's factor that brings the autoencoder's latents to a spread of about 1
PATCH = 2
PREFIX = 4


def sinusoid(t: torch.Tensor, width: int = 256) -> torch.Tensor:
    frequency = torch.exp(-math.log(10000.0) * torch.arange(width // 2, device=t.device) / (width // 2))
    angle = t[:, None].float() * 1000.0 * frequency
    return torch.cat([angle.cos(), angle.sin()], dim=-1)


def places(width: int, side: int) -> torch.Tensor:
    """(side * side, width): sines and cosines of row and column, half of the width each."""
    frequency = torch.exp(-math.log(10000.0) * torch.arange(width // 4) / (width // 4))
    row, col = torch.meshgrid(torch.arange(side).float(), torch.arange(side).float(), indexing="ij")
    parts = [f(x.flatten()[:, None] * frequency) for x in (row, col) for f in (torch.sin, torch.cos)]
    return torch.cat(parts, dim=-1)


class Attention(nn.Module):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.qkv, self.proj = nn.Linear(width, 3 * width), nn.Linear(width, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, w = x.shape
        q, k, v = self.qkv(x).view(b, n, 3, self.heads, w // self.heads).permute(2, 0, 3, 1, 4)
        return self.proj(nn.functional.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, w))


class Block(nn.Module):
    """A transformer block whose two normalizations are shifted and scaled, and whose two updates are gated, by the condition."""

    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6), nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.attention = Attention(width, heads)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(approximate="tanh"), nn.Linear(4 * width, width))
        self.modulation = nn.Linear(width, 6 * width)
        nn.init.zeros_(self.modulation.weight)  # the block starts as the identity
        nn.init.zeros_(self.modulation.bias)

    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        shift1, scale1, gate1, shift2, scale2, gate2 = self.modulation(condition)[:, None].chunk(6, dim=-1)
        x = x + gate1 * self.attention(self.norm1(x) * (1 + scale1) + shift1)
        return x + gate2 * self.mlp(self.norm2(x) * (1 + scale2) + shift2)


class Decoder(nn.Module):
    """The velocity of a noisy latent (B, 4, 28, 28) at time t (0: the view, 1: noise), given a class token."""

    def __init__(self, width: int = 512, layers: int = 12, heads: int = 8) -> None:
        super().__init__()
        self.grid = SIDE // PATCH
        self.inp = nn.Linear(4 * PATCH * PATCH, width)
        self.register_buffer("place", places(width, self.grid), persistent=False)
        self.prefix_place = nn.Parameter(torch.zeros(PREFIX, width))
        self.time = nn.Sequential(nn.Linear(256, width), nn.SiLU(), nn.Linear(width, width))
        self.view = nn.Sequential(nn.Linear(DIM, width), nn.SiLU(), nn.Linear(width, width))
        self.as_tokens = nn.Linear(DIM, PREFIX * width)
        self.none = nn.Parameter(torch.zeros(DIM))  # stands in for the class token when none is given
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.last_modulation = nn.Linear(width, 2 * width)
        self.out = nn.Linear(width, 4 * PATCH * PATCH)
        for layer in (self.last_modulation, self.out):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor, token: torch.Tensor, without: torch.Tensor | None = None) -> torch.Tensor:
        """``token`` (B, 384) standardized; ``without`` (B,) bool: no token given for these."""
        b, g = len(x), self.grid
        if without is not None:
            token = torch.where(without[:, None], self.none.to(token.dtype), token)
        h = self.inp(x.view(b, 4, g, PATCH, g, PATCH).permute(0, 2, 4, 1, 3, 5).reshape(b, g * g, -1)) + self.place
        h = torch.cat([self.as_tokens(token).view(b, PREFIX, -1) + self.prefix_place, h], dim=1)
        condition = self.time(sinusoid(t).to(h.dtype)) + self.view(token)
        for block in self.blocks:
            h = block(h, condition)
        shift, scale = self.last_modulation(condition)[:, None].chunk(2, dim=-1)
        h = self.out(self.norm(h[:, PREFIX:]) * (1 + scale) + shift)
        return h.view(b, g, g, 4, PATCH, PATCH).permute(0, 3, 1, 4, 2, 5).reshape(b, 4, SIDE, SIDE)


def flow_loss(model: Decoder, latent: torch.Tensor, token: torch.Tensor, drop: float, amp: bool, generator: torch.Generator | None = None) -> torch.Tensor:
    """``latent`` scaled, ``token`` standardized. Times are drawn so that middle noise levels are the most frequent."""
    def draw(function, *shape):
        return function(shape, generator=generator, device=latent.device)

    noise = draw(torch.randn, *latent.shape)
    t = torch.sigmoid(draw(torch.randn, len(latent)))
    mixed = (1 - t.view(-1, 1, 1, 1)) * latent + t.view(-1, 1, 1, 1) * noise
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        out = model(mixed, t, token, draw(torch.rand, len(latent)) < drop)
    return ((out.float() - (noise - latent)) ** 2).mean()


@torch.no_grad()
def draw_latents(model: Decoder, token: torch.Tensor, stats: dict, steps: int = 30, guidance: float = 1.0, amp: bool = False,
                 generator: torch.Generator | None = None, batch: int = 128) -> torch.Tensor:
    """Latents (B, 4, 28, 28), not scaled, for class tokens (B, 384) as DINOv3 gives them: Euler steps from noise."""
    given = (token.float() - stats["mean"]) / stats["std"]
    x = torch.randn((len(token), 4, SIDE, SIDE), generator=generator, device=token.device)
    times = torch.linspace(1, 0, steps + 1, device=token.device)
    for a in range(0, len(x), batch):
        part, known = x[a : a + batch], given[a : a + batch]
        nothing = torch.ones(len(part), dtype=torch.bool, device=part.device)
        for now, then in zip(times[:-1], times[1:]):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                velocity = model(part, now.expand(len(part)), known).float()
                if guidance != 1.0:
                    free = model(part, now.expand(len(part)), known, nothing).float()
                    velocity = free + guidance * (velocity - free)
            part = part + (then - now) * velocity
        x[a : a + batch] = part
    return x / SCALE


def gather(folders: list[Path], val: int, seed: int) -> tuple[dict, dict]:
    """Everything in memory. Training: latent (N, 4, 28, 28) f16, token (N, 384) f16, and where each folder's part starts
    and how long it is. Held out, per folder: up to ``val`` views that have their picture, spread over the held-out recordings."""
    def read(folder: Path):
        meta = json.loads((folder / "meta.json").read_text())
        if not meta["held"]:
            return False, np.load(folder / "latent.npy"), np.load(folder / "token.npy"), None
        picture = np.load(folder / "picture.npy")
        rows = np.arange(len(picture)) * meta["pictures"]
        return True, np.load(folder / "latent.npy")[rows], np.load(folder / "token.npy")[rows], picture

    latents, tokens, starts, sizes, held = [], [], [], [], {}
    for source in folders:
        recordings = sorted(p.parent for p in source.glob("*/meta.json") if json.loads(p.read_text()).get("complete", True))
        with ThreadPoolExecutor(16) as pool:
            parts = list(pool.map(read, recordings))
        mine = [p for p in parts if not p[0]]
        starts.append(sum(len(x) for x in latents))
        latents += [p[1] for p in mine]
        tokens += [p[2] for p in mine]
        sizes.append(sum(len(p[1]) for p in mine))
        theirs = [p for p in parts if p[0]]
        if theirs:
            l, k, p = (np.concatenate([part[i] for part in theirs]) for i in (1, 2, 3))
            pick = np.sort(np.random.default_rng(seed).permutation(len(l))[:val])
            held[source.name] = {"latent": torch.from_numpy(l[pick]).float(), "token": torch.from_numpy(k[pick]).float(), "picture": torch.from_numpy(p[pick])}
        print(f"{source}: {len(mine):,d} recordings and {sizes[-1]:,d} views for training, {len(theirs):,d} held out"
              f" ({len(held[source.name]['token']) if theirs else 0:,d} of their views are scored)", flush=True)
    training = {"latent": torch.from_numpy(np.concatenate(latents)), "token": torch.from_numpy(np.concatenate(tokens)),
                "starts": torch.tensor(starts), "sizes": torch.tensor(sizes)}
    return training, held


@torch.no_grad()
def check(model: Decoder, held: dict, stats: dict, vae, backbone, device: str, steps: int, guidance: float, amp: bool, draws: int = 3,
          rows: int = 8, sheet: Path | None = None, seed: int = 0) -> dict[str, dict[str, float]]:
    """The numbers of the docstring per folder of held-out views, and a sheet of pictures per folder at ``sheet`` (its name gets the folder's)."""
    from PIL import Image

    result = {}
    for name, part in held.items():
        generator = torch.Generator(device).manual_seed(seed)
        token, real = part["token"].to(device), part["picture"].to(device).permute(0, 3, 1, 2).float()
        latent = part["latent"].to(device)
        drawn = to_picture(vae, draw_latents(model, token, stats, steps, guidance, amp, generator))
        through = to_picture(vae, latent)

        def unit(x: torch.Tensor) -> torch.Tensor:
            return (x - stats["mean"]) / stats["std"]

        asked = unit(token)
        apart = torch.cdist(asked, asked) ** 2 / DIM
        apart.fill_diagonal_(float("inf"))
        r = {"views": len(token), "nearest_other_error": float(apart.min(1).values.mean())}
        for label, pictures in (("drawn", drawn), ("autoencoder", through)):
            again = class_token(backbone, pictures)
            error = torch.cdist(unit(again), asked) ** 2 / DIM  # (a drawn picture, a token asked for)
            own = error.diag()
            r[f"{label}_error"] = float(own.mean())
            r[f"{label}_cosine"] = float(nn.functional.cosine_similarity(again, token, dim=-1).mean())
            r[f"{label}_found"] = float(((error < own[:, None]).sum(1) == 0).float().mean())
            r[f"{label}_psnr"] = float(psnr(pictures, real).mean())
        r["loss"] = float(flow_loss(model, latent * SCALE, asked, 0.0, amp, generator))
        result[name] = r
        if sheet is not None:
            shown = torch.linspace(0, len(token) - 1, min(rows, len(token))).long().to(device)
            columns = [real[shown], through[shown], drawn[shown]]
            columns += [to_picture(vae, draw_latents(model, token[shown], stats, steps, guidance, amp, generator)) for _ in range(draws - 1)]
            grid = torch.stack(columns, dim=1).round().clamp(0, 255).byte().permute(0, 3, 1, 4, 2).cpu().numpy()  # (rows, 224, columns, 224, 3)
            Image.fromarray(grid.reshape(grid.shape[0] * grid.shape[1], grid.shape[2] * grid.shape[3], 3)).save(
                sheet.with_name(f"{sheet.stem}-{name}{sheet.suffix}"), quality=92)
    return result


def report(result: dict[str, dict[str, float]]) -> str:
    lines = []
    for name, r in result.items():
        lines.append(f"  {name} ({r['views']} held-out views): token error drawn {r['drawn_error']:.3f} | through the autoencoder {r['autoencoder_error']:.3f} | "
                     f"nearest other view {r['nearest_other_error']:.3f} || found {r['drawn_found']:.0%} ({r['autoencoder_found']:.0%}) | cosine {r['drawn_cosine']:.3f} "
                     f"({r['autoencoder_cosine']:.3f}) | PSNR {r['drawn_psnr']:.1f} dB ({r['autoencoder_psnr']:.1f}) | loss {r['loss']:.4f}")
    return "\n".join(lines)


def load(folder: Path, device: str) -> tuple[Decoder, dict, dict]:
    """The decoder to draw with (the running average of the weights), its token statistics and its settings."""
    saved = torch.load(folder / "last.pt", map_location=device)
    config = saved["config"]
    model = Decoder(config["width"], config["layers"], config["heads"]).to(device)
    model.load_state_dict(saved["average"])
    return model.eval().requires_grad_(False), {k: v.to(device) for k, v in saved["stats"].items()}, {**config, "step": saved["step"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, nargs="+", default=[Path("/ptmp/enazaren/gray/views")], help="folders of gray/view_frames.py or replica/view_pairs.py")
    parser.add_argument("--shares", type=float, nargs="+", default=None, help="the share of each folder among the training samples; default: by its number of views")
    parser.add_argument("--vae", type=Path, default=VAE)
    parser.add_argument("--save-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--steps", type=int, default=300000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--warmup", type=int, default=2000)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--layers", type=int, default=12)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--drop", type=float, default=0.1, help="share of training samples given no token")
    parser.add_argument("--average", type=float, default=0.9999, help="how much of the running average of the weights is kept at each step")
    parser.add_argument("--eval-every", type=int, default=5000)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--val", type=int, default=512, help="held-out views scored per folder")
    parser.add_argument("--sample-steps", type=int, default=30)
    parser.add_argument("--guidance", type=float, default=1.0)
    parser.add_argument("--draws", type=int, default=3, help="draws per token on the sheet")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-pictures", action="store_true", help="score only the held-out loss (no autoencoder, no DINOv3)")
    parser.add_argument("--check", action="store_true", help="no training: score the saved decoder and write the sheets")
    parser.add_argument("--decode", type=Path, default=None, help="no training: class tokens (N, 384) as DINOv3 gives them, .npy")
    parser.add_argument("--out", type=Path, default=None, help="with --decode: pictures (N, draws, 224, 224, 3) u8, .npy")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    if torch.version.hip:
        torch.backends.cuda.preferred_blas_library("cublas")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = args.amp and device == "cuda"
    last = args.save_dir / "last.pt"

    if args.decode:
        model, stats, config = load(args.save_dir, device)
        vae, generator = autoencoder(args.vae, device), torch.Generator(device).manual_seed(args.seed)
        token = torch.from_numpy(np.load(args.decode).astype(np.float32)).to(device)
        pictures = [to_picture(vae, draw_latents(model, token, stats, args.sample_steps, args.guidance, amp, generator)) for _ in range(args.draws)]
        np.save(args.out, torch.stack(pictures, dim=1).round().clamp(0, 255).byte().permute(0, 1, 3, 4, 2).cpu().numpy())
        print(f"{len(token)} tokens, {args.draws} draws each, decoder at step {config['step']} -> {args.out}")
        return

    saved = torch.load(last, map_location=device) if args.resume and last.is_file() and not args.check else None
    if saved and saved["step"] >= args.steps:
        print(f"the training is complete at step {saved['step']}", flush=True)
        return
    training, held = gather(args.data, args.val, args.seed)
    count = len(training["latent"])
    shares = torch.tensor(args.shares) if args.shares else training["sizes"].float()
    shares = shares * (training["sizes"] > 0)  # a folder that is still empty gets no share; it is read again at the next start
    shares = shares / shares.sum()
    vae, backbone = (None, None) if args.no_pictures else (autoencoder(args.vae, device), dino(device))

    if args.check:
        model, stats, config = load(args.save_dir, device)
        result = check(model, held, stats, vae, backbone, device, args.sample_steps, args.guidance, amp, args.draws, sheet=args.save_dir / f"check-g{args.guidance:g}.jpg", seed=args.seed)
        print(f"step {config['step']}, guidance {args.guidance:g}, {args.sample_steps} steps\n{report(result)}")
        (args.save_dir / f"check-g{args.guidance:g}.json").write_text(json.dumps({"step": config["step"], **result}, indent=1))
        return

    if saved:
        stats = {key: value.to(device) for key, value in saved["stats"].items()}
    else:
        some = training["token"][torch.randperm(count, generator=torch.Generator().manual_seed(args.seed))[:200000]].float()
        stats = {"mean": some.mean(0).to(device), "std": some.std(0).clamp_min(1e-3).to(device)}
    model = Decoder(args.width, args.layers, args.heads).to(device)
    average = copy.deepcopy(model).requires_grad_(False)
    print(f"{count:,d} training views, {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M parameters, device {device}", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / args.warmup))
    step = 0
    if saved:
        model.load_state_dict(saved["model"])
        average.load_state_dict(saved["average"])
        optimizer.load_state_dict(saved["optimizer"])
        schedule.load_state_dict(saved["schedule"])
        step = saved["step"]
        print(f"resumed at step {step}", flush=True)
    config = {k: [str(x) for x in v] if isinstance(v, list) and v and isinstance(v[0], Path) else str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    args.save_dir.mkdir(parents=True, exist_ok=True)
    (args.save_dir / "config.json").write_text(json.dumps(config, indent=1))

    def save() -> None:
        torch.save({"model": model.state_dict(), "average": average.state_dict(), "optimizer": optimizer.state_dict(), "schedule": schedule.state_dict(),
                    "step": step, "config": config, "stats": {key: value.cpu() for key, value in stats.items()}}, str(last) + ".tmp")
        Path(str(last) + ".tmp").rename(last)

    def score() -> dict:
        if args.no_pictures:
            g = torch.Generator(device).manual_seed(args.seed)
            return {name: {"loss": float(flow_loss(average, part["latent"].to(device) * SCALE, (part["token"].to(device) - stats["mean"]) / stats["std"], 0.0, amp, g))}
                    for name, part in held.items()}
        return check(average, held, stats, vae, backbone, device, args.sample_steps, args.guidance, amp, args.draws, sheet=args.save_dir / f"sheet-{step:07d}.jpg", seed=args.seed)

    picker = torch.Generator().manual_seed(args.seed + step)  # another stream after every resume
    running, started, first = [], time.time(), step
    model.train()
    while step < args.steps:
        which = torch.multinomial(shares, args.batch_size, replacement=True, generator=picker)
        index = training["starts"][which] + (torch.rand(args.batch_size, generator=picker) * training["sizes"][which]).long()
        latent = training["latent"][index].to(device, non_blocking=True).float() * SCALE
        token = (training["token"][index].to(device, non_blocking=True).float() - stats["mean"]) / stats["std"]
        loss = flow_loss(model, latent, token, args.drop, amp)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        step += 1
        keep = min(args.average, (1 + step) / (10 + step))
        with torch.no_grad():
            for a, b in zip(average.parameters(), model.parameters()):
                a.lerp_(b, 1 - keep)
        running.append(loss.item())
        if step % args.eval_every == 0 or step == args.steps:
            result = score()
            mean, running = float(np.mean(running)), []
            pace = (step - first) / (time.time() - started)
            print(f"step {step} | loss {mean:.4f} | {pace:.2f} steps per second" + ("\n" + report(result) if not args.no_pictures else f" | held out {result}"), flush=True)
            with (args.save_dir / "log.jsonl").open("a") as handle:
                handle.write(json.dumps({"step": step, "train_loss": mean, "steps_per_second": pace, **result}) + "\n")
            save()
        elif step % args.save_every == 0:
            save()


if __name__ == "__main__":
    main()
