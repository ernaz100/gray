"""Stable Diffusion's image autoencoder (stabilityai/sd-vae-ft-mse) in plain PyTorch, so that it needs no further package.

    vae = load(folder, device)     # folder with diffusion_pytorch_model.safetensors
    z = vae.encode(x)              # pictures (B, 3, H, W) in -1..1 -> the mean of the latent (B, 4, H/8, W/8), not scaled
    x = vae.decode(z)              # and back

The modules are named as the parameters in the weights file, which is loaded strictly: a wrong layer would not load.
Checked against diffusers' AutoencoderKL on the same pictures (15 Dec 2026, the workstation): in double precision the
latents agree to 5e-13 and the pictures to 4e-14; in single precision on the processor to 8e-4 of latent values up to 45.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


def norm(channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(32, channels, eps=1e-6)


class Resnet(nn.Module):
    def __init__(self, i: int, o: int) -> None:
        super().__init__()
        self.norm1, self.conv1 = norm(i), nn.Conv2d(i, o, 3, padding=1)
        self.norm2, self.conv2 = norm(o), nn.Conv2d(o, o, 3, padding=1)
        if i != o:
            self.conv_shortcut = nn.Conv2d(i, o, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return (self.conv_shortcut(x) if hasattr(self, "conv_shortcut") else x) + h


class Attention(nn.Module):
    """One head over all places of the feature map."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.group_norm = norm(channels)
        self.query, self.key, self.value, self.proj_attn = (nn.Linear(channels, channels) for _ in range(4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        y = self.group_norm(x).flatten(2).transpose(1, 2)
        y = F.scaled_dot_product_attention(self.query(y)[:, None], self.key(y)[:, None], self.value(y)[:, None])[:, 0]
        return x + self.proj_attn(y).transpose(1, 2).reshape(b, c, h, w)


class Mid(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.resnets = nn.ModuleList([Resnet(channels, channels), Resnet(channels, channels)])
        self.attentions = nn.ModuleList([Attention(channels)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.resnets[1](self.attentions[0](self.resnets[0](x)))


class Sample(nn.Module):
    def __init__(self, channels: int, stride: int, padding: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, stride=stride, padding=padding)


class Down(nn.Module):
    def __init__(self, i: int, o: int, halve: bool) -> None:
        super().__init__()
        self.resnets = nn.ModuleList([Resnet(i, o), Resnet(o, o)])
        if halve:
            self.downsamplers = nn.ModuleList([Sample(o, 2, 0)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.resnets:
            x = block(x)
        return self.downsamplers[0].conv(F.pad(x, (0, 1, 0, 1))) if hasattr(self, "downsamplers") else x


class Up(nn.Module):
    def __init__(self, i: int, o: int, double: bool) -> None:
        super().__init__()
        self.resnets = nn.ModuleList([Resnet(i, o), Resnet(o, o), Resnet(o, o)])
        if double:
            self.upsamplers = nn.ModuleList([Sample(o, 1, 1)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.resnets:
            x = block(x)
        return self.upsamplers[0].conv(F.interpolate(x, scale_factor=2.0, mode="nearest")) if hasattr(self, "upsamplers") else x


class Encoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv_in = nn.Conv2d(3, 128, 3, padding=1)
        self.down_blocks = nn.ModuleList([Down(128, 128, True), Down(128, 256, True), Down(256, 512, True), Down(512, 512, False)])
        self.mid_block = Mid(512)
        self.conv_norm_out, self.conv_out = norm(512), nn.Conv2d(512, 8, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_in(x)
        for block in self.down_blocks:
            x = block(x)
        return self.conv_out(F.silu(self.conv_norm_out(self.mid_block(x))))


class Decoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv_in = nn.Conv2d(4, 512, 3, padding=1)
        self.mid_block = Mid(512)
        self.up_blocks = nn.ModuleList([Up(512, 512, True), Up(512, 512, True), Up(512, 256, True), Up(256, 128, False)])
        self.conv_norm_out, self.conv_out = norm(128), nn.Conv2d(128, 3, 3, padding=1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.mid_block(self.conv_in(z))
        for block in self.up_blocks:
            x = block(x)
        return self.conv_out(F.silu(self.conv_norm_out(x)))


class Autoencoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder, self.decoder = Encoder(), Decoder()
        self.quant_conv, self.post_quant_conv = nn.Conv2d(8, 8, 1), nn.Conv2d(4, 4, 1)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.quant_conv(self.encoder(x))[:, :4]  # the other four channels are the log variance

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.post_quant_conv(z))


def load(folder: Path, device: str) -> Autoencoder:
    from safetensors.torch import load_file

    torch.backends.cudnn.allow_tf32 = False  # on NVIDIA cards the shortened convolutions move single latent values by up to 3 %
    vae = Autoencoder()
    vae.load_state_dict(load_file(str(Path(folder) / "diffusion_pytorch_model.safetensors")), strict=True)
    return vae.to(device).eval().requires_grad_(False)
