"""A sentence -> the word features the models read (CLIP ViT-L/14, one vector per word piece)."""
from __future__ import annotations

from pathlib import Path

import torch


class Text:
    """CLIP-L token outputs of one sentence, as the cache has them."""

    def __init__(self, device: str, weights: Path | None) -> None:
        import clip

        self.clip, self.device = clip, device
        self.model, _preprocess = clip.load("ViT-L/14", device=device, download_root=str(weights) if weights else None)

    @torch.no_grad()
    def __call__(self, sentence: str) -> torch.Tensor:
        model = self.model
        tokens = self.clip.tokenize([sentence], truncate=True).to(self.device)
        x = model.token_embedding(tokens).type(model.dtype) + model.positional_embedding.type(model.dtype)
        x = model.ln_final(model.transformer(x.permute(1, 0, 2)).permute(1, 0, 2)).type(model.dtype)
        return x[0, : int(tokens.argmax(dim=-1)) + 1].float()
