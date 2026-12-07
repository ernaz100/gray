#!/usr/bin/env python3
"""T5 text features of Nymeria's narration sentences, next to the CLIP ones of the cache. Kept for a later comparison.

    python -m gray.t5 --out <data>/t5                 # every recording of the cache
    python -m gray.t5 --out <data>/t5-test <sequence id>

The cache (STEER's egoprimo/preprocess.py) holds per recording sentences.json and CLIP ViT-L/14 features of every
sentence: text_tokens.npy (per word piece, cut at CLIP's 77) and text_sentence.npy (one vector). This writes the same
for the encoder of T5 (``--weights``, google-t5/t5-base: 768 numbers per word piece), row for row the same sentences:

    <out>/<id>/text_tokens.npy     (S, T, 768) f16   the encoder's output per word piece, the end piece included; T is the
                                                    longest sentence of the recording, shorter ones are filled with zeros
    <out>/<id>/text_lengths.npy    (S,) i16          word pieces per sentence
    <out>/<id>/text_sentence.npy   (S, 768) f16      the mean over a sentence's word pieces (T5 has no sentence vector of its own)
    <out>/<id>/meta.json           counts
    <out>/summary.json             over all recordings: sentences, word pieces (T5 and CLIP), and how many sentences CLIP cut at 77

Nothing is cut: a sentence may be up to ``--longest`` (512) word pieces.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from gray.features import CACHE

MODEL = "google-t5/t5-base"
CLIP_LIMIT = 77


@torch.no_grad()
def encode(sentences: list[str], tokenizer, model, device: str, longest: int, batch: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per word piece (S, T, D), pieces per sentence (S,), mean per sentence (S, D)."""
    tokens, lengths, means = [], [], []
    for start in range(0, len(sentences), batch):
        given = tokenizer(sentences[start : start + batch], padding=True, truncation=True, max_length=longest, return_tensors="pt").to(device)
        out = model(**given).last_hidden_state.float()
        valid = given["attention_mask"].bool()
        out = out * valid[..., None]
        tokens.append(out.half().cpu())
        lengths.append(valid.sum(1).cpu())
        means.append((out.sum(1) / valid.sum(1, keepdim=True)).half().cpu())
    lengths = torch.cat(lengths)
    size = int(lengths.max())
    padded = torch.zeros(len(sentences), size, tokens[0].shape[-1], dtype=torch.float16)
    row = 0
    for part in tokens:
        padded[row : row + len(part), : min(size, part.shape[1])] = part[:, :size]
        row += len(part)
    return padded.numpy(), lengths.numpy().astype(np.int16), torch.cat(means).numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("sequences", nargs="*", help="default: every recording of the cache")
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--weights", default=MODEL, help="Hugging Face name or local folder of a T5 model")
    parser.add_argument("--longest", type=int, default=512, help="word pieces per sentence at most")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--redo", action="store_true")
    args = parser.parse_args()

    from transformers import AutoTokenizer, T5EncoderModel

    if torch.version.hip:
        torch.backends.cuda.preferred_blas_library("cublas")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.weights)
    model = T5EncoderModel.from_pretrained(args.weights).to(device).eval()
    names = args.sequences or sorted(p.name for p in args.cache.iterdir() if (p / "sentences.json").is_file())
    print(f"{len(names)} recordings on {device}, {args.weights}", flush=True)
    began = time.time()
    for i, name in enumerate(names):
        target = args.out / name
        if (target / "meta.json").is_file() and not args.redo:
            continue
        sentences = [s["text"] for s in json.loads((args.cache / name / "sentences.json").read_text())]
        clip_lengths = np.load(args.cache / name / "text_lengths.npy")
        if len(clip_lengths) != len(sentences):
            raise RuntimeError(f"{name}: {len(sentences)} sentences but {len(clip_lengths)} rows of CLIP features")
        target.mkdir(parents=True, exist_ok=True)
        if sentences:
            tokens, lengths, means = encode(sentences, tokenizer, model, device, args.longest, args.batch)
        else:
            width = model.config.d_model
            tokens, lengths, means = np.zeros((0, 1, width), np.float16), np.zeros(0, np.int16), np.zeros((0, width), np.float16)
        np.save(target / "text_tokens.npy", tokens)
        np.save(target / "text_lengths.npy", lengths)
        np.save(target / "text_sentence.npy", means)
        meta = {"sequence_id": name, "model": args.weights, "sentences": len(sentences), "longest": int(lengths.max()) if len(lengths) else 0,
                "pieces": int(lengths.sum()), "cut_at_longest": int((lengths >= args.longest).sum()),
                "clip_pieces": int(clip_lengths.sum()), "clip_cut": int((clip_lengths >= CLIP_LIMIT).sum())}
        (target / "meta.json").write_text(json.dumps(meta, indent=1))
        if (i + 1) % 50 == 0 or i + 1 == len(names):
            print(f"{i + 1}/{len(names)} {name}: {len(sentences)} sentences, longest {meta['longest']} word pieces; {time.time() - began:.0f} s", flush=True)
    metas = [json.loads((args.out / name / "meta.json").read_text()) for name in names if (args.out / name / "meta.json").is_file()]
    total = sum(m["sentences"] for m in metas)
    summary = {"model": args.weights, "recordings": len(metas), "sentences": total, "longest": max((m["longest"] for m in metas), default=0),
               "pieces_per_sentence": round(sum(m["pieces"] for m in metas) / max(total, 1), 1), "cut_at_longest": sum(m["cut_at_longest"] for m in metas),
               "clip_pieces_per_sentence": round(sum(m["clip_pieces"] for m in metas) / max(total, 1), 1),
               "clip_cut": sum(m["clip_cut"] for m in metas), "clip_cut_share": round(sum(m["clip_cut"] for m in metas) / max(total, 1), 4)}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1), flush=True)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
