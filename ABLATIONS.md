# Ablations to run

Runs that isolate one choice of the model. Open ones first; move a line to "Done" with its result and the DESIGN.md section.
What is being worked on now is in BACKLOG.md.

## The picture inputs of steerv1 (asked by the owner, 9 Dec 2026)

steerv1 reads one DINOv3 vector per seen frame and one DINOv3 grid of the last seen frame (14 x 14 patches averaged 2 x 2 to
7 x 7). `steerv1-vjepa` (being prepared, `gray/vjepa_seen.py`) reads no DINOv3 and no per-frame vector: one V-JEPA 2 grid of
the clip of the seen frames, its newest time slice, 16 x 16 tokens averaged 2 x 2 to 8 x 8. Each of these changes one thing:

- [ ] **Full DINOv3 grid, 14 x 14** in place of 7 x 7 (196 grid tokens). Needs the grids recomputed without averaging (four
      times the 621 GB if for all frames; the frames the moments use are fewer). Known so far: a probe for free space on frozen
      features did no better with 14 x 14 or double resolution than with 7 x 7 (20 Nov, DESIGN.md "The image grid"); no model
      has been trained on 14 x 14.
- [ ] **No grid**: only the DINOv3 vector (class token) per seen frame. No new features.
- [ ] **Full V-JEPA 2 grid, 16 x 16** in place of 8 x 8 (256 grid tokens). Needs `gray/vjepa_seen.py` rerun without averaging
      (four times its storage).

Related, also open:

- [x] **Shifted starts** (9 Dec): `steerv1-fixed` against steerv1, DESIGN.md "steerv1-fixed". Shifting is a small gain: generation
  over 8 s 50.6 against 54.1 cm, forecasting 2 to 8 s 41.5 against 43.1; Replica every 1 s with 4 s seen 30 against 33 starts into
  something, 49 against 37 reach the object. `steerv1-vjepa` cannot shift (its clips are precomputed), so it is compared with `steerv1-fixed`. Archived (user, 9 Dec): a small training detail.
- [ ] **All time slices of the V-JEPA clip**, not only the newest (up to 37 x 64 grid tokens, or pooled).
- [ ] **V-JEPA at 7.5 frames per second** (every second frame): a quarter of the extraction cost for long clips.

## Done

(none yet in this file; earlier encoder comparisons on the head model are in STATUS.md: `head-v8`, `head-v9`, `head-v10`, `head-v11`.)
