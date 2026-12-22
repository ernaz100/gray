# Slides

One folder per meeting.

| | |
|---|---|
| `2026-12-17/index.html` | the supervision meeting of 17 Dec 2026, 13 slides, in a browser: open the file. Right or space: next; left: back; `n`: speaker notes; `f`: full screen. The clips play while their slide is shown. Fonts load from Google Fonts when online. |
| `2026-12-17/slides.pdf` | the same slides as pictures, one per page, without the clips |
| `2026-12-17/assets/` | the clips (the closed loop in the Replica apartments, 11 Dec; the critic, the sentence chooser, the wardrobe and the expected view, 17 Dec, by `replica/critic_film.py`, `replica/walk_film.py` and `replica/view_film.py`) and the pictures; `office-video.*` is the office clip, whose slide was taken out |
| `2026-12-17/project/` | the deck's source as the slide editor keeps it: `deck.json` (title, order), `deck.css`, one `<section>` per slide in `slides/` |
| `2026-12-17/tables_slides.py` | writes the three table slides from `tables/three.py` and `tables/uem_columns.json` |
| `build.py` | makes `index.html` from a deck folder: `python3 slides/build.py slides/2026-12-17` |

The PDF is made from screenshots of `index.html#1` to `#14` at 1920 × 1080.

`2026-12-17/tables_slides.py` reads `tables/`, which is parked: run it from the tag `full-2026-12-17` (see `archive/README.md`).
