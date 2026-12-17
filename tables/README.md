# The result tables of two papers, with our rows

Assembled 16 and 17 Dec 2026 for the project meeting of 17 Dec: the tables of the UniEgoMotion paper (arXiv 2508.01126, Tables 1
and 2) and of the EgoPriMo paper (arXiv 2606.08495, Tables I, II and IV), their printed rows, and our rows with the same
measures. `summary.md` is the short version, one table per task; `tables.md` has every number with its source; `tables.html` is the page's version of those.

| file | what it does |
|---|---|
| `three.py` | the three tables the page's view "Tables" shows: one per task, every measure the two papers report, the rows they print, and ours (`three.md`) |
| `compact.py` | the short tables, ours against the baselines, one per task and four numbers a row (`summary.md`; the page's view "Tables" shows them first) |
| `build_tables.py` | writes `tables.md` and `tables.html` from the numbers below and from the notes |
| `read_metrics.py` | reads the stored metric files of UniEgoMotion's scorer |
| `uem_columns.py` | gathers every number of our rows into `uem_columns.json`, which `build_tables.py` reads: the stored metric files of UniEgoMotion's scorer, forecasting over the seconds not given, and the results of `semantic.py`, `foot_floor.py` and `egoprimo_table1.py` (17 Dec) |
| `egoprimo_table1.py` | EgoPriMo's four reconstruction measures by its definitions (one fit per sequence; pelvis error after matching the first frame), from stored predictions (`egoprimo_table1/`) |
| `fore_rest.py` | forecasting errors over the seconds that were not given |
| `semantic.py` | semantic similarity and FID in TMR's feature space, as UniEgoMotion's script computes them, keeping the embeddings so that a subset of clips can be scored; the TMR model and its loader are in `local/stmc/` on the workstation |
| `foot_floor.py` | foot slide, foot contact and "in the air" with UniEgoMotion's functions and a floor per clip, for Nymeria, whose conversion has one floor per 60 s (`foot_floor.json` per folder of results) |
| `stand_still.py` | a reference row for generation and forecasting: the recorded starting pose held for the clip, written in the prediction format and scored like any row |
| `fid_why.py` | what the FID of our rows sees, no model run: the recorded clips with the average shape, smoothed, and through our decoder (`gray/steer_as_uem.py write --codec`), the FID split into means and spreads, and how much the joints move (`fid_why.json`) |

Paths are the workstation's. To rebuild: `python uem_columns.py` (the workstation's `env-uem`), then `python3 build_tables.py && python3 for_page.py --page ../docs/index.html`.
What ran and what the rows say: DESIGN.md, "The two papers' tables with our rows" and the section of 17 Dec after it.
