# The result tables of two papers, with our rows

Assembled 16 Dec 2026 for the project meeting of 17 Dec: the tables of the UniEgoMotion paper (arXiv 2508.01126, Tables 1
and 2) and of the EgoPriMo paper (arXiv 2606.08495, Tables I, II and IV), their printed rows, and our rows with the same
measures. `tables.md` has every number with its source; `tables.html` is the page's version.

| file | what it does |
|---|---|
| `build_tables.py` | writes `tables.md` and `tables.html` from the numbers below and from the notes |
| `read_metrics.py` | reads the stored metric files of UniEgoMotion's scorer |
| `uem_columns.py` | the columns of UniEgoMotion's tables that the notes did not hold, from the stored metric files (`uem_columns.json`) |
| `egoprimo_table1.py` | EgoPriMo's four reconstruction measures by its definitions (one fit per sequence; pelvis error after matching the first frame), from stored predictions (`egoprimo_table1/`) |
| `fore_rest.py` | forecasting errors over the seconds that were not given |
| `semantic.py` | semantic similarity and FID in TMR's feature space, as UniEgoMotion's script computes them, keeping the embeddings so that a subset of clips can be scored; the TMR model and its loader are in `local/stmc/` on the workstation |
| `foot_floor.py` | foot slide, foot contact and "in the air" with UniEgoMotion's functions and a floor per clip, for Nymeria, whose conversion has one floor per 60 s (`foot_floor.json` per folder of results) |
| `fid_why.py` | what the FID of our rows sees, no model run: the recorded clips with the average shape, smoothed, and through our decoder (`gray/steer_as_uem.py write --codec`), the FID split into means and spreads, and how much the joints move (`fid_why.json`) |

Paths are the workstation's. Open cells and what fills them: DESIGN.md, "The two papers' tables with our rows".
