# What was tried and parked

Nothing here is needed to understand or run the current models. The code of all of it was taken out of the tree on 22 Dec
2026 and is complete, and runs, in the tag `full-2026-12-17`:

    jobs/parked.sh        # makes ../gray-full from the tag; on a cluster, submit parked trainings from there

| Parked | What came out | Code in the tag |
|---|---|---|
| **Comparison with UniEgoMotion and EgoPriMo** | On Ego-Exo4D, same clips: reconstruction 9.3 cm joint error for UniEgoMotion's 10.0, but its motion is more realistic (FID 0.027 for our 0.103). On Nymeria: 8.9 cm for the 17.6 in EgoPriMo's paper, on different clips. Generation and forecasting errors mislead: over 2 s a body that does not move beats every model. [`baselines.md`](baselines.md) has the three tables, [`baselines_all_rows.md`](baselines_all_rows.md) every row | `tables/`, `gray/steer_as_uem.py`, `steer_ee.py`, `uem_text.py`, `versus_*.py`, `replica/blind_uem*.py`, `blind_egoprimo*.py` |
| **V-JEPA 2** in place of or beside DINOv3 | no gain: obstacles level, the named object reached less often (52 for 61 %) | `gray/vjepa*.py` |
| **HumanML3D** as extra training motion, three ways | no gain on any measure | `gray/hml.py`, `place.py` |
| **Other text features**: T5, one CLIP vector | T5 level, one vector worse (46 for 61 %) | `gray/t5.py` |
| **Two separate models**, head path (`head-v1` to `v11`) then body (`motion-v1` to `v4`) | replaced by `steerv1`, which is about level with them | `gray/head.py`, `motion.py`, `chain.py`, `replica/loop.py` |
| **The comparator**, an earlier separate view predictor | too many false alarms; a new plan after an alarm did not help | `gray/compare.py`, `alarm.py`, `choose.py` |
| **More homes** (Ropedia), estimated depth, finer grids | rooms not read better | `gray/ropedia.py`, `depth.py`, `probe.py` |
| **Drawing the expected view** as a picture | shows the kind of room, not the particular one | `gray/view_decoder.py`, `replica/view_*.py` |
| **Our office as a scene** | 7 of 102 walks go into something, 10 reach the named thing | `office/` |
| **First experiments** on 8 s windows, checks of maps and features | led to the present samples | `gray/joint.py`, `features.py`, `loop.py`, ... |

## The lab notebook

`notes/` is frozen at 17 Dec 2026 and uses the file names of that time: `DESIGN.md` has every experiment in order (4,400 lines,
search it), `STATUS.md` the results, `BACKLOG.md` what was open, `ABLATIONS.md`, `HANDOFF.md`.

Files that have a new name since: `replica/blind_steer.py` is `walk.py`, `blind_starts.py` is `starts.py`, `blind_score.py` is
`walk_score.py`, `blind_render.py` is `walk_render.py`, `blind_blender.py` is `walk_blender.py`, and `replica/loop.py` is `scene.py` without its old planner.
