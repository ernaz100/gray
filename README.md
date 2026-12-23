# Walking through a room from a head camera and a sentence

Given what a head-worn camera sees and one sentence ("C walks towards the sofa."), generate how the head and the body move
over the next 5 s, in a way that works in the room. Then look again and plan again, so that it walks in a closed loop. The
model only gets what a robot would have: the camera image, the sentence and its own head pose. No map, no gaze.

Trained on Nymeria (recordings with a head camera, motion capture and narration, in 49 homes). Tested on Nymeria homes held
out from training, and in a closed loop in nine 3D-scanned Replica apartments that no model was trained on.

## What we know so far

The closed-loop test is the same for every row of this table: 216 starts, each with a named object 2 to 6 m of walking away, 8 s, a new
plan every second from the last 2 s of views. Differences of about 10 starts are within noise; every row is one run.

| | walks into something | comes within 1 m of the object | ... when the object is behind at the start (107) |
|---|---:|---:|---:|
| `steerv1` | 33 | 44 | 3 |
| `steerv2` | 36 | 57 | 5 |
| `steerv2`, a critic picks 1 of 8 plans: fewest collisions | 24 | 50 | 4 |
| `steerv2`, a critic picks 1 of 8 plans: collisions and progress | 28 | 67 | 6 |

**1. One model learns to navigate, to a degree, without being shown a map.** `steerv1` generates the head path and then the
body along it. For comparison, our reimplementation of EgoPriMo walks into something in 120 of the 216 starts. The limits are
clear: it hardly ever finds an object that starts behind it, and it walks through a wardrobe that suddenly stands in the way
in 105 of 142 starts.

**2. Predicting the next views has not paid off.** `steerv2` also generates what the camera should see along the plan. That
does not improve its motion on recordings, making a new plan when the real view differs from the expected one is no better
than making one on a clock, and the expected view does not tell a good plan from a bad one.

**3. First experiment: a critic can choose among plans.** `steerv2` draws 8 plans, and a small separate network that sees no
map picks one: 24 collisions for 36 (choosing by the real map gives 19). This is a trial, not a model to build on: it is one
run, and its training data is improvised (steerv2's own plans in the 9 other Replica scenes and in held-out Nymeria homes,
labelled by whether a head could be there).

**4. The head path can be steered by a point ahead, with no new input** (22 and 23 Dec, one run). `steerv3` is
`steerv1` trained with a noise level of its own on every head pose it has to produce. Given one head pose 2 s ahead, turned 60
degrees away from where the person went, its path goes through it: 4 cm from it one frame before and after (`steerv1` 52,
recorded walking 4), largest step 5 cm (`steerv1` 54, recorded 5). Without a point it is as good as `steerv1` (head path 62.3
for 62.2 cm from 1 frame, 35.9 for 36.8 from 30).

In the closed loop (16 s, 216 starts; what leads the walk is read off the map, so this shows steering, not navigation):

| | within 1 m of the object, no wall between | ... object behind (107) | walks into something |
|---|---:|---:|---:|
| `steerv3`, a waypoint every second (place and direction only) | 206 | 101 | 3 |
| the same in 24 HSSD houses (behind: 102) | 205 | 96 | 3 |
| `steerv3`, a sentence every 2 s | 63 | 17 | 12 |
| `steerv1`, a sentence every 2 s | 119 | 47 | 35 |
| `steerv1`, one sentence | 88 | 17 | 65 |

"Into something" follows the hips; by the whole body 44 waypoint walks touch something, 84 in HSSD (`steerv1` with sentences 51), as the
points pass nearer to furniture than a body is wide. Led by sentences alone `steerv3` is clearly worse than `steerv1`; why is
open. Missing: an actor that sets the points from the camera view.
Corrected on 23 Dec: before, an object behind a wall counted as reached and the points led there (212, of which 191 without a wall).

What was tried and parked (comparisons with published models, other image and text encoders, HumanML3D, earlier models) is one
page: [`archive/README.md`](archive/README.md).

## Where things are

Read in this order: `gray/steer.py` (its first 45 lines explain the model), `replica/walk.py`, `replica/critic.py`.

| | |
|---|---|
| **The models** | |
| `gray/steer.py` | `steerv1`: model, training, sampling |
| `gray/steer.py --head-levels frames` | `steerv3`: follows a head pose given ahead; `gray/waypoints.py` tests it |
| `gray/steer2.py` | `steerv2`: the same with the expected view; `steer2_views.py` and `steer2_error.py` measure that view |
| `replica/critic.py` | the critic: collects its data, trains, scores |
| **The closed loop** | [`replica/README.md`](replica/README.md) |
| `replica/walk.py` | walks a model through an apartment |
| `replica/agent_score.py` | the numbers of the table above |
| `scenes/` | HSSD houses for training the waypoint actor; keeps the HumanCLAW benchmark houses out |
| **Scoring on recordings** | |
| `gray/score.py` | are the head paths possible, and do they follow the sentence? |
| **Preparing Nymeria** | [`gray/README.md`](gray/README.md) |
| **Running on a cluster** | [`jobs/clusters/README.md`](jobs/clusters/README.md) |
| `docs/index.html`, `slides/` | the project page (parked work under "Archive") and the slides of past meetings |
| `archive/` | what was parked, and the lab notebook up to 17 Dec 2026 |

"gray" is only the name of the Python package.

## Running it

The data, the trained models and the Python environments are not in the repository. On the workstation they are in
`../local` (`GRAY_LOCAL` moves it), on Viper in `/ptmp/enazaren/gray`.

    cd replica; export DISPLAY=:0        # the renderer needs a display; without one, walk.py waits forever
    PY=../../local/env/bin/python; OUT=../../local/replica_env/runs/blind

    $PY walk.py --out $OUT --every 15 --seen 30 --limit 2                            # steerv1, two starts, under a minute
    $PY walk.py --out $OUT --every 15 --seen 30 --run steerv2-expect80               # steerv2, all 216
    $PY walk.py --out $OUT --every 15 --seen 30 --run steerv2-expect80 --choose 8 --by criticmap    # or: critic
    $PY agent_score.py --out <folder> "a label=$OUT/<walk file>.npz"

`walk.py` overwrites an earlier file of the same settings, also with `--limit`: use another `--out` (with a copy of
`starts.npz` in it) for trials. Over ssh, `XAUTHORITY` has to be set too.

Training, on Viper: `jobs/chain_train.sh 9 jobs/steer.sbatch <new run name> --patches /ptmp/enazaren/gray/grids`.

Tests: `python -m pytest tests/test_frames.py`; `python tests/smoke_steer.py` trains a tiny model on
a made-up world in a few minutes.
