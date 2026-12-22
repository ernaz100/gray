# Gray: where the project stands

As of 8 December 2026. The short version of the results. `HANDOFF.md` says how to work
on the project; `DESIGN.md` has every experiment with its reasoning, in order; `BACKLOG.md` what
is open.

## 1. Goal

A system that takes what a head camera sees and a sentence, generates motion that works in the
scene, and notices when the world differs from what it expected (after Jeffrey Gray's
comparator): predict what the camera will show, compare, stop and replan on a mismatch. The aim
is a closed loop that can be put into a scene and prompted around.

The chain: image and text give the **head path**; the head path gives the **body**. The
**comparator** checks the head path against what the camera sees. Order of work since 24 Nov:
motion quality and comparisons with published models first, the comparator after.

## 2. Rules set by the owner

- **Robot inputs only:** camera image, text, its own head pose. No gaze, no body history at test
  time, no known map. Maps may be used to train and to score.
- **Indoor navigation** in homes.
- **5 s**, and everything judged on homes never seen in training.

## 3. The head path (`gray/head.py`)

A flow model that predicts the clean path from the past head poses, image features, the image
grid of the current frame and the sentence; in training it also predicts how far the way is
free around the camera. Scored on 3,000 held-out moments (`gray/score.py`): does the path go when
the sentence says so, does it reach a named object, does it go through something on the home's
map (`gray/ground.py`: walls, plus what Aria measured in the same place in most recordings).

| Run and sampling | Goes through something | Reaches the named object |
|---|---:|---:|
| `head-v3` (moments) | 40.8 % | 53.7 % |
| `head-v4` (+ image grid) | 36.1 % | 50.4 % |
| `head-v5` (+ free space as a training target) | 33.7 % | 58.0 % |
| `head-v5`, 4 steps | 28.5 % | 61.6 % |
| **`head-v5`, 4 steps, half the starting noise (the planner)** | **17.5 %** | **61.0 %** |
| `head-v8`: V-JEPA 2 clips in place of all DINOv3 inputs, planner | 17.0 % | 51.7 % |
| `head-v9`: DINOv3 as in head-v5 plus V-JEPA history and grid, planner | 17.6 % | 57.8 % |
| Recorded paths | 7.3 % | |

- It goes when told in 85.5 % of the cases (people 92.0 %), reaches a named object in 61 %
  against 25 % with the wrong sentence, and in the first second goes through something as rarely
  as people do.
- Less noise removes detours more than distance (`gray/travel.py`): the path gets a fifth shorter,
  its end moves 9 %. Generated paths are a quarter shorter than recorded ones at the planner setting.
- It does not read unseen rooms well (0.55 m against 0.28 m on training homes); most likely too
  few homes (39). Depth, finer grids, earlier frames and another dataset (Ropedia) did not change that.
- V-JEPA 2 in place of DINOv3 (`head-v8`, 26 Nov): obstacles level, the unseen-room free distance
  slightly better (0.52 m), but the named object reached less often (52 % against 61 %, 58 moments).
  head-v5 stays the planner; both encoders together is the next thing to try.
- Memory (30 Nov): when the place the person goes to is not in view at now (63 % of going moments), both
  head-v5 and head-v8 end within 1 m of it in about 45 % of draws, against 64 % when it is in view. Seeing it
  within the 2 s given does not help, and V-JEPA does not help either. This split is the test for a memory.
- head-v8 on renders of the Loc_08 scene (30 Nov, 200 moments): it keeps working (goes through something in
  10.9 % against 10.1 % on the real clips), with paths 7.6 cm further from the recorded ones.
- Both encoders together (`head-v9`, 1 Dec): the same as head-v5 on obstacles (17.6 %) and path distance,
  named object 58 %. No gain; the encoder is not what limits the model. head-v5 stays the planner.
- The sentence as CLIP's one vector in place of its word pieces (`head-v10`, 7 Dec): the named object is reached in 46 %
  against 61 %, and it goes when told in 76 against 82 %. The word pieces stay.
- **steerv1** (`gray/steer.py`, 8 Dec): one model for head path and body, trained 80,000 steps. From one frame its head path is
  level with head-v5 given one frame (through something 19.0 against 18.3 %, named object 60 against 61 %, goes when told 80
  against 81 %). Run on the workstation. Scored further on 8 Dec (DESIGN.md, last section):
  - Body, all frames seen and no past body: pelvis 6.5 cm against motion-v1's 6.0 cm (4.7 cm with the 2 s of body before), toes
    slide 32.5 against 30.9 cm/s. A little behind.
  - From 30 seen frames (2 s) the next 3 s: 33.5 cm from the recorded path, through something 8.6 % (recorded 5.0 %).
  - The three tasks on 3,663 held-out Nymeria clips in UniEgoMotion's protocol, joint error / aligned, cm, steerv1 against
    the retrained UniEgoMotion: reconstruction 8 s 13.1 / 6.9 against 18.9 / 7.9; generation 0 to 2 s 22.8 / 8.0 against
    58.0 / 10.9; forecasting 2 to 4 s 19.8 / 7.8 against 39.3 / 10.6. EgoPriMo's paper (8 s, its split): 17.60 / 7.54,
    47.7 / 11.3, 45.6 / 11.1.
  - 8 s by chaining two windows (second starts at 3 s, sees the generated 3 to 5 s, no real pictures): generation 50.6 / 8.3
    against the retrained UniEgoMotion's 106.0 / 11.0 and the paper's 47.7 / 11.3; forecasting 2 to 8 s 41.5 / 8.2 against
    72.7 / 10.8 and the paper's 45.6 / 11.1.
  - Replica with the frames just walked as seen frames: every 1 s with 2 s / 4 s seen 33 / 30 of 216 into something (from one
    frame 44, old chain 31). A new plan at every frame runs away (6.7 to 18 m in 8 s, 182 to 216 into something); not diagnosed.
  - Viper: final checkpoint in `gray/runs/steerv1`; all earlier runs moved to `/ptmp/enazaren/gray/archive/runs/`.
  - Replica, 216 starts, each plan from one frame, into something over 8 s: looking again every 4 / 3 / 2 / 1 s 66 / 61 /
    56 / 44, at every frame 88; one look in 5 s 42 (head-v5 chain 36; every second with history 31 over 8 s).
- T5's word pieces in place of CLIP's (`head-v11`, 7 Dec): level with head-v5 (goes when told 82 %, obstacles 18.9 against
  17.5 %, named object 55 against 61 % of 58 moments). No gain, and it trains almost twice as long. CLIP's word pieces stay.

## 4. The body (`gray/motion.py`)

Given the head path, generates the body (pose latents of STEER's motion codec and the pelvis
path). `motion-v1`, 4 steps, noise 0.3, on held-out homes:

- Pelvis 4.7 cm from the recorded one (6.0 cm without its own past; straight under the camera: 22 cm).
- Along generated head paths the head joint stays 13 cm from the camera, as for recorded bodies.
- Toes slide 30 cm/s while down, recorded 26 cm/s.

**HumanML3D for motion quality** (`gray/hml.py`, `gray/place.py`):

- Mixed in without images (`motion-v2`, `motion-v3`): no gain.
- Placed into real recorded frames by rejection sampling: a HumanML3D motion's camera is put on
  the recorded camera, and the pair is kept if over 5 s the path stays on walked floor, no body
  part is inside a wall, and legs, trunk and head are clear of what stands in the room (a 3D map
  from the measured points); hands may touch things. 6.6 % of 612,416 draws pass, 36,766 pairs.
  Recorded bodies pass the same rule in 88 %, so it errs on the strict side.
- Trained with these pairs (`head-v7`, `motion-v4`): no gain. Collisions 17.8 against 17.5 %,
  goes when told 80.0 against 82.0 %, named object 54 against 61 % (58 moments), body unchanged.
  HumanML3D has now been tried three ways without a gain on our measures; `head-v5` and
  `motion-v1` stay the models.

## 5. Against published models

**UniEgoMotion** (released model, on its own Ego-Exo4D validation data, no text). Ours is the
chain trained on its training data (`ee-head-v1`, `ee-motion-v1`). `gray/versus_uem.py`, 3,347 to
3,678 clips, 22 joints, 5 s:

| Task | Given | UniEgoMotion | Ours | Pelvis travels: recorded / it / ours |
|---|---|---:|---:|---|
| Generation | the first frame | 33.9 cm | 32.3 cm | 0.76 / 0.59 / 0.72 m |
| Forecasting | 2 s of camera path and images | 30.7 cm | 28.4 cm | 0.75 / 0.41 / 0.73 m |
| Reconstruction | the whole camera path | 9.6 cm | 8.7 cm | fixed by the path |

- Level or slightly ahead in all three; after aligning the pose the two are within 0.3 cm.
- Standing still scores 22 cm in generation and forecasting, better than both: on this data joint
  distance rewards not moving, so travel is reported next to it.
- One saved sample of UniEgoMotion per task; ours varies by 0.3 cm over three seeds.
- Videos on a plain floor: its body often stays where it starts; ours walks, often the wrong way.

**In the paper's protocol** (27 Nov; `gray/as_uem.py`, the v2 models of `gray/flex.py` with a noise level per frame,
all 4,405 clips, UniEgoMotion's own metric script, 22 body joints; the released model gives the paper's numbers here):

| Task, scored over | UniEgoMotion | Ours, its DINOv2 features (v2) | Ours, V-JEPA 2 (v3, 2 Dec) |
|---|---:|---:|---:|
| Reconstruction, whole clip | 10.0 cm | 10.4 cm | 9.9 cm |
| Generation, 0 to 2 s | 22.5 cm | 21.8 cm | 20.3 cm |
| Forecasting, 2 to 4 s | 20.5 cm | 19.6 cm | 19.3 cm |

After aligning the pose: 5.3 / 7.0 / 7.0 (UniEgoMotion) against 6.1 / 7.3 / 7.1 (v2) and 5.7 / 7.1 / 6.9 cm (v3). Ours has the average body shape and no hands; the
recorded body through our decoder alone scores 3.7 cm. Foot slide in their measure is three times theirs, already for
the recorded body through our decoder (open). One seed.

**UniEgoMotion retrained on Nymeria and Ego-Exo4D** (`uem-mix-v1`, 4 Dec; its code, its metric script, one sample), to find the
scoring behind the EgoPriMo paper's UniEgoMotion rows. MPJPE / aligned, cm:

| | Ours retrained | UniEgoMotion in the EgoPriMo paper | EgoPriMo in its paper |
|---|---:|---:|---:|
| Ego-Exo4D, generation, 8 s | 46.7 / 8.4 | 48.8 / 11.6 | 45.2 / 10.6 |
| Nymeria, generation, 8 s | 104.9 / 10.9 | 116.8 / 12.7 | 47.7 / 11.3 |
| Nymeria, forecasting, 8 s | 57.1 / 10.2 | 88.8 / 12.4 | 45.6 / 11.1 |
| Nymeria, reconstruction | 18.6 / 7.9 | 38.9 / 11.1 | 17.60 / 7.54 |

Forecasting over 2 to 8 s only (what is not given): 71.3 / 10.7. Our chain trained on Ego-Exo4D only (v2), on the same 4,909 Nymeria
clips without having seen Nymeria (5 Dec): generation 75.9 / 10.8, forecasting 52.0 / 10.6 (2 to 8 s: 64.0), reconstruction 19.6 / 10.2;
how much each model moves there is not measured yet.

Generation over the whole 8 s is near the paper's rows; reconstruction and forecasting on Nymeria are not (ours is twice as good
in reconstruction, level with what the paper gives for EgoPriMo), and the aligned numbers are lower than the paper's throughout.
The retrained model is worse on Ego-Exo4D than the released one (reconstruction 17.2 against 10.0 cm). Details in `DESIGN.md`.

**EgoPriMo** (our reimplementation; no code was released), 1,500 held-out Nymeria moments, both
given the frame at now and one sentence (`gray/versus_egoprimo.py`):

| | Joints | Pelvis travels | Goes through something |
|---|---:|---:|---:|
| Recorded | | 1.97 m | 3.9 % |
| Standing still | 83.9 cm | 0 | |
| EgoPriMo reimplementation | 76.5 cm | 1.49 m | 27.1 % |
| Ours, from one frame | 52.3 cm | 1.50 m | 12.6 % |
| Ours, from one frame, full noise | 61.9 cm | 2.11 m | 26.1 % |

Part of the gap is sampling (ours with reduced noise, it without), part is that the test samples
are our kind. The owner decided not to pursue it further.

## 6. The comparator (parked)

Predicts the image feature (`compare-v2`) or the 7 x 7 grid (`compare-v3`) along the head path
with its uncertainty. Calibrated, and turning is explained away. Alarm rate one second ahead:
5 % on the true frame (by construction), 13 to 16 % on the same unchanged place seen again, 50 %
on the same place another day, 91 % on a different scene. Too many false alarms when nothing
changed. `compare-v4` (revisits as targets) stopped at 2,500 of 20,000 steps.

## 7. In a closed loop, in homes it never saw (Replica, 30 Nov)

`replica/`, on the workstation. The Replica scans rendered with their own renderer (full textures; Habitat only gives
vertex colours, which the model cannot read), walkable floor from Habitat's navigation mesh, collisions by the rule of
our maps. Every second the planner (head-v5) sees the rendered view, plans 5 s, and the first second is walked.

- **Does it read the pictures?** Free distance in view, one frame, no text: 0.76 m error in Replica against 0.62 m on
  held-out Nymeria homes and 0.34 m on a training home; in the 9 apartments it follows the truth (rank correlation 0.60
  against 0.76), in the offices and single rooms it does not. The benchmark uses the apartments.
- **Does it get there?** 216 episodes, "C walks towards the <object>.", the object 2 to 6 m of walking away, 12 s:

| Sentence | There at some time | There at the end | Steps refused (would be inside something) |
|---|---:|---:|---:|
| The object's | 31 % | 20 % | 14.1 % |
| Another object's (same starts) | 23 % | 12 % | 14.9 % |
| None | 7 % | 6 % | 6.7 % |

- A sentence makes it walk, and walking finds many objects; what the sentence says adds 8 points (95 %: +2 to +15).
- It does not search (object behind at the start: 15 %), gets stuck (a fifth of the episodes stand at an obstacle for
  3 s or more and never arrive), and does not stop (a third of the arrivals have left again by the end).
- **Against blind walking** (same starts, same speed): straight ahead 6 %, a random wanderer 10 %, the shortest way 96 %.
  The planner is 21 points above the wanderer and 65 below what can be reached.
- **Sliding along an obstacle** in place of refusing the step changes nothing (31 %; the held fifth stays held).
- **No stop rule in the plan:** at the object the 5 s plan still goes 1.6 m (1.9 m elsewhere).
- **The comparator in the loop** (`compare-v2`; expectation, mismatch, another plan): it reads Replica (surprise 1.10 as
  on Nymeria) but does not see the plan fail (AUC 0.53 to 0.59 for the seconds held at an obstacle), and taking another
  plan does not help even when a bumper triggers it (31.0 % against 31.0 %; surprise 31.5 %, random 33.3 %). The lack is
  the other plan, not the noticing.
- **The two papers' tables with our rows** (16 Dec, `tables/tables.md`, page view "Tables"): every measure of the UniEgoMotion
  and EgoPriMo papers' tables for our rows; semantic similarity and FID were added with the published TMR model
  (`tables/semantic.py`; the released UniEgoMotion reproduces its paper's values). On held-out Nymeria steerv1 scores
  similarity 0.86 / 0.81 / 0.78 and FID 0.23 / 0.31 / 0.39 (reconstruction, forecasting, generation); our EgoPriMo 0.88 /
  0.83 / 0.80 and 0.11 / 0.11 / 0.12; the EgoPriMo paper prints FID 0.03 on its own clips. Why ours is high (same evening, no training): the
  recorded Nymeria bodies through our frozen body decoder alone, no model, score 0.094, so that is the floor of every row
  of ours; 0.036 of it is the average body shape we write (UniEgoMotion's code writes the recorded person's: 0.058 that
  way). The same file is 6.2 cm off in joint position before any model (pelvis 4.2 cm; cause open). And the steer rows are
  drawn with 4 steps and reduced noise, where the limbs move 28 % less than recorded: with 20 steps and full noise
  steerv1's FID is 0.126 for 0.227 (joint error 13.8 for 13.1 cm). Training with HumanML3D would change none of this; that
  item was closed with its counts.
  By EgoPriMo's own definition of the reconstruction error (one fit per sequence) steerv1 is at 9.3 cm on our clips, the
  paper at 17.6 on its own. Foot slide and "in the air" on Nymeria are not usable yet: the floor of our Nymeria
  conversion is off (the recorded bodies score 38 % in the air).
- **Room for a reward** (16 Dec, `blind_steer.py --choose 8 --by reward`, steerv2-expect80, 216 Replica starts, no training): of
  8 plans drawn each second, walking the one the map and the object's place favour gives 78 arrivals (first drawn 58; by
  the map alone 60) and 26 walks into something (36; 19). With the object behind: 8 of 107 (5). The model's own plans
  hold a way to an object ahead much more often than a turn towards one behind.
- **Our office as a scene** (16 Dec; iReplica's scan TUB_2OG and its three recordings, on the workstation, `data/ireplica/`):
  downloaded and understood so far that Habitat draws the scan from the recorded camera poses and shows what the video
  shows. The scan has no ceiling and no glass (21 to 42 % of a view black in four of six views). The map of where one can
  walk is built (290 m2; the recorded cameras are over scanned floor in 97 to 100 % of the frames, over blocked cells only
  where the person sits or bends over a table; glass walls are missing from it). First runs of steerv1
  in it (`office/starts.py`, `office/score.py`; starts taken from the recorded walks, one a second; named things are the
  dataset's doors, chairs, tables and sofa): of 102 starts with a named thing, 7 go into something (16 by the whole body;
  1.9 % of the body inside) and 10 come within 1 m of the thing, all with it ahead (10 of 53; 0 of 49 behind); it goes the
  recorded person's way in 46 of 69, where walking straight ahead would in 41. With "C walks forward." on 181 starts: 12 into
  something, the person's way in 66 of 127 (64 straight ahead). Licence: research only, not to be passed on; the files stay out of the repository.
- **The tables filled, and what the rows say** (night of 16 to 17 Dec; DESIGN.md, section of 17 Dec; `tables/tables.md`): our
  Nymeria rows were written again with the recorded person's shape, as UniEgoMotion's code writes its own, the steer models
  as the planner draws and with 20 steps and full noise; UniEgoMotion with a sentence (`uem-text-v1`, trained to its end
  on Viper the same night) and the released model were scored on the same 3,663 held-out clips. Joint error in cm,
  reconstruction / forecasting over 2 to 4 s / generation over 0 to 2 s: steerv1 12.6 / 19.5 / 22.7; our EgoPriMo 12.9 /
  23.1 / 30.4 (the paper: 17.6 after one fit per sequence on its own clips, by which definition steerv1 scores 8.9);
  UniEgoMotion with the sentence 13.5 / 31.3 / 40.6, with it withheld 14.9 / 39.0 / 57.7; retrained without text 18.9 / 39.3
  / 58.0; as released 23.4 / 43.2 / 46.5. FID: UniEgoMotion with the sentence 0.030 / 0.046 / 0.034, steerv1 with full noise
  0.092 / 0.106 / 0.110 (0.193 / 0.278 / 0.358 as the planner draws), our EgoPriMo 0.078 / 0.081 / 0.087; our decoder alone
  costs 0.058, which is now what keeps ours above. Two cautions found the same night: a body that holds the recorded
  starting pose scores 18.5 cm in generation over 2 s, below every model, so that column does not show that a model
  beats standing; and steerv1's pelvis is 12.7 cm off after matching the first frame where UniEgoMotion's is 8.4.
  The foot measures on Nymeria now use a floor per clip (`tables/foot_floor.py`): recorded bodies 3.8 cm from it, ours
  4.0 to 4.3 cm.
- **steerv1's model trained on Ego-Exo4D** (night of 16 to 17 Dec, `gray/steer_ee.py`, two hours on Viper, no text): on the
  UniEgoMotion paper's own 4,405 validation clips, by its scorer, it scores 9.3 / 15.4 / 17.9 cm (reconstruction /
  forecasting over 2 to 4 s / generation over 0 to 2 s) as the planner draws, where UniEgoMotion prints 10.0 / 20.6 / 22.6
  and our earlier chain `ee-v3` scored 9.9 / 19.3 / 20.3; with full noise 10.1 / 18.4 / 21.6 and FID 0.050 / 0.057 / 0.061
  (the paper: 0.027 / 0.047 / 0.043). Behind in foot slide (7.6 for 3.6). EgoForce, the supervisor's comparison, prints
  7.3 cm online in its own protocol, given the wrists (its table is a block of our reconstruction table since 17 Dec: our
  wrists 14.7 cm for its 7.6, joint rotation 0.508 for its 0.138). A body that holds the recorded starting pose scores 14.2 and 13.2 cm
  in forecasting and generation there, ahead of the paper's row and of ours, so only the reconstruction number carries
  weight.
- **A chooser of sentences above the model** (17 Dec, `replica/chooser.py`; for "let Astra drive the character", no API used):
  every 2 s one of five sentences the model follows is chosen while steerv1 walks. With a chooser that reads the map, the
  ceiling for any agent: in 16 s 121 of 216 walks reach the object (one fixed sentence: 90), 47 of 107 with the object
  behind (17), 35 walk into something (65). In 8 s it reaches no more (44 and 44) and halves the collisions (16 for 33).
- **A critic that picks among drawn plans** (17 Dec, `replica/critic.py`; first step of the reward item, the model untouched):
  trained on maps of places the test never uses, given only the plans and the view. Of 8 plans steerv2 draws each second,
  walking its pick goes into something in 24 of 216 starts for 36 (the map's pick: 19), or, with the predicted gain towards
  the object in the rule, arrives in 67 for 58 (map and object: 78). With the object behind nothing changes. One run.
- **Videos of the critic, the chooser and the office** (17 Dec, `replica/critic_film.py`, `replica/walk_film.py`): the two walks
  side by side in the scan from above with the 8 sampled plans of each look and the critic's prediction for each (starts
  178 and 212, two of the 15 where the pick keeps the walk out of something; 3 go the other way); the chooser against the
  fixed sentence over 16 s; four office starts with the recorded person's path; and what steerv2 expects to see, decoded
  frame by frame beside the camera's view with the mismatch under it (`replica/view_film.py`, all six stored walks); and the
  wardrobe walk beside the same start with nothing in the way (`walk_film.py` with a boxes file, starts 105 and 33). On the slides of 17 Dec
  (`slides/2026-12-17/assets/`).
- **How much of the body is inside the scene** (15 Dec, `replica/penetration.py`; the measure of LINGO and COINS on the
  stored Replica walks, with an inside-test built for scans): steerv1 5.6 % of the body's vertices (4.4 % 0.10 m or deeper),
  steerv2 5.4 %, our EgoPriMo 23.9 % (paper: no such number; its joint errors 17.60 / 47.7 / 45.6 cm, ours 10.4 / 66.1 /
  28.9). By the body 56 of steerv1's 216 walks go into something, by the pelvis rule 33; blur raises it (67 to 84), holes do
  not lower it (50 and 56), which the pelvis rule had said.
- **steerv1 in the Loc_08 viewer** (15 Dec, `gray/scene_worker.py --one-run steerv1`): the viewer of the recorded home now
  runs steerv1 in place of head-v5 and motion-v1, as one look: the recorded frame nearest to the spawn and the sentence in,
  5 s of head path and body out (0.7 s per prompt). On the workstation: `scene_server.py --local "<worker command>"`, no
  cluster needed. Not yet: a new plan every second (would take the nearest recorded view at each step). Loc_08 is a home
  the model was trained on.
- **Other sentences on the same starts** (15 Dec, `replica/prompt_score.py`, steerv1, 216 Replica starts): "turns to the left" /
  "right" are followed (153 / 167 walks have turned that way after 2 s, base 31 / 41); "stops in front of it" is followed and
  the object lost (185 stand at the end for 61; 3 within 1 m of it for 44); "turns around and walks towards" turns round in 37
  of the 107 starts with the object behind (base 3) and still rarely arrives (7 for 3); "walks past" is read as "walks towards"
  (44 within 1 m either way, none passes; "past" is in 12 of 39,130 training sentences).
- **A decoder for views, and steerv2's expected views drawn** (15 to 16 Dec, `gray/view_decoder.py`, `replica/view_show.py`;
  the list's "DINO decoding"): a generator of the 224 px view given only DINOv3's class token (after RCDM; a transformer of
  59 M parameters on Stable Diffusion's latents, flow matching), trained 300,000 steps on 1.57 million Nymeria and 135,000
  Replica views (`view-decoder-v1`, 17 hours on Viper). On the Replica test apartments, never seen: with guidance 4 the token
  asked for is the nearest of 512 to the drawn picture's in 59 % (25 % without guidance; Nymeria 55 % without), 15 dB against
  the real view: the kind of room and the big things, not the particular objects. The nearest other real view is nearer in
  token terms (0.61 against 0.98), so a library of real views would show a token more sharply. steerv2's expected views on
  six walks, drawn: in four the camera's kind of room, coming closer; in one a kitchen for a hallway; in one the camera ends
  up at a wall and the expectation walks on through the door (error 0.8 to 1.4 there, 0.2 to 0.4 in a walk that goes well;
  one walk, not a count). From the third second of a plan the expected token no longer tells its frame from the one a
  second away (48 %, chance 50; 79 % in the first second).
- **A wardrobe in the way** (17 Dec, `replica/box_kind.py`; one of six queued walks ran): a thing of 0.6 x 1.0 x 2.0 m
  appearing 1.5 m ahead, 37 % of the view, is walked through in 105 of 142 starts (the small box: 136); 21 walks go round
  it. A box in the scan's own look and one beside the way are built and placed, not walked yet.
- **Cheaper scans and a box in the way** (15 Dec, `replica/scan.py`, 216 starts, steerv1 looking again every second): blurred
  textures give more collisions (46 to 60 for 33) at the same arrivals; holes in the scan make it walk less and arrive less
  (19 to 25 for 44); colours per vertex cost little. A cardboard box drawn into the way is walked through whether it appears
  at 2 s or stood there from the start (136 and 116 of 142; walks with merely changed views pass that place in 125 to 133),
  though it is in view until the end and the free distance read off the view drops with it. steerv2's mismatch does not rise
  with the box (0.93 with and without).
- **The baselines in the same apartments** (2 Dec, `replica/blind_*.py`; one first view in, 8 s out, 216 starts): the EgoPriMo
  reimplementation walks 4.0 m and goes into something in 131 clips, 59 of them at a place the first view did not show;
  UniEgoMotion as released walks 1.2 m and goes into something in 14, 10 of them at such a place. Videos with the body as a mesh
  in the scan are on the workstation.
- **Ours on those starts, same rule** (2 Dec, `replica/blind_ours.py`, no step refused): in the first 5 s it goes into something
  in 36 of 216 clips with one look (EgoPriMo 95, UniEgoMotion 6) and in 18 when it looks and plans again every second; over 8 s
  31 against EgoPriMo's 131, at the same distance walked (3.9 against 4.0 m).
- **V-JEPA 2 as the planner's features there** (2 Dec, head-v8 for head-v5, same starts, looking again, 8 s): goes into something in
  20 clips against 31, within 1 m of the named object in 31 against 41, walks 3.5 against 3.9 m. Neither difference is clear
  (paired 95 %: 0.0 to 10.2 and -0.9 to 9.7 points). No sign yet that V-JEPA generalises better.
- This is the first test of the stated goal, and the model is far from it. The open-loop numbers above did not show
  that. Replica's pictures are a handicap of unknown size.

## 8. Open


See `BACKLOG.md` and section 8 of `HANDOFF.md`.

## The same object in Nymeria and in Replica: DINOv3 against V-JEPA 2 (2 Dec 2026)

`replica/same_object.py`, pictures chosen by eye (`replica/same_object_picks.json`), numbers in `replica/same_object_result.json`.
63 Nymeria views and 61 Replica renders of a table, sofa, bed, door, kitchen counter or stairs. DINOv3 ViT-S class token;
V-JEPA 2 ViT-L of a clip that repeats the picture 16 times, mean over its tokens.

| | nearest picture in the other data set shows the same class (N->R / R->N) | cosine across data sets, same class / other class |
|---|---|---|
| DINOv3 class token | 78 % / 75 % | 0.357 / 0.197 |
| V-JEPA 2 still clip | 51 % / 57 % | 0.794 / 0.756 |
| chance | 17 % | |

With each data set's mean feature subtracted: DINOv3 79 % / 80 %, V-JEPA 2 54 % / 51 %. V-JEPA 2 finds everything alike
(another class in the other data set is already at 0.76), so its high cosine between a real view and a render says less than
it seemed. Limits: 124 hand-picked pictures; V-JEPA 2 is given still clips; small DINOv3 against large V-JEPA 2; Replica's
stairs are one staircase in six arrangements. The planner comparison in Replica (head-v5 against head-v8) was taken off the
slides: neither was clearly better there.
