# Gray: a comparator for egocentric motion generation

Started 18 Nov 2026. Same problem as STEER (`/u/enazaren/projects/STEER`): from an egocentric
image and a text prompt, generate body motion that works in the scene. The new part is a closed
loop inspired by Jeffrey Gray's comparator: predict what the camera will show, compare with what
it does show while moving, and stop and replan when the two disagree.

## The model as agreed so far

Built in the style of ActionPlan (`STEER/models/ActionPlan-Code`): one token per frame, a plan that
is denoised first and the motion that is denoised given the plan.

| Part of the token | Contents | ActionPlan's counterpart |
|---|---|---|
| Head | head pose (position, 6D rotation) in the frame anchored at "now" | — |
| Feature | DINOv3 class token of the frame, raw 384-d for now | frame-level text latent (the plan) |
| Motion | pose latent and root channels, as in STEER | motion latent |

- **Order.** Image and text give the head path; head path and image give the features along it;
  both give the motion.
- **Three noise levels**, one per part and per frame (ActionPlan has two, and one level per clip
  for its plan). Past tokens are clean because they were observed; future ones are generated.
  "Head clean, feature noisy" is the case the comparator uses.
- **Comparator.** The feature is predicted for the pose the head is really at, not the planned
  one, so a mismatch means the world differs, not that the path was left. On recordings the real
  pose is put into the head part; in a deployed loop the planned path is the executed one.
- **Trigger.** A plain threshold on the mismatch at first. Any trigger replans from the current
  frame; a large one stops first. A predicted uncertainty (ActionPlan already outputs a variance)
  is added only if this fires too often.
- **Replanning.** As ActionPlan's streaming: the last tokens stay fixed at the start of the new
  window. Here that includes the observed features and the real head poses, so the history is in
  the window. Memory beyond the window is deferred.
- **Frame.** Re-anchored at every replan: origin on the floor under the camera now, +z along its
  horizontal view direction now (`gray/frames.py`). In training, "now" is a random token of the
  window and everything before it is history.

## Goal and tests

The goal is a closed loop that can be put in a scene and prompted around.

1. **On Nymeria recordings** (training and first checks): feature prediction against the recorded
   frames; whether mismatches fall on real events; whether replanning on mismatch beats replanning
   at fixed intervals for the same number of replans.
2. **In a rendered scene** (Loc_08, `STEER/egoprimo/scene_worker.py`): the generated head path
   drives the render and the render feeds the comparator.

## Open

- Rendered against real images: if their DINOv3 features differ, the comparator sees a permanent
  mismatch. To check early, at poses where a real frame exists.
- A static reconstruction only surprises with unseen parts; testing the stop needs objects
  inserted or moved in the render. Format of the Loc_08 reconstruction not yet known here.
- Whether the class token is fine enough (experiment 1). Fallback: pooled patch tokens.
- Raw 384-d features against a compressed latent for the generative model.

## Experiment 1: are the features predictable from the head path?

`gray/features.py`, job `jobs/features.sbatch`. Uses STEER's cache of all 1,074 sequences
(`/ptmp/enazaren/nymeria/egoprimo_cache_all`) as it is. A small transformer gets 1 to 30 frames
up to "now" and the head poses of the rest of the 8 s window, and predicts the hidden frames'
class tokens. It is compared on held-out locations with copying the frame at now and with the
same model without poses, by time since now, by turning and by distance.

### Result (18 Nov 2026, job 13289971, 61 min on one MI300A)

20,000 steps each, batch 256, 11 M parameters; 418,757 training windows, 4,096 of the 50,508
held-out windows (6 held-out locations). Mean squared error on standardized features, where 1.0
is predicting the average frame; one frame given. Log:
`/ptmp/enazaren/gray/runs/gray-features-13289971.log`, results in `runs/features-v1/`.

| Time since now | With poses | Time only | Copy |
|---|---:|---:|---:|
| 0 to 0.5 s | 0.284 | 0.282 | 0.268 |
| 0.5 to 1 s | 0.413 | 0.453 | 0.505 |
| 1 to 2 s | 0.493 | 0.583 | 0.681 |
| 2 to 4 s | 0.565 | 0.697 | 0.847 |
| 4 to 8 s | 0.621 | 0.771 | 0.981 |
| All | 0.557 | 0.679 | 0.835 |

- The head path helps: 18 % less error than time only, 33 % less than copying. With 15 frames
  given the error is 0.511.
- It is far from exact in a location never seen: about half of the variance is left after 1 s.
  After a turn of more than 90 degrees the error is 0.83, close to the average frame.
- Within the first half second nothing beats copying, and copying already costs 0.27. The class
  token changes that much between neighbouring frames, which is a floor for any mismatch signal.
- Both models overfit the training locations: the training loss keeps falling (0.33 with poses at
  the end) while the held-out error is flat from step 2,500. So prediction in a known location may
  be much better than these numbers; not measured yet.
- The start-up check passed: re-anchoring at token 0 moves the cached poses by 1.5e-05 at most.

### Known against new locations (18 Nov 2026, job 13297099, `gray/evaluate.py`)

Same models, one frame given, all horizons; up to 8,192 windows per set. `runs/features-v1/evaluate.json`.

| Set | With poses | Time only | Copy | With poses / copy |
|---|---:|---:|---:|---:|
| Windows trained on | 0.360 | 0.491 | 0.815 | 0.44 |
| Training location, unseen recording (57 sequences) | 0.414 | 0.550 | 0.734 | 0.56 |
| Loc_08, unseen recording (1 sequence, a workout) | 0.279 | 0.357 | 0.425 | 0.66 |
| New location (109 sequences) | 0.558 | 0.677 | 0.829 | 0.67 |

- Knowing the location helps: 0.414 against 0.558, and an unseen recording in a known location
  is close to the training windows (0.360). Most of the gap seen in training is the location,
  not memorized windows.
- The unseen recordings are the ones left out for a weak body-clock fit, with more Workout and
  Simon says than average, so their copy error is lower too. Relative to copying, the known
  location still does better (0.56 against 0.67).
- The single Loc_08 recording is a workout in front of a television; it says little about Loc_08.

### Mismatch along recordings (same job, `gray/trace.py`)

Prediction made 1 s earlier from 15 frames, at every frame of four recordings.
`runs/features-v1/trace/` has the traces, plots and sheets of frame pairs.

| Recording | Median | 99 % | Max |
|---|---:|---:|---:|
| Having a meal, new location | 0.31 | 0.65 | 1.82 |
| Game night (table football), new location | 0.23 | 0.90 | 1.53 |
| Where is X, new location | 0.50 | 1.25 | 1.97 |
| Workout, Loc_08 | 0.20 | 0.70 | 1.25 |

What the peaks show, from looking at the 16 largest per recording:

- Overall, the largest are fast turns of 60 to 110 degrees into parts of the room not seen in the
  last second, and doors, cupboards or the fridge filling the view.
- With the head nearly still, they are the wearer changing the scene (closing the fridge, opening
  a drawer or the washing machine, pulling the shower curtain), another person walking through,
  and the wearer's own arms, hands or hair in front of the camera.
- So the signal does react to real changes, and peaks are 3 to 6 times the median. But the
  wearer's own body in view produces peaks of the same size, which a comparator would have to
  explain away. In the full model the planned body motion is known and could do that.
- "Head nearly still" only tests yaw and position. Looking up or down is not excluded, and some
  of those peaks are a change of pitch.
- Cut windows (77 tokens) and whole windows (120) agree on the same frames to within 3 %.

Not answered: whether a threshold separates the events one wants (a blocked path, a moved object)
from the rest. That needs labelled events or a rendered scene with inserted objects.

## Experiment 2: the joint model

`gray/joint.py`, job `jobs/joint.sbatch`, local check `tests/smoke_joint.py`. Built 19 Nov 2026;
not trained on Viper yet.

- **Token.** Head (9), feature (384), motion (32 pose latents and 4 root channels), all
  standardized and in the frame anchored at now (`frames.anchor`, `frames.anchor_root`).
- **Network.** One plain transformer (width 512, 8 layers) over the 120 frame tokens and the CLIP
  text tokens. Each part's noise level is embedded and added to its token.
- **It predicts the clean value, not the velocity.** With velocity as the target, the made-up
  test did not learn the features at all: the output would have to reproduce 384 values of
  noise per token. Sampling turns the prediction into a velocity.
- **Training.** Now is one of the first 30 tokens; everything up to now is clean. In 25 % of the
  clips the body motion up to now is not given (a cold start). The later frames are noised by
  stage: head (25 %), feature given the head (25 %), motion given both (25 %), feature given
  head and motion (10 %), three independent levels (15 %). Text is dropped in 10 %.
- **The fourth stage** is not part of the agreed order. It is there to measure whether knowing
  the body motion makes the features more predictable (the wearer's arms in view, experiment 1).
- **Comparator.** One step from pure noise gives the expected feature along a given head path.
  It is the same quantity experiment 1 regressed, so its error can be read against 0.557
  (one frame given) and 0.511 (15 frames given).
- **Evaluation during training**, held-out locations, warm start (1 s of history) and cold start
  (one frame, no body): the whole chain sampled (head and pelvis error against staying in
  place), the expected feature along the real head path with and without the real body, and
  the motion sampled along the real head path and features. Joint errors in cm need STEER's
  codec and are left for a separate script.
- **Not in this experiment:** the replanning loop itself (trigger, stop, continue from the last
  tokens). It needs this model first.

### Result (19 Nov 2026, job 13305584, 2 h 23 min on one MI300A)

100,000 steps, batch 128, 27.5 M parameters. 1,024 held-out windows (6 held-out locations), all
horizons. Log `/ptmp/enazaren/gray/runs/gray-joint-13305584.log`, run `runs/joint-v1/`.

| Test | Warm start (1 s given) | Cold start (1 frame, no body) |
|---|---:|---:|
| Expected feature along the real head path (MSE) | 0.477 | 0.524 |
| The same with the real body motion given | 0.477 | 0.522 |
| Copying the frame at now | 0.815 | 0.840 |
| Experiment 1, same quantity (4,096 windows) | 0.511 | 0.557 |
| Motion along real head path and features: pelvis | 7.0 cm | 8.5 cm |
| Motion along real head path and features: body yaw | 10.7° | 15.3° |
| Whole chain, one sample: head position | 50.8 cm | 63.2 cm |
| Staying in place: head position | 52.2 cm | 56.5 cm |
| Whole chain, one sample: pelvis | 43.3 cm | 56.9 cm |

- The feature part is a little better than experiment 1's dedicated model (0.477 against 0.511).
- Giving the body motion does not change the feature error. The class token's expected value
  does not become more predictable from the body.
- Given the real head path, the pelvis is placed to 7 cm. Placement was STEER's main error.
- One sampled head path is as far from the recorded one as staying in place (closer only in the
  first second: 10 against 13 cm), and its heading is further off (40° against 34°). One sample
  against one recording cannot tell a wrong path from another valid one; that needs several
  samples per window and a look at whether the paths follow the text.
- Held-out losses were still falling slowly until about step 85,000 (feature 0.294, head 0.087).

### Head paths: wrong, or valid but different? (19 Nov 2026, job 13329680, `gray/paths.py`)

376 held-out windows with narration, 10 head paths each, warm start; head position error in cm
over all horizons (4 to 8 s in brackets). `runs/joint-v1/paths.json` has the cold start too.

| | cm |
|---|---:|
| One draw, real text | 50.8 (74.9) |
| Best of 10 draws | 29.4 (39.7) |
| Expected path (one step, no sampling) | 39.8 (58.5) |
| Staying in place | 51.8 (74.2) |
| Distance between two draws | 44.5 (66.5) |
| One draw, no text | 55.6 (83.3) |
| One draw, text of another window | 69.8 (106.1) |

- The paths are valid but different: the best of 10 is far closer than staying, and the model's
  expected path beats staying by 23 %. One draw scores like staying only because the draws are
  44 cm apart from each other.
- The text is used: the wrong text is worse than none, none is worse than the real one, and
  with the same noise another text moves the path by 48 cm.
- How far the head ends up from now is predicted with a correlation of 0.82 (recorded 0.86 m,
  generated 0.78 m), so the model knows whether the person walks or stays.
- The narration describes what happens in the window, so the text tells the model about the
  future, as a prompt would. Best of 10 is lower than one draw by selection alone; read it
  against the spread.

## Experiment 3: the replanning loop along recordings

`gray/loop.py`, job `jobs/loop.sbatch`. Built 19 Nov 2026.

- **One planning step** (`loop.plan`): with the last second given, generate head path, features
  and motion for the next 5 s, and predict the expected feature of every frame. On a recording
  the prediction is made along the real head path; deployed, along the planned one.
- **Mismatch:** mean squared difference between the predicted and the observed feature,
  averaged over 0.2 s. The prediction is the one made when the plan was made, so its age grows.
- **Test:** for every now on a 0.2 s grid of a recording, the plan and the prediction are
  computed once. Triggers are then replayed on these tables at many settings: fixed interval,
  random, mismatch over a threshold, mismatch relative to what is usual at the plan's age, and
  an oracle that sees the plan's real head error. They are compared by the head and pelvis
  error of the plan in use, at the same number of replans per minute.
- **Limits.** Windows are cut to 6 s so every now lies in a cached window. The camera follows
  the person, so a replan does not change what happens next; the test only asks whether a
  mismatch marks the moments where a plan has gone stale. Stopping, and the loop in a rendered
  scene, are not part of it.

### Result (19 Nov 2026, job 13332434, 5 min)

12 recordings in the six held-out locations, 183 minutes, 10 sampling steps per part. Head
position error (cm) of the plan in use, by replans per minute. `runs/joint-v1/loop/`.

| Trigger | 15 | 20 | 30 | 45 | 60 |
|---|---:|---:|---:|---:|---:|
| Fixed interval | 27.1 | 21.5 | 15.8 | 11.5 | 9.0 |
| Random moments | 29.7 | 26.5 | 21.2 | 15.8 | 12.0 |
| Mismatch over a threshold | 26.9 | 22.1 | 17.1 | 13.1 | 10.2 |
| Mismatch relative to the plan's age | 29.2 | 25.1 | 20.2 | 14.7 | 12.0 |
| Oracle (sees the head error) | 19.6 | 14.7 | 10.5 | 7.8 | 6.5 |

- The mismatch trigger does not beat fixed intervals: equal at 15 replans per minute, 5 to 14 %
  worse above. It is clearly better than random moments, so it is not noise, but most of that is
  the plan's age, which the raw mismatch grows with: the age-corrected one is no better than random.
- The oracle is about 30 % better than fixed intervals, so well-timed replans would help. The
  mismatch does not find those moments.
- A likely reason: on a recording a plan goes stale because the person takes another of the
  valid paths (44 cm between two draws, see above), and that is not something the camera shows
  along the real head path. A deployed loop executes its own plan, so this cause does not exist
  there; what is left for the comparator is a world that differs, and recordings cannot test it.
- Pelvis errors follow the same order (fixed 11.8, mismatch 13.2, oracle 8.8 cm at 30 per minute).
- Cut and whole windows agree: expected head error and mismatch differ by under 1 % on the same frames.

## The rendered scene (looked up 19 Nov 2026, nothing built)

Both open points are answered by STEER's reconstruction work on MPI (`~/projects/STEER/nymeria_reconstruction`,
data under `/scratch/inf0/user/enazaren/nymeria/loc08_scene` and `.../splats`; not on Viper, not committed).

- **Two renderable scenes of Loc_08.** A painted mesh scene (annotated walls, floors, doors and
  ShapeR furniture meshes, coloured from the head cameras; `loc08_scene/paint_v2/scene_painted.glb`,
  rendered with pyrender) and Gaussian splats (`splats/loc08`, `splats/loc08_v2`).
- **Objects can be moved or added in the mesh scene.** Every piece of furniture is its own mesh
  with an id (83 fixed, 14 that moved between recordings). In a splat that is much harder.
- **Rendered and real features differ a lot** (`loc08_scene/dino/dino_compare.json`, 3,239
  held-out poses, cosine of the DINOv3 class token to the real frame): next real frame 1 s later
  0.80, painted scene 0.45, splat 0.44, a real frame from elsewhere 0.34. With people masked:
  0.54 and 0.55. Blurring the real frame by 8 px alone gives 0.66, so missing detail is the main
  cause; people, the missing ceiling and tone are smaller.
- **Decision (user, 19 Nov):** inside the simulation the comparator works on features of
  rendered images only. That needs the model to predict rendered features, so the scene has to
  be rendered along the recorded Loc_08 head paths, encoded with DINOv3, and the joint model
  trained or fine-tuned on those features in place of the real ones.

## The head path first (from 19 Nov 2026)

Decision (user, 19 Nov): get the first stage right before going further, the head path from
text and the egocentric view. Two standing rules came with it:

- **Robot inputs only.** The model gets nothing a robot would not have: camera image, text, its
  own pose. No gaze, and the head-path runs get no human body motion as history.
- **Indoor navigation.** Standing around and outdoor walks are not what the model is for.

What follows was built for that, in this order. Where things are: `README.md`.

### Pinhole image features (`gray/rectify.py`, `gray/pinhole.py`; 19 Nov, job 13346903)

The cache's features are the DINOv3 class token of the whole Aria fisheye frame (112 degrees
across, 1408 x 1408 in `preview_rgb.mp4`, stored upright), squeezed to 224 x 224. A robot camera
is a pinhole camera, so the features were recomputed on a pinhole view cut out of every frame with
the recording's lens calibration: along the Aria camera axis, 79.6 degrees wide and high (focal
600 at 1000 px, the camera of the rectified frames the Loc_08 reconstruction was built from),
cut out at 896 px and averaged down to 224.

- 1,074 recordings, 17.7 M frames, 13 GB in `/ptmp/enazaren/gray/pinhole`.
- Check: the fisheye frame encoded again matches the cache (cosine 0.996 median, 0.988 worst).
  Pinhole against fisheye feature of the same frame: cosine 0.80.
- The stored video is the sensor image turned clockwise in every recording (measured from gravity).

The Unitree G1 was looked at and set aside for now: its RealSense D435i colour camera is 69 x 42
degrees and, by Unitree's robot description (`d435_joint`, pitch 0.831 rad), mounted 47.6 degrees
below level on a head without a neck. That view is recorded completely by the fisheye in only 21
to 60 % of the poses of two recordings checked (`gray/views.py`). Not verified on a robot.

### Navigation subset of windows (`gray/census.py`; 19 Nov, jobs 13350161 to 13368416)

Of 499,834 windows, 49 % stay within 0.5 m of where they start and 35 % get 1 m or further.
Text and movement agree: of windows whose text does not mention walking, 4 % get 1 m or further.
About 104,000 windows name a destination (a verb of going, a direction word and a thing).

The subset keeps every window that gets 1 m or further and a random 12 % of the others, indoor
only: no outdoor activities (hike, fresh air); with a room map, at least 80 % of the recorded
head path over annotated floor; without a map, only activities labelled indoor. 161,964 windows;
with the usual split 134,974 for training and 19,121 held out. File:
`/ptmp/enazaren/gray/runs/census/navigation.npz`.

### Room maps (`gray/layout.py`; 19 Nov, job 13368415)

NymeriaPlus annotates walls, floors, doors, windows, stairs and furniture as 3D boxes for 953 of
the 1,100 recordings; recordings of one location share a world frame. STEER's
`scenebench/scene/nymeria.py` merges them (walls with door openings cut out, furniture as it stood
in each recording). `gray/layout.py` draws that on a 5 cm grid seen from above, one per storey:
floor, wall (0.3 to 1.5 m above the floor), furniture with its kind, stairs. 939 recordings,
435,217 windows, 74 MB.

What looking at wall crossings of recorded paths showed (`gray/crossings.py`, with video frames):
none was a real wall. They were doorways and closet doors without a door box, an attic without
annotated floor above the ground-floor walls, stairs, and a roof deck. Hence:

- every point is looked up on the storey its head height belongs to; near annotated stairs walls
  are not checked; a head that fits no annotated floor is "unmapped" and not checked;
- where a recorded pelvis path passes through a wall, a doorway of 0.4 m is opened (3.4 % of the
  wall cells). Recorded paths then touch no wall by construction, so the test of the maps is the
  control: recorded head paths turned by 90 or 180 degrees touch a wall in 33 and 36 % of the
  subset windows (53 and 55 % of those that get 2 m or further).

Furniture is not a hard obstacle for a head: recorded heads are inside beds, couches, chairs and
tables (sitting, leaning). All locations with all paths: `gray/atlas.py`, pictures in
`/ptmp/enazaren/gray/atlas` (45 locations, 209 km of head path).

### Scoring a head path without the recorded one (`gray/navigate.py`, `gray/score.py`)

Several valid paths exist for one text, so distance to the recorded path says little. On
held-out subset windows with a map, 8 paths are drawn per window from 1 s of history, and scored:
touches a wall; enters furniture other than beds, couches, chairs and tables; gets 1 m or
further, against whether the text mentions walking; ends within 1 m of an object the text names,
where the person really walks up to it from 1.5 m or further. Controls: the text of another
window, the recorded path, the recorded path turned by 90 degrees.

Results on the same 3,000 held-out windows (20 Nov; `joint-v1` job 13378328, `head-v1` jobs
13378326 and 13378327). `head-v1` is `gray/joint.py` with only the head path in the loss, trained
on the subset with pinhole features and no body history.

| Windows that get 1 m or further (2,331) | joint-v1 | head-v1 | recorded | recorded, turned 90 deg |
|---|---:|---:|---:|---:|
| Touches a wall | 18.4 % | 20.9 % | 0 % | 40.3 % |
| Gets 1 m or further | 66.9 % | 79.6 % | 90.3 % | |
| Distance to the recorded path, one draw / best of 8 | 107.6 / 63.6 cm | 105.9 / 62.0 cm | | standing still 125.8 cm |

| Gets 1 m or further when the text... | joint-v1 | head-v1 | recorded |
|---|---:|---:|---:|
| mentions walking | 67.8 % | 77.9 % | 83.0 % |
| does not | 4.0 % | 7.6 % | 6.7 % |

Destination (64 windows): ends within 1 m of the named object in 33.6 % (joint-v1) and 32.0 %
(head-v1) of the draws, against 20.3 % and 25.0 % with another window's text.

Reading: the subset makes the model move as often as people do; neither model avoids walls
(one path in five), which one summary vector per frame cannot be expected to teach.

### The image grid (`gray/patches.py`; 20 Nov, job 13408001)

The patch tokens of the same DINOv3 pass on the pinhole view, 14 x 14 averaged 2 x 2 to a 7 x 7
grid of 384 numbers, kept for the frames that can be "now" in a subset window (the first 30 frames
of each). The model attends to the grid of the frame at now like it attends to the text; the
class token stays the thing that is predicted for the comparator. `head-v2` is `head-v1` plus the
grid (jobs 13408002, 13408003); result below when it is in.

### Moments: samples that start where a sentence starts (`gray/tracks.py`, `gray/moments.py`, `gray/head.py`, `gray/score.py`; 20 Nov)

Weaknesses of the 8 s windows for a model that is to be prompted:

- the text of a window is every sentence overlapping it, so depending on where "now" falls a
  sentence may describe what already happened or what starts seconds later;
- history is at most 2 s and usually less; the horizon varies between 6 and 8 s;
- whether a window "goes" is measured from its first frame, not from now.

Nymeria's narration describes a recording in consecutive pieces of 5 s, one sentence each (median
34 words). A moment is one such piece: now is the frame where the sentence begins, the text is
that sentence, and the 5 s it describes are what is predicted, from the 2 s before. In training
now is moved by -5 to +15 frames and the history is cut to a random length.

- `gray/tracks.py` writes the head path of each recording as one track, read from the trajectory
  as the cache did (checked against the cache's windows), in a ground frame with +y up.
- `gray/moments.py` lists the moments with the same labels and the same indoor navigation rule as
  the windows, measured from now, and holds out the same locations.
- `gray/head.py` is a model for the head path only: past poses and image features, the sentence,
  optionally the image grid; flow model that predicts the clean path.
- `gray/score.py` is `gray/navigate.py` for moments.

### Collisions: all obstacles, not only walls (user, 20 Nov)

The aim is paths that collide with nothing. So far the trusted measure was walls, because a head
is legitimately inside furniture when its owner sits or leans. `gray/score.py` therefore counts

- **touches a wall**: any point of the path in a wall cell;
- **moves through furniture**: any point inside furniture of any kind while the head moves faster
  than 0.5 m/s. Sitting down and leaning over a counter are slow, walking through a sofa is not;
- **collides**: either of the two.

The recorded paths give the floor of each measure (walls: 0 by construction of the maps;
furniture: whatever people really do). What the maps do not have cannot be checked: other people,
pets, things that were moved during a recording, small objects on the floor. `gray/navigate.py`
(the windows) still reports the older "enters hard furniture" measure.

## Review by another model, and the plan that follows (20 Nov 2026)

The user had the repository reviewed by another model. Its points, and what was decided.

**Not adopted as stated**

- "The image grid already helps in head-v2 (90.5 against 96.1 cm in the training log)." Those two
  numbers are not comparable: for grid models the in-training check gives no body history, for
  head-v1 it still did, although head-v1 never saw body history in training. Only `navigate.py` on
  the same windows compares them.
- "The grids do not cover moments." True when written; the all-frames run (`patches.py --all`,
  job 13426460, folder `grids/`) removes the restriction.

**Done right away**

- Text guidance at sampling (`gray.head.sample(guidance=...)`, `score.py --guidance`): each step
  uses  without text + guidance x (with text - without text). No retraining; training already
  drops the text for 10 % of the samples.
- Generated rotations are made proper rotations in `gray.frames.matrix` (Gram-Schmidt).
- The in-training "goes" rule in `gray/head.py` now is the scoring rule (gets 1 m or further).
- Watch training against held-out loss on moments: 40,000 steps are about 130 passes over
  39,130 moments.

**Next, in this order**

1. A probe (`gray/probe.py`): can the distance to the nearest obstacle in 16 directions be read
   off the image features, with the room maps as truth? For the class token and for the 7 x 7
   grid. If a small probe cannot read obstacles from the features, a generator will not avoid them.
2. One model on moments with: grids of several past frames, each cell tagged with the direction
   it looks in (known camera, relative pose); the local free space or obstacle distances from the
   maps as an extra output during training only; short goal prompts ("go to the sofa") built from
   the destinations `gray/census.py` extracts, mixed with the narrations; training on all indoor
   moments before the navigation subset if the small set overfits.
3. The body as a separate model given the head path (Experiment 2: pelvis 7 cm from the recorded
   one when the head path is given), after the head path avoids obstacles.

**Open, the user's decision**

- The comparator. The review argues that predicting the class token cannot tell "the world
  changed" from "I turned into a room I had not seen", and proposes (a) to re-check the old plan
  against the new image with the head-path model and replan when the model wants to change it,
  and (b) to compare predicted and observed features only along the planned path, with a
  predicted uncertainty. (b) stays with Gray's sensory prediction; (a) does not, and may also
  fire when the model merely prefers another valid path. Both can be tested once the head path is good.
- The closed-loop test in Loc_08 with four cases (clear path, turning into an unseen room, an
  object moved into the path, an object moved off the path). Agreed in principle; rendered images
  give features that differ from real ones (cosine 0.45), which has to be solved first.

### The comparator as a tracking filter (20 Nov)

A second note from the review, adopted as the working view of option (b) above. A Kalman filter
predicts the next measurement, takes the difference to the real one, and judges that difference
relative to how uncertain the prediction was. The comparator does the first two and thresholds
the raw difference. What is missing is the uncertainty:

- turning into a room that was not in view gives a large difference that is expected (the
  feature error reached 0.83 after turns of more than 90 degrees in new rooms): no alarm;
- a change in a place that was in view gives a difference against a confident prediction: alarm.

Consequences: predict an uncertainty with the feature and threshold the difference divided by it;
compare in a space with little variation that does not matter for walking (features along the
planned path, obstacle distances) rather than the class token of the whole image; and separate
two reactions, a routine replan on a clock (Experiment 3: as good as replanning on mismatch) and a
stop when a confident prediction is contradicted.

Limits: it only helps where confident predictions are actually good (the error floor is 0.27 at
half a second); a learned uncertainty has to be checked against the real error; with 2 s of
history little counts as "seen"; behind a corner the possible views are several different ones,
which one uncertainty value blurs.

First test, nothing trained (`gray/spread.py`, `jobs/spread.sbatch`): the joint model draws the
feature of each future frame several times along the real head path; the variance between the
draws is its uncertainty. Does it rise with the real error, with turning and with time, and is
the error divided by it steadier than the raw error? Recordings have no unexpected changes, so
this shows only whether expected surprises are removed. Result below when it is in.

#### Result of the uncertainty test (20 Nov, job 13427832, `joint-v1`, 1,024 held-out windows, 8 draws)

The spread between draws follows the real error closely: rank correlation 0.86 over 107,520 frames.

| Head has turned since now | Mismatch | Spread | Mismatch / spread |
|---|---:|---:|---:|
| 0 to 15 deg | 0.333 | 0.159 | 2.36 |
| 15 to 45 deg | 0.518 | 0.270 | 2.09 |
| 45 to 90 deg | 0.669 | 0.358 | 1.98 |
| 90 deg and more | 0.749 | 0.414 | 1.87 |

- The raw mismatch is 2.25 times as large after the largest turns as after the smallest; divided
  by the spread it is 0.79 times. The expected surprise of turning is removed (slightly more than
  removed). The same holds over time since now (ratio 2.45 in the first second, 2.09 after 4 s).
- The model is too sure of itself: a calibrated spread would give a ratio near 1, it is about 2,
  and nearly 3 where the spread is smallest.
- The ratio is only a little steadier than the raw mismatch (90th percentile 1.63 against 1.92
  times the median, 99th 2.59 against 2.72), so a threshold on it would not be much sharper yet.

So an uncertainty signal is in the model without training for it, and it removes the effect of
turning. Whether the ratio reacts to a real change of the world cannot be seen on recordings.

#### Result of the probe (20 Nov, job 13427833, `gray/probe.py`; 118,313 training frames, 17,545 from held-out locations)

Mean absolute error in metres of the distance to the nearest obstacle, directions inside the
camera's view (ahead and 22.5 degrees to either side):

| Probe | Walls only (mean distance 2.80 m) | Walls or furniture (1.39 m) |
|---|---:|---:|
| Constant (median per direction) | 1.35 | 1.04 |
| Class token, linear / hidden layer | 0.81 / 0.78 | 0.79 / 0.75 |
| Grid 7 x 7, linear / hidden layer | 0.71 / 0.65 | 0.68 / 0.67 |

To the sides and behind every probe stays near the constant (walls: 1.03 to 1.14 against 1.23 and
1.21), as it must, since that is out of view.

Reading: the features do carry the room, and the grid carries more than the class token, but
not much more (0.65 against 0.78 m for walls, 0.67 against 0.75 m with furniture), and an error
of two thirds of a metre is too coarse to steer around a chair. A single 7 x 7 grid without any
geometry is therefore not expected to make the head path avoid obstacles by itself. This supports
step 2 of the plan above (several frames, each cell tagged with where it looks, obstacle distances
as a training target). Limits of the probe: it is small and briefly trained, and it is not told
how far the camera is tilted down.

## Getting the image features right: the test bed (from 20 Nov 2026, `gray/probe.py`)

Decision (user, 20 Nov): iterate on the image features until something lets the room be read
off them, before training more generators. `gray/probe.py` is the test bed: a fixed set of
frames with their pinhole images (30 per recording, 939 recordings, 27,976 frames, 16 GB in
`/ptmp/enazaren/gray/probeset`), the true distance to the nearest obstacle in 16 directions from
the room maps, and small probes fitted per candidate feature. A candidate costs minutes.

### Round 1 (jobs 13430206 to 13433316)

Two flaws of the test were found by looking at frames (`probe.py look`) and fixed first:

- A head inside the footprint of a sofa or over a table made every distance zero. The piece of
  furniture the camera is in or over no longer counts for that frame.
- Depth Anything V2 (metric, indoor) gives distances that are too large for our wide view; the
  best single factor on the training locations is 0.55.

Error in metres inside the camera's view on held-out locations (24,438 training frames, 3,538
held-out), and how well "an obstacle within 1 m straight ahead" is told apart (AUC):

| Features | Walls | Walls or furniture | Obstacle ahead | ...where the truth is under 1 m | 1 to 2.5 m | 2.5 m and more |
|---|---:|---:|---:|---:|---:|---:|
| Constant | 1.35 | 1.12 | 0.50 | 0.71 | 0.57 | 2.71 |
| Camera tilt and height only | 1.26 | 1.07 | 0.66 | 0.75 | 0.52 | 2.51 |
| Class token | 0.81 | 0.98 | 0.77 | 0.79 | 0.73 | 1.71 |
| DINO grid 7 x 7 | 0.77 | 0.91 | 0.80 | 0.79 | 0.80 | 1.30 |
| Depth (large) | 0.64 | 0.85 | 0.83 | 0.60 | 0.56 | 1.78 |

DINO at 14 x 14 and at double resolution are within noise of 7 x 7; the three depth sizes of each
other. Reading obstacle distances off the depth by geometry, without a probe, gives 0.98 m for
walls or furniture after scaling (1.8 m before).

Reading:

- Every feature tells open space from closed space: where the next obstacle is 2.5 m or further
  away the error halves against the constant. That is all they tell. Where an obstacle is closer
  than 2.5 m, which is three quarters of the in-view directions, no probe beats the constant.
- 44 % of the in-view directions have an obstacle within 1 m. People stand at counters and
  tables; such an obstacle is below the camera's view unless the person looks down. A single
  frame cannot show it, whatever the feature.
- The probes are also short of data: the 7 x 7 grid scored 0.65 (walls) with 118,000 frames and
  0.77 with 24,000.

So the choice of feature is not the bottleneck in this test; the single frame and the target are.
Next: score only obstacles that can be in view (needs the height of each piece of furniture in
the maps), and give the probe several frames with their poses.

### Round 2: only what the camera can see, and earlier frames (20 Nov, jobs 13447338 to 13447398)

The maps now store the lowest and highest point of every piece of furniture. A third truth,
"seen", counts an obstacle only if some point between its bottom and top falls inside the image.

- The explanation given after round 1 was wrong. Of the in-view directions with an obstacle
  within 1 m, the camera can see the obstacle in 95 %. Scored on "seen" the probes are no better
  than on all obstacles (constant 1.14, class token 0.99, DINO grid 0.85, depth 0.85 m).
- Earlier frames do not help the probe. On 94,669 training and 14,040 held-out frames that have a
  7 x 7 grid now, 1 s ago and 2 s ago:

| Probe | Walls | Walls or furniture | ...where under 1 m | Obstacle ahead (AUC) |
|---|---:|---:|---:|---:|
| Constant | 1.32 | 1.09 | 0.68 | 0.50 |
| Grid of now | 0.64 | 0.73 | 0.61 | 0.87 |
| Grids of now, 1 s and 2 s ago, with camera poses | 0.66 | 0.74 | 0.61 | 0.86 |

With four times the frames the one-frame grid probe is clearly better than in round 1 (0.73
against 0.91 m), so the probes of round 1 were limited by data. What stays: for obstacles closer
than 1 m no probe, not even one on metric depth, is better than the constant by more than 0.1 m.

Open question: is that the features, or is the truth itself only accurate to about half a metre
at close range? The furniture is annotated as boxes, which enclose empty space (the legs of a
table, the gap behind a chair), and things move. Next check: the recordings come with the
semidense point cloud of Aria's SLAM, real measured points in the same world frame. Obstacle
distances from those points, against the distances from the boxes, show how far the maps can be
trusted at close range, and could replace them as the truth.

### head-v2: windows with the 7 x 7 grid of the frame at now (20 Nov, jobs 13408002, 13447325)

Same 3,000 held-out windows as joint-v1 and head-v1 above.

| Windows that get 1 m or further (2,331) | head-v1 | head-v2 | recorded |
|---|---:|---:|---:|
| Touches a wall | 20.9 % | 18.2 % | 0 % |
| Gets 1 m or further | 79.6 % | 81.2 % | 90.3 % |
| Distance to the recorded path, one draw / best of 8 | 105.9 / 62.0 cm | 101.8 / 58.9 cm | |

Goes when the text mentions walking 79.3 % (head-v1 77.9 %), when it does not 7.7 % (7.6 %).
Destination (64 windows): ends within 1 m of the named object in 41.0 % of the draws (head-v1
32.0 %), with another window's text 23.2 % (25.0 %).

Reading: the grid helps a little everywhere and most where an object is named, but one path in
five still touches a wall. Training took 4 h 43 min against 2 h 23 min without the grid.

### head-v3: the head path on moments (20 Nov, jobs 13447315 to 13447321 on the test partition, `gray/head.py`, `gray/score.py`)

39,130 training moments, pinhole class token per past frame, no image grid, 40,000 steps (about
50 min of training, run as 15-minute pieces that resume). 3,000 held-out moments with a room map, 8 draws.

| Moments that go 1 m or further (2,158) | Generated | With another moment's text | Recorded | Recorded, turned 90 deg |
|---|---:|---:|---:|---:|
| Touches a wall | 17.6 % | 17.8 % | 0 % | 39.5 % |
| Moves through furniture | 37.1 % | 31.9 % | 20.2 % | 57.4 % |
| Collides (either) | 45.6 % | 40.2 % | 20.2 % | 69.8 % |
| Gets 1 m or further | 88.3 % | 69.0 % | 100 % | |

Distance to the recorded path: one draw 75.5 cm, best of 8 43.8 cm, standing still 112.9 cm.

| Gets 1 m or further when the sentence... | Generated | Recorded |
|---|---:|---:|
| mentions walking (2,208) | 85.9 % | 92.0 % |
| does not (792) | 13.6 % | 15.9 % |

Destination (58 moments): ends within 1 m of the named object in 53.7 % of the draws, at least
one of 8 draws in 84.5 %, with another moment's text 24.4 %; median distance at the end 0.87 m
(start 1.97 m, other text 1.76 m).

Reading:

- Aligning text and now works. The model goes when the sentence says so nearly as often as
  people do, and it reaches a named object in half of the draws against a third to two fifths on
  windows (head-v1 32 %, head-v2 41 %; different samples, so only roughly comparable).
- It does not avoid obstacles better: 17.6 % of the paths touch a wall.
- The furniture measure has a high floor: recorded paths "move through furniture" in 20 % of the
  moments that go. Either the 0.5 m/s rule is too loose or the boxes are larger than the
  furniture; the point-cloud check proposed above would tell.
- Mild overfitting: the held-out loss is flat from step 25,000 (0.116 to 0.117) while the
  training loss keeps falling (0.104 to 0.087); the sampled paths still improve a little until 35,000.

Text guidance at sampling (`score.py --guidance`, jobs 13450934, 13450935) does not help:

| Guidance | Goes when told | Collides (moments that go) | Destination | ...at least one of 8 |
|---|---:|---:|---:|---:|
| 1 (none) | 85.9 % | 45.6 % | 53.7 % | 84.5 % |
| 2 | 89.4 % | 49.5 % | 52.6 % | 75.9 % |
| 3.5 | 91.3 % | 52.9 % | 51.7 % | 69.0 % |

It makes the model go more often, but into more obstacles, no closer to the named object, and
with less variety between draws. Left at 1.

### head-v4: moments with the 7 x 7 grid of the frame at now (21 Nov, jobs 13426460 and 13426479)

The grids now exist for every frame of every recording (`/ptmp/enazaren/gray/grids`, 621 GB,
1,074 recordings). head-v4 is head-v3 plus the grid of the frame at now; same 3,000 held-out moments.

| Moments that go 1 m or further (2,158) | head-v3 | head-v4 | Recorded | Recorded, turned 90 deg |
|---|---:|---:|---:|---:|
| Touches a wall | 17.6 % | 14.5 % | 0 % | 39.5 % |
| Moves through furniture | 37.1 % | 33.9 % | 20.2 % | 57.4 % |
| Collides (either) | 45.6 % | 41.0 % | 20.2 % | 69.8 % |
| Gets 1 m or further | 88.3 % | 87.5 % | 100 % | |
| Distance to the recorded path, one draw / best of 8 | 75.5 / 43.8 cm | 71.5 / 41.5 cm | | standing still 112.9 cm |

Goes when the sentence mentions walking 85.5 % (head-v3 85.9 %), when it does not 12.0 %
(13.6 %). Destination (58 moments): 50.4 % of the draws end within 1 m (53.7 %), with another
moment's text 22.4 % (24.4 %). Held-out loss 0.1147 (0.1174), still flat from step 30,000.

Reading: as on windows (head-v1 to head-v2: 20.9 to 18.2 %), the grid takes about three points
off the wall rate and a little off everything else, and leaves text following and destinations
where they were. It is worth keeping and it is not the fix.

### The room maps against Aria's measured points (21 Nov, `gray/cloud.py`, job 13467373, 24 held-out recordings)

Aria's SLAM stores measured 3D points per recording (171 M in these 24, 44 % within the
recommended uncertainty limits). Counted on the maps' grid at body height, and compared where
the head came within 3 m.

A first run showed that the cloud contains the wearer: 84 % of the recorded head positions lay in
cells "occupied by points" (arms, hands, body seen by the cameras). Cells within 0.3 m of the
recorded head path are therefore cleared. Points on other people and on the wearer's arms beyond
0.3 m remain; there is no observation time per point on disk to filter them by.

| Check | Result |
|---|---|
| Outline cells of furniture boxes with a measured point within 10 / 20 / 30 cm | 76 % / 84 % / 88 % |
| Wall cells with a measured point within 10 / 20 / 30 cm | 72 % / 84 % / 90 % |
| Cells occupied by points that are further than 20 cm from any wall or furniture of the map | 33 % |
| Recorded head positions moving faster than 0.5 m/s that are inside a furniture box | 10.7 % |
| In-view directions of test-bed frames where map and points agree on the nearest obstacle within 0.3 m | 29 % (median difference 0.60 m) |

Reading:

- The boxes are where the furniture is: three quarters of their outline have a measured point
  within 10 cm. The maps are not misplaced.
- The maps are incomplete or the cloud is not clean: a third of what the points show at body
  height is not near anything in the map. Part of that is clutter and unannotated things, part
  is people. The two cannot be separated with the data on disk.
- The boxes include space that people walk through: one moving head position in nine is inside
  a furniture box.
- As a yardstick for the distance to the nearest obstacle the two sources agree poorly, but the
  cleared corridor and the remaining points on people both distort exactly that number, so it
  does not settle which is right.

Conclusion: walls are a trustworthy measure (the turned-path control, and probes read them to
0.64 m at a mean of 3 m). Furniture boxes are good enough to say roughly where furniture is and
not good enough to score or train close-range avoidance to a few decimetres. The point cloud as
stored cannot replace them, because of the people in it. Not run on all 118 held-out recordings;
the 24 answer the question as far as this data can.

### How accurate is the estimated depth? (21 Nov, `gray/cloud.py depth`, jobs 13477713 and 13478085)

Question (user): with a depth map, could furniture hits be judged more accurately than with the
boxes? Only if the depth is accurate, and the Aria glasses have no depth sensor, so it would be
estimated. Test: Depth Anything V2 (metric, indoor) against the points Aria measured, projected
into 3,538 test-bed frames of the 118 held-out recordings (2.5 M cells of the 28 x 28 depth with
at least five points; the near end of the points in a cell counts as the visible surface).

| Depth model (large) | Median error | 0.5 to 1 m | 1 to 2 m | 2 to 4 m | Within 10 % | Within 25 % |
|---|---:|---:|---:|---:|---:|---:|
| One scale factor for all frames | 0.26 m | 0.17 | 0.28 | 0.52 | 26 % | 53 % |
| One factor per recording | 0.26 m | 0.16 | 0.28 | 0.54 | 26 % | 54 % |
| One factor per frame | 0.23 m | 0.13 | 0.24 | 0.50 | 32 % | 59 % |

- The model's depth is 2.4 times too large for our view (measured / estimated 0.42), and the
  factor varies from frame to frame (0.32 to 0.56 for 10 to 90 % of the frames).
- Even with the best factor per frame, which needs the measured points, half of the cells are
  off by more than a fifth. The small and base models are within 0.03 m of the large one.
- Reading the depth as distance along the line of sight instead of along the optical axis is worse (0.30 m).
- The measurement is rough itself: points on people are in the cloud, a cell is 2.8 degrees wide,
  and points behind the visible surface can be the nearest ones measured. The true error is
  somewhat smaller than these numbers, not several times smaller.

Conclusion: this depth is no finer a yardstick than the boxes, so no depth-based collision
measure is built. As an input it was the best single-frame candidate in the test bed, but by a
small margin, and this explains why.

## A truth without the furniture boxes, and the feature comparison redone (21 Nov 2026, `gray/ground.py`)

Decision (user, 21 Nov): a known map of the scene is not an acceptable input. And since the
furniture boxes are too rough, the feature comparison against them says little about furniture
and has to be redone on a better truth.

`gray/ground.py` builds that truth per location from all its recordings together:

- **free**: within 0.2 m of a pelvis position that moved faster than 0.4 m/s while the head was
  more than 1.2 m above the floor. People do not walk through things. Two looser versions were
  tried and rejected by looking at the picture (`ground.py --show`): every place a head was, and
  head positions moving fast; both mark sofas, beds and counters as free, because heads are over
  them when sitting and sweep over them when leaning.
- **blocked**: the walls of the room maps, and cells at body height in which Aria's SLAM measured
  points in at least 30 % of the location's recordings (at least 3). Furniture that stands still
  repeats; people do not, except on the paths everybody takes, which are free.
- everything else is unknown.

45 locations, `/ptmp/enazaren/gray/ground/<location>.npz`; the well-measured points of each
recording are kept in `ground/points/`. In the picture of Loc_08 the free cells are the corridors
between the furniture and the repeatedly measured cells fill the furniture boxes.

For a frame, "walkable" is how far the free cells reach along a direction and "blocked" where the
first blocked cell begins; the true free distance lies between. Where they agree within 0.3 m
their mean is the target "free"; that holds for 94 % of the in-view directions of the held-out
test-bed frames (mean 1.43 m, under 1 m in 52 %).

### Features on the free distance (jobs 13481583 to 13481587; 24,438 training and 3,538 held-out frames)

Error in metres inside the camera's view, and telling "free for less than 1 m straight ahead" (AUC):

| Features | All | Under 1 m | 1 to 2.5 m | 2.5 m and more | Blocked ahead (AUC) |
|---|---:|---:|---:|---:|---:|
| Constant | 1.16 | 0.47 | 0.99 | 2.96 | 0.50 |
| Camera tilt and height only | 1.08 | 0.58 | 0.72 | 2.62 | 0.68 |
| Class token | 0.88 | 0.74 | 0.67 | 1.47 | 0.84 |
| DINO grid 7 x 7 | 0.82 | 0.69 | 0.68 | 1.27 | 0.84 |
| Depth (large) | 0.74 | 0.42 | 0.52 | 1.71 | 0.87 |
| Depth (large) with camera tilt | 0.71 | 0.44 | 0.46 | 1.62 | 0.89 |

Reading:

- On a truth that can be trusted the candidates separate. Depth is clearly best where it
  matters, within 2.5 m: 0.44 and 0.46 m against 0.69 and 0.68 m for the DINO grid.
- The DINO features tell open from closed (best beyond 2.5 m) but place a near obstacle worse
  than the constant does (0.69 to 0.74 against 0.47 m under 1 m).
- The grid is hardly better than the class token within 2.5 m.
- Depth improves with the camera tilt, as geometry should; the DINO features do not.
- All probes are short of data (24,438 frames), so the absolute numbers understate every candidate.

So the feature that is best for avoiding furniture is depth, not a finer DINO grid.

### Round 2 on the free distance (21 Nov, jobs 13488552 to 13488555)

| Features (24,438 training frames) | All | Under 1 m | 1 to 2.5 m | Blocked ahead (AUC) |
|---|---:|---:|---:|---:|
| Depth Anything V2 large, with camera tilt | 0.71 | 0.44 | 0.46 | 0.89 |
| ZoeDepth, with camera tilt | 0.75 | 0.61 | 0.49 | 0.87 |
| Depth and DINO grid together, with camera tilt | 0.81 | 0.66 | 0.66 | 0.83 |

| DINO grid 7 x 7 (94,669 training frames) | All | Under 1 m | 1 to 2.5 m | Blocked ahead (AUC) |
|---|---:|---:|---:|---:|
| Constant | 1.09 | 0.61 | 0.68 | 0.50 |
| Grid of now | 0.63 | 0.47 | 0.50 | 0.89 |
| Grids of now, 1 s and 2 s ago, with camera poses | 0.63 | 0.49 | 0.50 | 0.89 |

- A second depth model is no better than the first.
- Giving the probe depth and grid together is worse than depth alone: with this little data the
  larger input overfits. A statement about the probe, not about the features.
- The amount of data matters as much as the feature: the DINO grid with four times the frames
  (0.63 m, AUC 0.89) is level with depth on the small set. At equal data depth is ahead; depth on
  the large set has not been measured, because depth exists only for the test-bed frames.
- Earlier frames still add nothing in a probe.

Where this stands: the best probes tell "blocked within 1 m ahead" at 0.89 and place the end of
free space to about half a metre. That is coarse, not good enough to say the features separate
free space from furniture. The probes are small and short of data, so the generator itself,
trained on all moments with the free distance as an extra target, is the next and better test.

### Scoring paths on the new truth (`gray/score.py`, jobs 13489903 and 13489905)

The furniture-box measure is replaced. A path "moves through something blocked" if a point lies
in a blocked cell of `gray/ground.py` while the head moves faster than 0.5 m/s, and the share of
its moving points that lie where people are known to have walked is reported.

| Moments that go 1 m or further (2,158) | Recorded | Recorded, turned 90 deg | head-v3 | head-v4 |
|---|---:|---:|---:|---:|
| Touches a wall | 0 % | 39.5 % | 17.6 % | 14.5 % |
| Moves through something blocked | 7.3 % | 71.3 % | 40.8 % | 36.1 % |
| Moving points where people walked | 98.3 % | 55.3 % | 81.3 % | 84.1 % |

The measure separates far better than the boxes did (recorded 7 % against turned 71 %; with the
boxes 20 % against 57 %), and it shows the size of the problem: more than a third of the
generated paths go through something, where the wall rate alone suggested one in seven. The
7 % on recorded paths are heads over blocked cells while moving (leaning, reaching).

### head-v5: the free distance as a training target (21 Nov, job 13504033)

head-v4 plus one extra token that has to say, during training only, how far the way is free
around the camera at now (16 directions, walked distance and distance to the first blocked cell,
from `gray/ground.py`). The token reads the past frames, the text and the image grid but not the
future path; the path tokens can read it. Same 3,000 held-out moments.

| Moments that go 1 m or further (2,158) | head-v4 | head-v5 | Recorded | Recorded, turned 90 deg |
|---|---:|---:|---:|---:|
| Touches a wall | 14.5 % | 13.4 % | 0 % | 39.5 % |
| Moves through something blocked | 36.1 % | 33.7 % | 7.3 % | 71.3 % |
| Moving points where people walked | 84.1 % | 85.3 % | 98.3 % | 55.3 % |
| Distance to the recorded path, one draw / best of 8 | 71.5 / 41.5 cm | 69.5 / 42.5 cm | | |

Destination (58 moments): 58.0 % of the draws end within 1 m of the named object (head-v4
50.4 %), at least one of 8 in 89.7 %, with another moment's text 24.8 %; median distance at the
end 0.76 m. Goes when the sentence mentions walking 85.5 %, when not 12.3 %.

The model's own free distance, inside the camera's view, on held-out locations: off by 0.57 m
(walked) and 0.61 m (blocked) from step 5,000 to the end. On the training moments it falls to
0.28 m (all directions).

Reading:

- A small gain on every obstacle measure and a larger one on destinations, so the target is kept.
- The free distance does not generalise: 0.28 m on locations the model was trained on, 0.57 m on
  new ones, and no better than the small probes (0.63 m for the same grid). There are only 39
  training locations; the model learns their rooms, not how to read a room from an image. More
  steps cannot fix that. A feature that already carries geometry from many scenes can, which is
  the case for the depth below.

### Depth for all frames (`gray/depth.py`, job 13503360)

Depth Anything V2 (metric, indoor, base) on the pinhole view of every frame, 28 x 28 cells:
1,074 recordings, 26 GB in `/ptmp/enazaren/gray/depth`. Against the depth stored in the test bed
(other code, frame by frame): median difference 0.9 %, at most 1.5 % in any recording.
head-v6 is head-v5 plus this depth for the frame at now: the depth of each cell of the image
grid, and one token with the distance to the nearest thing at body height in 16 directions, read
off the depth with the camera's tilt and height (`gray.probe.from_depth`), both scaled by 0.42.

### head-v6: estimated depth as input (22 Nov, job 13518809)

head-v5 plus the depth of the frame at now (per cell of the image grid, and as 16 distances at
body height read off the depth). Same held-out moments.

| Moments that go 1 m or further | head-v5 | head-v6 |
|---|---:|---:|
| Touches a wall | 13.4 % | 13.0 % |
| Moves through something blocked | 33.7 % | 34.1 % |
| Moving points where people walked | 85.3 % | 85.5 % |
| Free distance in view, held-out (walked / blocked) | 0.57 / 0.61 m | 0.55 / 0.60 m |
| Destination: ends within 1 m | 58.0 % | 57.3 % |

No difference. The estimated depth adds nothing to what the model already gets from the DINO
grid, on the paths or on the free distance. With the probes (depth ahead at equal, small data;
the grid level with it at four times the data) this says the two carry much the same
information about the room once there is enough data, and that neither gets the free distance on
new locations below about 0.55 m. head-v5 stays the reference; the depth files are kept.

### Where the collisions are, and choosing among draws (22 Nov, `gray/score.py`, job 13533129, head-v5)

| Moments that go 1 m or further (2,158): moves through something blocked | Recorded | Recorded, turned 90 deg | Generated |
|---|---:|---:|---:|
| within the first second | 1.1 % | 21.9 % | 2.1 % |
| within the first two seconds | 2.9 % | 41.4 % | 7.9 % |
| within the 5 s | 7.3 % | 71.3 % | 33.7 % |

| How the draw is chosen among 8 | Moves through something blocked | Gets 1 m or further |
|---|---:|---:|
| Any draw | 33.7 % | 87.6 % |
| The draw that fits the free distances the model itself predicts | 19.7 % | 81.6 % |
| The best draw (needs the truth: a ceiling, not a method) | 3.7 % | |

Reading:

- The collisions are late in the path. In the first second a generated path goes through
  something hardly more often than a recorded one (2.1 against 1.1 %); the excess builds up
  from the second second on. A system that plans again every second executes mostly the part
  that is already good. This is what the closed loop is for.
- Among 8 draws there is nearly always one that goes through nothing (3.7 %, below the 7.3 % of
  the recorded paths). The model can produce a clear path; it cannot tell which one it is.
- Its own free-distance estimate, rough as it is (0.57 m), already picks better: 19.7 against
  33.7 %, at the cost of going a little less often. Choosing among draws is the cheapest lever
  found so far, and a better chooser has room up to the ceiling.

## The comparator on moments (from 22 Nov 2026, `gray/compare.py`)

Decision (user, 22 Nov): the head path is good enough to move on. `head-v5` is the planner: over
the first second, which a system that plans again executes, its paths go through something
hardly more often than recorded ones (2.1 against 1.1 %); reaching the quality of the best of 8
draws over 5 s would need the room reading that 39 training locations do not give. The two
explorative runs (`head-x4`, `head-x8-one`, jobs 13565237 and 13565238; best of K noises per
sample, after Gladstone, Ji, Du, arXiv 2607.27372) and a chooser among draws stay side tasks.

The next component is the comparator, and it stays with Gray's idea: predict what the camera
will show, compare with what it shows. Decided with it:

- **What is predicted** stays the class token of the pinhole view, one vector of 384 numbers per
  frame. It is what exists for every frame and what the earlier experiments used. Its known
  weakness (it changes with arms, light and a television as well as with the room) is to be
  measured, not assumed; a coarse grid is the fallback.
- **With its uncertainty.** The model predicts, per value, a variance (Gaussian likelihood). The
  signal is the "surprise": the squared error divided by the predicted variance, averaged over the
  384 values, about 1 when the world is as expected. Turning into an unseen room gives a large
  error and a large variance, so no alarm; the same error where the model was sure is one.
- **Along the real path.** The poses of the frames to come are an input: at run time the head's
  real poses, so that a mismatch means the world differs and not that the plan was left.
- One pass, no sampling: the comparator has to run at every frame.

`compare-v1` trains this on the navigation subset of moments (the same inputs as `head-v5`: past
poses and class tokens, the sentence, the image grid of the frame at now).

### Explorative training, and the number of sampling steps (22 Nov, jobs 13565237, 13565238, 13570710, 13571815, 13571816)

Tried on the user's suggestion: Explorative Modeling (Gladstone, Ji, Du, arXiv 2607.27372). Per
training sample K noises are tried and only the one whose prediction is closest to the recorded
path is trained on (`head.py --explore K`); `--one-step` always starts from pure noise, so a path
is generated in one pass. `head-x4`: head-v5 with K = 4. `head-x8-one`: K = 8, one pass.
Moments that go 1 m or further, same 3,000 held-out moments:

| Model, sampling steps | Touches a wall | Moves through something blocked | ...in the first second | Destination | Best of 8 draws blocked |
|---|---:|---:|---:|---:|---:|
| head-v5, 20 steps | 13.4 % | 33.7 % | 2.1 % | 58.0 % | 3.7 % |
| head-v5, 4 steps | 11.3 % | 28.5 % | 1.3 % | 61.6 % | 4.8 % |
| head-v5, 1 step | 8.8 % | 26.0 % | 0.9 % | 62.5 % | 13.9 % |
| head-x4, 20 steps | 17.7 % | 40.5 % | 2.8 % | 47.8 % | 3.8 % |
| head-x4, 4 steps | 14.6 % | 33.6 % | 1.6 % | 52.2 % | 2.2 % |
| head-x8-one, 1 step | 11.8 % | 32.9 % | 1.1 % | 57.3 % | 12.8 % |

(Recorded paths: 0 %, 7.3 %, 1.1 %.)

- Explorative training does not help here. Each explorative model is worse than head-v5 sampled
  with the same number of steps.
- What does help was found by the comparison it called for: fewer sampling steps. head-v5
  sampled in one step goes through something in 26.0 % of the moments against 33.7 % with 20
  steps, touches a wall in 8.8 against 13.4 %, and is at the level of the recordings in the first
  second (0.9 against 1.1 %). It still goes (84.5 % against 87.6 %) and reaches the named object
  as often (62.5 %).
- The price is variety. One step gives nearly the model's average path for the moment: among 8
  draws the best is hardly better than any (13.9 %). With 20 steps the draws differ widely and
  one of them is nearly always clear (3.7 %), but a single draw is worse. Four steps are in
  between (28.5 %, ceiling 4.8 %, 19.6 % when the draw is chosen by the model's own free distances).

Consequence: when one path is drawn and executed for a second, one to four steps are better
and cheaper. Twenty steps are only worth it together with a chooser among draws.

### compare-v1 and compare-v2 (22 Nov, jobs 13568021 and 13570825)

`compare-v1` (navigation subset, 39,130 moments) memorised: its held-out loss was lowest at step
5,000 and had doubled by step 30,000, the surprise rose from 1.15 to 1.99 and the rank
correlation of uncertainty and error fell from 0.80 to 0.67.

`compare-v2` trains on all moments of the training locations with now anywhere in the sentence
(`--everything --wide 37`), with dropout 0.1, and keeps the state with the lowest held-out loss
(`best.pt`, step 12,500 of 40,000). On 1,024 held-out moments at that state:

| | compare-v2 | Copying the last seen frame |
|---|---:|---:|
| Mismatch | 0.529 | 1.069 |
| Surprise (1 is calibrated) | 1.10 | |
| Rank correlation of uncertainty and error | 0.84 | |

| Head has turned since now | Mismatch | Surprise |
|---|---:|---:|
| 0 to 15 deg | 0.34 | 1.09 |
| 15 to 45 deg | 0.52 | 1.08 |
| 45 to 90 deg | 0.68 | 1.11 |
| 90 deg and more | 0.75 | 1.12 |

The mismatch more than doubles with turning and the surprise stays at 1.1: the expected surprise
of turning is removed, which is what the uncertainty is for. Later states drift (surprise 1.24,
1.15 to 1.37 across turns at step 40,000), so `best.pt` is the one to use.

What this does not show is that the surprise notices a changed world; recordings have none.

### Does the comparator notice a changed world? (23 Nov, `gray/alarm.py`, job 13592317, `compare-v2`)

4,000 held-out moments in 5 locations (90 recordings). The prediction for the frame 1 s after
now is compared with the true frame and with three others; "above the level" is the share that
exceeds what 5 % of the true frames exceed.

| Observed frame (1 s after now) | Moments | Mismatch: median | told from true (AUC) | above the level | Surprise: median | told from true (AUC) | above the level |
|---|---:|---:|---:|---:|---:|---:|---:|
| True | 4,000 | 0.31 | | 5 % | 1.03 | | 5 % |
| Revisit: same pose, same recording, 10 s or more apart | 2,956 | 0.41 | 0.71 | 11 % | 1.49 | 0.78 | 39 % |
| Other day: same pose, another recording of the home | 3,036 | 0.63 | 0.84 | 35 % | 1.88 | 0.86 | 57 % |
| Elsewhere in the recording | 4,000 | 1.07 | 0.87 | 68 % | 2.80 | 0.95 | 80 % |

At 2 and 4 s the order is the same and everything is closer together (elsewhere above the level
in 68 and 61 % by the surprise, 59 and 54 % by the mismatch).

- The order is right for both signals: true, revisit, other day, elsewhere.
- The surprise is the sharper signal for a different scene (80 against 68 % at 1 s) and for
  another day (57 against 35 %).
- It is also sharper where it should not be: a revisit of the same place, where nothing changed,
  exceeds the level in 39 % of the cases (mismatch 11 %). Either "nearly the same pose" (0.25 m,
  15 degrees) is too loose to give the same view, or the class token changes with things that do
  not matter for the path (the wearer's hands, people, what is being handled). Not separated yet.
- Another day is only moderately above a revisit (1.88 against 1.49), so a moved piece of
  furniture is not yet something this signal can be trusted to pick out from ordinary variation.

#### Tighter pose match, and a floor under the variance (23 Nov, jobs 13593771, 13593772, 13593970)

Is the revisit alarm rate a fault of the loose pose match? No. With "nearly the same pose" at
0.09 m and 5 degrees, and at 0.04 m and 2 degrees, the raw mismatch of a revisit falls to the
level of the true frame (alarm rate 4 % and 1 %), but the surprise still alarms in 28 % and 26 %.
A revisit this close is mostly a person standing still. There the model is very sure, its
predicted variance is small, and the small differences between two views of the same place
(hands, people, what is being handled) are large relative to it.

A tracking filter divides by the predicted variance plus the noise of the measurement itself. That
second term was missing. It is measured here as half the mean squared difference between a
revisit and the true frame, per value, on one half of the moments (0.189 on average; the
predicted variance is 0.393 on average) and applied to the other half. 1 s after now, share
above the level that 5 % of the true frames exceed:

| Observed frame | Moments | Mismatch | Surprise | Surprise with floor |
|---|---:|---:|---:|---:|
| Revisit (nothing changed) | 1,964 | 4 % | 28 % | 16 % |
| Other day | 727 | 24 % | 57 % | 50 % |
| Elsewhere | 4,000 | 69 % | 79 % | 79 % |

The floor nearly halves the false alarms on revisits and keeps the detection. It does not bring
them to 5 %. The raw mismatch is the quietest on revisits and the weakest at detecting; the
surprise with floor is the best compromise of the three so far.

## Second review, and the free checks it suggested (23 Nov 2026)

A second review by another model proposed, among others: less starting noise when sampling; a
scorer that rates a drawn path by the image cells along it; dropout, masking of grid cells and
training on all moments for the head path; left-right mirroring; training the comparator with
revisits as targets; judging the alarm over several frames; the strongest cells on the path
instead of their mean; and comparing geometry instead of appearance. Three checks cost nothing
and were run first (user, 23 Nov). The rest is listed under "next" in `STATUS.md`.

### Less starting noise when sampling (`sample(temperature=...)`, jobs 13596626 to 13597383)

head-v5, moments that go 1 m or further, same 3,000 held-out moments:

| Steps, noise factor | Touches a wall | Goes through something | ...in the first 2 s | Best of 8 | Destination | Gets 1 m or further |
|---|---:|---:|---:|---:|---:|---:|
| 20, 1.0 | 13.4 % | 33.7 % | 7.9 % | 3.7 % | 58.0 % | 87.6 % |
| 4, 1.0 | 11.3 % | 28.5 % | 5.7 % | 4.8 % | 61.6 % | 86.7 % |
| 20, 0.7 | 10.6 % | 24.3 % | 4.6 % | 3.5 % | 59.3 % | 85.5 % |
| 4, 0.7 | 9.7 % | 21.2 % | 3.8 % | 4.9 % | 61.9 % | 84.9 % |
| 4, 0.5 | 8.9 % | 17.5 % | 3.1 % | 4.9 % | 61.0 % | 84.1 % |
| 4, 0.3 | 8.5 % | 15.2 % | 2.6 % | 6.6 % | 61.2 % | 83.9 % |
| 4, 0 (no noise: one path per moment) | 8.0 % | 13.9 % | 2.2 % | 13.9 % | 62.1 % | 83.5 % |

Recorded: 0 %, 7.3 %, 2.9 %.

- The less noise, the fewer collisions, down to 13.9 % with none, against 33.7 % as sampled
  before. The path the model produces without noise is its best single guess; noise spreads the
  draws, and mostly into worse ones.
- Text following and destinations are unchanged within noise.
- Variety goes with the noise: at 0.5 the best of 8 draws is still 4.9 %, at 0.3 it is 6.6 %, and
  without noise all draws are the same.
- Over the first two seconds a factor of 0.5 or less is at the level of the recordings.

Planner setting from here on: head-v5, 4 steps, noise factor 0.5 (17.5 %; variety kept for a
later chooser). Without a chooser, 0.3 or 0 is better still.

### Judging the alarm over five frames (`gray/alarm.py`, job 13597381, compare-v2)

Averaging the surprise with floor over five consecutive frames (a third of a second) does not
help: a revisit alarms in 16 % against 14 % for the single frame, another day in 48 against
46 %, elsewhere in 80 against 78 %. What sets a revisit apart from the true frame lasts longer
than a third of a second.

### Which description of the image to compare (`gray/spaces.py`, job 13596630)

No predictor: the distance between a frame and its revisit, the same pose on another day, and a
frame from elsewhere, in several descriptions (7,080 frames of the held-out homes, 3,619 with a
revisit, 1,110 of those with another day; pose within 0.09 m and 5 degrees).

| Description | Revisit | Other day | Elsewhere | Other day told from revisit (AUC) | Elsewhere told from revisit (AUC) |
|---|---:|---:|---:|---:|---:|
| Class token | 0.358 | 0.632 | 1.035 | 0.75 | 0.83 |
| Grid 7 x 7 | 0.365 | 0.568 | 1.227 | 0.72 | 0.91 |
| Grid, lower middle of the image | 0.393 | 0.664 | 1.222 | 0.72 | 0.88 |
| Depth | 0.106 | 0.144 | 0.333 | 0.64 | 0.88 |
| Depth, scale removed | 0.098 | 0.134 | 0.274 | 0.64 | 0.86 |
| Depth, scale removed, lower middle | 0.090 | 0.123 | 0.243 | 0.61 | 0.81 |

- A different scene is told from a revisit best by the grid (0.91).
- Depth is disturbed least by another day (0.64). Whether that is good cannot be read from this:
  "another day" mixes changes that matter for walking with changes that do not, and a description
  that ignores it is right about the second kind and wrong about the first. A test with known
  moved furniture (Loc_08) is needed to decide.

### compare-v3: the image grid as what is predicted (23 Nov, jobs 13594455 and 13602196)

`compare.py --target grid`: the 7 x 7 grid of every fifth frame, each cell reduced to 64 principal
components (73 % of the variance of the cells), with a variance per value; otherwise as
compare-v2. 20,000 steps, 3 h 5 min, no overfitting (held-out loss still falling at the end).
On held-out moments: mismatch 0.526 against 1.156 for copying the grid of the frame at now
(compare-v2: 0.529 against 1.069), surprise 1.08, rank correlation of uncertainty and error
0.86; across turns of 0 to more than 90 degrees the mismatch rises from 0.40 to 0.69 and the
surprise from 1.08 to 1.11. One output token per frame is enough to carry the grid.

Alarm test (3,000 held-out moments, pose within 0.09 m and 5 degrees; 26 % of the cells are on
the path on average). Share above the level that 5 % of the true frames exceed, 1 s after now:

| Observed frame | compare-v2, surprise with floor | compare-v3: mismatch | surprise with floor | on the path only | 3 strongest cells on the path |
|---|---:|---:|---:|---:|---:|
| Revisit (nothing changed) | 16 % | 3 % | 16 % | 13 % | 13 % |
| Other day | 50 % | 25 % | 45 % | 41 % | 37 % |
| Elsewhere | 79 % | 80 % | 91 % | 85 % | 80 % |

At 2 s and 4 s the revisit rate of the surprise with floor is 9 % and 6 %, with elsewhere at
85 % (2 s).

- The grid is the better thing to predict: a different scene is caught in 91 % against 79 %.
- Restricting the comparison to the path helps little: revisits 13 against 16 %, and detection
  falls with it. The three strongest cells are no better. So the false alarms on revisits do not
  come from the edges of the image.
- They are a matter of the first second: where the model is most sure, two views of an unchanged
  place differ by more than it allows for. A single floor for all situations does not capture
  that. Training with revisits as targets, so that the model's own variance learns it, is the
  direct remedy and the next thing to try.
- The raw mismatch of the grid alarms on a revisit in 3 % and on a different scene in 80 %, but
  it rises with turning, which is what the variance was introduced against.

## Three things at once (from 23 Nov 2026, afternoon)

The user chose to pursue together: finishing the comparator, the body motion, and more homes.

### Pictures of generated head paths (`gray/show.py`, job 13602888)

Twelve held-out moments, six draws each with 4 steps and half the starting noise, on the ground
maps (`runs/head-v5/show/`, copies on the workstation in `gray/paths/`). Paths follow corridors
and the gaps between furniture. Typical failures: stopping short of where the person went, and
the wrong direction where the sentence says little about where to go. The six draws stay close
together, as expected with reduced noise.

### Revisits as targets for the comparator (`gray/revisits.py`, job 13603987; `compare-v4`, job 13603988)

For every frame a frame of the same recording at least 10 s away from nearly the same pose
(9 cm, 5 degrees of heading, 3.5 of tilt, 10 cm of height): 8.5 M of 17.7 M frames have one (48 %).
`compare.py --revisits` replaces half of the target frames by their revisit, so that the
predicted variance has to cover how an unchanged place varies. The first lookup job hung for its
15 minutes without output: forked workers stalled in their first torch call on Viper. Workers
are now spawned. Results: pending.

### More homes: Ropedia Xperience 2 (`gray/ropedia.py`, jobs 13604983 to 13605340)

Question: is reading a room limited by the 39 training homes? Dataset: arXiv 2611.17060,
Hugging Face `ropedia-ai/Ropedia-Xperience-2`, CC BY-NC 4.0. The paper announces 1,500+ scans and
4,000+ recordings; online on 23 Nov was a first batch of 126 scenes. Its task recordings have no
images, and the registration of recordings to the LiDAR scans is not published. Usable are the
head-worn walk-throughs: undistorted keyframes of four cameras, poses, and a mesh per session.
105 indoor ones were downloaded (49 GB, `/ptmp/enazaren/ropedia`). Only 41 have a surface mesh;
the other 64 are an older export (camera markers and sparse points in `mesh.ply`, and a
calibration file that states only the sensor).

From the 41: 14,946 views of 79.6 degrees cut from the two front cameras, and the free distance
from the session's mesh by the rules of `gray/ground.py` as far as one walk-through allows (see
the module's text). Checked by eye on six views (`ropeset/look.png`).

The probe of `gray/probe.py` on the 7 x 7 grid, mean error of the free distance in view (m):

| Trained on | Held-out Nymeria homes: all | under 1 m | 1 to 2.5 m | 2.5 m and more | Held-out Ropedia scenes: all |
|---|---:|---:|---:|---:|---:|
| The median distance | 1.16 | 0.47 | 0.99 | 2.96 | 0.74 |
| Nymeria, 24,438 views of 39 homes | 0.82 | 0.69 | 0.68 | 1.27 | 0.65 |
| Ropedia, 13,346 views of 27 scenes | 1.00 | 0.60 | 0.74 | 2.20 | 0.51 |
| Both | 0.81 | 0.64 | 0.68 | 1.33 | 0.52 |

Giving the probe the camera's tilt and height changes nothing (0.82 to 0.83). With equal numbers
of views the picture is the same.

- Adding the Ropedia scenes does not improve reading held-out Nymeria homes: 0.81 against 0.82.
- The two datasets transfer poorly to each other: a probe trained on one is clearly worse on the
  other than a probe trained there (1.00 against 0.82; 0.65 against 0.51). For far distances a
  Ropedia-trained probe is hardly better than the median on Nymeria (2.20 against 2.96, Nymeria-trained 1.27).
- One sign in the other direction: for obstacles nearer than 1 m the Ropedia-trained probe is
  better on Nymeria than the Nymeria-trained one (0.60 against 0.69), and both together give 0.64.
- So the test does not answer the question. 27 scenes from another camera rig, with another
  definition of the truth, are too few and too different to show whether hundreds of homes
  would help. The held-out Ropedia part is 4 walk-throughs, so its column is rough.
- What would make it a fair test: the rest of the dataset when it is published (with the
  registration to the LiDAR scans, all walk-throughs could be used), or a dataset of posed indoor
  images with meshes that is large today (ARKitScenes, ScanNet++), at the price of a hand-held camera.

### The body as one track per recording (`gray/body.py`, jobs 13604865 and 13604987)

The cache holds the body per 8 s window, each with its own floor (the lowest joint of the
window), so overlapping windows agree only where their floors do. The body was encoded again per
recording from the motion capture, in the cache's representation (272 numbers per frame at 30
per second, MoLingo's autoencoder, 32 numbers per image frame), with the track's floor smoothed
over 20 s, and with the root path (pelvis, root yaw) kept in the track's ground frame. All
1,074 recordings; 77 to 90 % of the frames of a recording have a body. Against the cache on the
same frames the latents differ by 0.01 to 0.11 (median per recording) at a size of about 2.5;
single windows by up to 2.7, taken to be the cache's floor steps (not inspected). The head joint
is 14 to 15 cm from the camera everywhere.

### The body model (`gray/motion.py`, `motion-v1`, job 13605449)

Given the past 2 s (head, image, body), the head path of the next 5 s, the sentence and the image
grid at now, it generates the body of those 5 s (pose latent and root path, 36 numbers per frame),
as a flow model like `head.py`. The past body is withheld in 30 % of the samples (cold start).
Scores on held-out homes: pelvis distance against "straight under the camera", root yaw, latent
error, warm and cold. `tests/smoke_motion.py` passes. Results: pending.

### motion-v1: result, and the checks before the loop (23 Nov, jobs 13606041 to 13606054 on the test partition, `gray/chain.py`, job 13611133)

Trained 40,000 steps in fourteen 15-minute jobs that resume one another. On 1,015 held-out moments,
one generated body per moment along the recorded head path (20 steps, full noise):

| | With the past body | Without it |
|---|---:|---:|
| Pelvis from the recorded one | 5.6 cm | 7.1 cm |
| Root yaw | 8.9 degrees | 12.3 degrees |
| Latent error (1.0 is the average pose) | 0.56 | 0.69 |

The pelvis placed straight under the camera is 22.2 cm off. The held-out loss was flat at the
end (0.0664, 0.0665).

Checks on 755 held-out moments that have a body for 11 s. Decoding was verified on the recorded
body first: its head joint is 13.5 cm from the camera, as measured when the tracks were built.

**Sampling.** With the past body:

| Steps | Starting noise | Pelvis | Yaw | Latent | Head joint to camera |
|---:|---:|---:|---:|---:|---:|
| 20 | 1.0 | 5.7 cm | 8.8 | 0.56 | 13.3 cm |
| 4 | 1.0 | 5.1 cm | 8.0 | 0.51 | 13.1 cm |
| 4 | 0.3 | 4.7 cm | 7.3 | 0.47 | 13.0 cm |
| 4 | 0.0 | 4.7 cm | 7.2 | 0.46 | 13.0 cm |
| 1 | 0.0 | 6.1 cm | 7.8 | 0.47 | 13.8 cm |

As for the head path, fewer steps and less noise are better and five times cheaper. One step is
worse for the pelvis. Without the past body the same order holds (6.0 cm at 4 steps and noise 0.3,
against 7.1 cm). Setting from now on: 4 steps, noise 0.3.

**The chain.** Head path from `head-v5` (4 steps, half the noise), body along it. Per second 1 to 5:

| | Head joint to camera, cm | Body facing against camera, degrees | Pelvis from under the camera, cm |
|---|---|---|---|
| Recorded body, recorded path | 13.5 13.5 13.4 13.3 13.5 | 23.6 23.3 22.2 22.8 22.1 | 22.4 22.0 22.3 22.5 22.8 |
| Generated body, recorded path | 13.2 13.2 13.0 12.8 13.1 | 22.8 22.0 20.7 21.0 20.7 | 22.3 22.3 22.7 23.0 23.4 |
| Generated body, generated path | 13.0 12.8 12.6 12.5 12.7 | 20.7 17.9 16.7 15.9 15.4 | 21.9 21.6 21.7 22.1 22.6 |

The body belongs to a generated path as it does to a recorded one: the head joint stays where
the camera is, without drift over the 5 s. Along generated paths the body faces nearer to where
the camera looks (15 to 21 degrees against 22 to 23). That is a property of the generated head
paths, which look around less than people do, not a lag of the body.

**Rolled forward** along the recorded head path, five times 1 s, continuing from its own output:

| Second | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| Pelvis, rolled forward | 3.6 | 4.7 | 5.2 | 5.4 | 5.6 cm |
| Pelvis, the 5 s at once | 3.7 | 4.5 | 4.8 | 5.0 | 5.5 cm |
| Head joint to camera, rolled forward | 13.2 | 13.0 | 12.7 | 12.6 | 12.8 cm |

No drift: continuing from its own output costs nothing against generating the 5 s at once.

Not tested: rolling the head path forward as well (needs the images along a path nobody walked),
and how the motion looks; the numbers do not show foot sliding or stiff poses.

### The chain prompted in Loc_08 (23 Nov, `gray/scene_worker.py`, `gray/animate.py`, job 13611998)

A worker that runs the chain at a requested spot in one home, in the protocol of the earlier
project's scene worker, so that the Loc_08 viewer page works with it (`gray/scene_server.py`
serves the page from the workstation). Per request: the recorded frame nearest to the spot gives
the image and the 2 s before (head, images, body); `head-v5` plans the head path from the prompt;
`motion-v1` generates the body along it; the body is decoded and placed at the spot. A request
takes 0.14 s once the models are loaded. The comparator is not part of it yet.

Six prompts at random recorded spots (`--demo`), rendered as videos (`docs/media/`) and one sheet:

| Prompt | Pelvis travels | Head joint to planned camera |
|---|---:|---:|
| C walks forward. | 0.63 m | 16.4 cm |
| C walks to the kitchen. | 1.58 m | 8.8 cm |
| C turns around and walks to the sofa. | 2.21 m | 12.8 cm |
| C stands still and looks around. | 0.35 m | 9.8 cm |
| C walks to the table. | 1.82 m | 12.7 cm |
| C walks down the hallway to the bedroom. | 3.36 m | 9.5 cm |

Looked at as stills from the videos and the sheet: the figures are upright and walk along the
planned path through free space; the one told to stand stays; "walks forward" from a person
standing at a counter stays for three seconds and then moves into a blocked area. Not judged:
whether the named place is reached (the kitchen, the sofa), and foot sliding, which stills do not
show. Loc_08 is a training home, so this says how the parts work together, not how they generalise.

### On the workstation, and a better video (24 Nov, `gray/scene_server.py --local`, `gray/film.py`)

The chain runs on the workstation's RTX 3090: models, text encoder, decoder code and the data of
Loc_08's 26 recordings (15 GB) plus their videos (23 GB) were copied; the worker loads in 8 s and
answers in 0.08 s. Several prompts at one spot end in clearly different places, so the text
steers; "stands still" at a spot where the person was walking still moves 1.7 m.

`gray/film.py` makes a video per prompt: the pinhole views the models were given (`gray/seen.py`),
the home's mesh scene rendered in Blender with the planned head path and the body as an SMPL
mesh, and the scene from the planned camera poses. Where the real view shows a television or a
dresser, the render from the planned camera shows it too, so plan, scene and recording line up.

### A gallery of head paths to judge by eye (24 Nov, `gray/gallery.py`)

Per held-out sample one picture: the camera view at now and what the camera showed 1, 2.5 and
5 s later; six plans on the map, green if they go through nothing and red if they do; five other
prompts from the same view (one path each, no noise); and six paths from full noise next to the
one without. Made on the workstation from a copy of 35 held-out recordings (59 GB, 2,904 of the
samples the scores use), since the queue on Viper did not start the job for an hour.

First round, twelve random samples from four held-out homes (six recordings were local then):
plans clear in 6, 5, 5, 1, 5, 0, 6, 6, 6, 0, 3 and 6 of 6. Seen in the pictures:

- The other prompts give clearly different paths from one view: left, right, back.
- Plans leave rooms through doors and follow hallways in homes the model never saw.
- Of a long sentence with two turns, the first is followed.
- Several failures are a wall corner clipped by centimetres.
- The two samples with 0 and 1 of 6 at a staircase are not reliable: the map is flat and marks
  stairs as blocked.
- One sample goes the wrong way: the view at now shows only a table, and the plans head into
  blocked space where the person turned to the hallway.

## Motion quality first: HumanML3D (from 24 Nov 2026, afternoon)

The user set the comparator aside for now: first good motion, by also training on HumanML3D
(images replaced by a "no image" token, text as the condition, as EgoPriMo does), and a
comparison with EgoPriMo and UniEgoMotion. `BACKLOG.md` holds the open tasks.

### HumanML3D in the form of our samples (`gray/hml.py`, on the workstation)

The 272-number representation at 30 frames per second (Hugging Face `royrhea/272-dim-HumanML3D`,
8.4 GB, Apache-2.0, academic use under the AMASS licence): 26,682 motions of 2 to 10 s, half of
them mirrored copies, 54.9 h. Encoded with the same autoencoder as Nymeria's bodies (it was
trained on this data): latents of size 2.6, in the range of Nymeria's (2.2 to 2.8). The camera made
for it is 1.54 m above the floor (median) and looks 19 degrees below level, at the low end of
what Nymeria's camera does.

HumanML3D has no camera. A camera pose per frame is made from the head joint and one fixed
transform: the average of how Nymeria's camera sits on the head joint, measured on 43,920 frames
of the 61 recordings on the workstation (decoded bodies against camera tracks). The camera is
12.3 cm from the joint (10.9 cm ahead, 5.4 cm up); single frames differ from the mean by 4.4 cm
and by 17.9 degrees of rotation (median; 33 degrees at the 90 % mark), because glasses do not
follow the head joint exactly. So the head paths made for HumanML3D are smoother and more
regular than real ones.

What candidate subsets keep (a 7 s sample every second; with one given frame 5.1 s suffice):

| Rule | Motions | Hours | Samples |
|---|---:|---:|---:|
| All with a caption | 26,680 | 54.9 | 84,086 |
| 5.1 s or longer | 19,846 | 47.7 | 77,252 |
| ... and the pelvis gets 1 m or further | 9,314 | 21.6 | 33,824 |
| ... and the caption mentions walking | 8,604 | 19.9 | 30,896 |
| ... and no dancing, jumping, fighting, crawling, throwing | 7,712 | 17.7 | 27,354 |

For comparison, Nymeria's navigation subset has 39,130 training samples. Of the motions that
travel, 27 % mention turning, 11 % running, 7 % jumping, 6 % stairs.

### The body model trained with HumanML3D mixed in (`motion-v2`, `motion-v3`; 24 to 25 Nov, jobs 13656547 to 13656556)

`gray/hml.py: HmlMoments` gives HumanML3D motions as samples (27,192 samples of 7,498 motions of
its training split that are 5.1 s or longer and travel 1 m or further). The body model takes a
learned token in place of their images, and optionally in place of their head path. 30 % of the
training samples came from HumanML3D; everything else as `motion-v1`. Each run was four 1-hour
jobs on the main partition; the first ones started within a minute of submission.

Two measures of the feet that need no recorded motion were added to `gray/chain.py`: how fast a
toe moves over the ground while it is within 5 cm of its lowest height in the clip, and how high
the lower toe is above the clip's lowest point. The first is loose (recorded bodies score
25.5 cm/s, since a toe pushing off counts as down) and is read against the recorded value.

On 755 held-out moments, along the recorded head path, 4 steps and noise 0.3:

| Run | HumanML3D head path | Pelvis | without past body | Yaw | Latent | Toes slide | Lower toe above lowest |
|---|---|---:|---:|---:|---:|---:|---:|
| Recorded bodies | | | | | | 25.5 cm/s | 2.7 cm |
| `motion-v1` | no HumanML3D | 4.7 cm | 6.0 cm | 7.3 | 0.47 | 30.2 cm/s | 2.2 cm |
| `motion-v2` | masked | 5.2 cm | 6.6 cm | 7.4 | 0.47 | 30.6 cm/s | 2.1 cm |
| `motion-v3` | given | 4.7 cm | 6.1 cm | 7.0 | 0.45 | 30.6 cm/s | 2.3 cm |

- Mixing in HumanML3D did not improve the motion by any of these measures. The feet slide as
  much as before, about a fifth more than recorded bodies.
- With the head path masked, the pelvis is placed half a centimetre worse: 30 % of the samples
  no longer teach following a head path. With it given, nothing is lost and yaw and latent are
  marginally better (within what a different seed could give; not tested).
- Along generated head paths and when rolled forward, all three behave alike: the head joint
  stays 13 cm from the planned camera, no drift.
- Not shown by these numbers: how the motion looks. Pictures of the same moments from the three
  models are the next check, before concluding that HumanML3D does not help.

### UniEgoMotion as released, on its own validation set (25 Nov, on the workstation)

Its code, released weights (`uem_v4b_dinov2`), processed data (EE4D-Motion, 36 GB, with DINOv2
features per frame) and the SMPL-X model were copied from the MPI cluster to
`gray/local/uniegomotion` and `gray/local/data/ee4d`. Its environment was built with Python 3.10
(without `blendify`, which is only for rendering). Its metric scripts pointed at the authors' disk
and were pointed at the local data. Its evaluation ran on 4,405 validation clips of 8 s at 10
frames per second, about 1.5 h of sampling per task (1,000 diffusion steps) on the RTX 3090.

| Task | Given | MPJPE | after alignment | Head position | Sliding (recorded 4.36) |
|---|---|---:|---:|---:|---:|
| Reconstruction | images and head trajectory of the whole clip | 0.109 m | 0.073 m | 0.058 m | 3.58 |
| Forecasting | the first 2 s | 0.271 m | 0.094 m | 0.228 m | 2.61 |
| Generation | the first image | 0.415 m | 0.102 m | 0.382 m | 2.87 |

By 2 s segments, generation: 0.249, 0.422, 0.518 and 0.560 m. Its measures also include
penetration of the floor and time in the air. Its semantic measures need a text-motion model
at a path on the authors' disk and were not run. These numbers have not been compared with the
paper's table yet.

### UniEgoMotion's data in our form, and our two models trained on it (25 Nov, `gray/ee4d.py`, jobs 13676077 and 13676082)

`gray/ee4d.py convert` brings EE4D-Motion into the form of our samples: the SMPL-X body resampled
from 10 to 30 frames per second and encoded with the motion autoencoder, the camera path with its
axes named back to ours, and the released DINOv2 class token per frame (1024 numbers). Training
split 14,852 segments, 82.5 h; validation 4,606 segments, 25.4 h; three quarters of the segments
are 5.1 s or longer. Checks: camera heading against body facing cosine 0.93; decoding again puts
the head joint 12.2 cm from the camera (11.5 cm in their joints). No text, no image grid, no maps.

Trained on Viper with `jobs/submit.sh` (below), 40,000 steps each, done within the first 1-hour
job (32 and 34 minutes; peak memory 8.7 and 13.4 GB). On 1,024 validation samples:

| Model | Result |
|---|---|
| `ee-head-v1`, head path from the past 2 s of images and poses | one draw 26.9 cm from the recorded path (standing still: 22.2 cm); on samples that go 1 m or further 81.0 cm (standing still: 90.5 cm) |
| `ee-motion-v1`, body along the recorded head path | pelvis 4.6 cm with the past body, 6.2 cm without (under the camera: 22.7 cm); yaw 7.7 and 10.8 degrees; latent 0.67 and 0.77 |

The body model does as on Nymeria (4.7 and 6.0 cm). The head path, without text, is barely better
than standing still by distance to the recorded path, as expected where nothing says where the
person goes; this is the generation setting UniEgoMotion is in too. The comparison with
UniEgoMotion on its validation clips, first 5 s, is next.

### Running on any cluster (`jobs/submit.sh`, `jobs/clusters/`)

One settings file per cluster (repository, data folder, interpreter, GPU options, partitions,
GPU-specific settings) and one command on the workstation that asks every connected cluster when
it would start a training and submits where that is soonest; `@data` in the arguments stands for
the cluster's data folder. Viper is set up; Raven and MPI have settings files but no repository
or data yet. Trainings on Nymeria stay on Viper, where its 700 GB of features are.

### What went wrong on the workstation (25 Nov)

Two trainings started there at once, detached, with 10 loader processes each, exhausted the
memory and crashed the machine, twice. The same trainings on Viper peak at 8.7 and 13.4 GB (after
the dataset was changed to read its arrays from disk), so the cause was not the size of the data
as such; it was not found. The temporary working copy was lost with the first crash; the code now
lives in the clone on the workstation and is pushed from there. Rule since: agree with the user
where a computation runs; no training on the workstation by day.

### Our chain against UniEgoMotion on its validation clips (25 Nov, `gray/versus_uem.py`, jobs 13679602, 13680004, 13680005)

Generation from the first frame of a clip, on the 3,678 of UniEgoMotion's 4,405 validation
clips that are in our converted data and have 5 s. Both sides as the same 22 joints (theirs and
the recorded body through SMPL-X, ours decoded and moved into the clip's frame through the camera
pose of the first frame), every 0.2 s over the first 5 s. Check of the conversion: UniEgoMotion
over its 8 s gives 39.0 cm here, 37.6 cm in its own evaluation on all clips.

| | Joints | Aligned | Head | Pelvis | Pelvis travels | 1 m or more |
|---|---:|---:|---:|---:|---:|---:|
| Recorded | | | | | 0.76 m | 24 % |
| Standing still (the first frame's body, held) | 22.6 cm | 5.4 cm | 22.9 cm | 20.2 cm | 0 | 0 % |
| UniEgoMotion, released model (1,000 steps) | 33.9 cm | 8.1 cm | 33.1 cm | 31.2 cm | 0.59 m | 19 % |
| Our chain, 4 steps, noise 0.5 and 0.3 (our usual setting) | 25.4 cm | 7.0 cm | 23.6 cm | 23.1 cm | 0.22 m | 4 % |
| Our chain, 4 steps, noise 1 and 0.3 | 26.8 cm | 7.1 cm | 25.2 cm | 24.4 cm | 0.40 m | 9 % |
| Our chain, 20 steps, noise 1 and 1 (a full sample) | 32.3 cm | 8.2 cm | 30.6 cm | 29.3 cm | 0.72 m | 22 % |
| Our body along the recorded head path (usual setting) | 8.7 cm | 5.9 cm | 4.3 cm | 6.9 cm | | |
| Recorded body through our encoder and decoder | 2.9 cm | 2.6 cm | 3.9 cm | 1.8 cm | | |

- Distance to the recorded joints does not measure quality in this task: standing still beats
  every model. It rewards caution.
- With our usual low-noise sampling the chain hardly moves here (0.22 m against 0.76 m recorded):
  without text, the most likely head path is to stay, and reduced noise pulls every draw to the
  most likely path. Its lower error than UniEgoMotion's is that effect and nothing else.
- Sampled in full (20 steps, noise 1), the chain travels as people do (0.72 m, 22 % of clips
  1 m or more; toes slide 22.5 cm/s against 21.0 recorded) and is then level with UniEgoMotion
  or slightly ahead: joints 32.3 against 33.9 cm, pose after alignment 8.2 against 8.1 cm.
  UniEgoMotion travels a little less than people (0.59 m).
- So on UniEgoMotion's own data and task, our two-stage chain is about as good as its single
  model, with 20 sampling steps against 1,000. One run, one seed; the difference of 5 % in joint
  distance is not established.
- The body model is not the limit: along the recorded head path it is within 8.7 cm.
- Differences that remain: our model is given the camera's height and tilt in the first frame,
  UniEgoMotion masks its head trajectory entirely; our skeleton has average proportions (costs
  2.9 cm); 727 clips are missing on our side.
- Consequence for all generation comparisons, EgoPriMo included: report how the bodies move
  (travel, share that goes, sliding) next to any distance, with a standing-still row; and choose
  the sampling per use: low noise for a planner that should be safe, a full sample when the
  spread of what people do is what is judged.

### Our chain against the EgoPriMo reimplementation on held-out moments (25 Nov, `gray/versus_egoprimo.py`, job 13680414)

1,500 held-out moments of the navigation subset with a body and a map; both sides are given the
frame at now and the one sentence; the first 5 s; bodies decoded to the same 22 joints; the
reference is the recorded body through the same encoder and decoder. EgoPriMo: the
reimplementation of the STEER repository trained on all of Nymeria (`all-medium-v1`, its state
with the lowest validation loss, step 200,000), 50 sampling steps. Ours: `head-v5` and `motion-v1`.

| | Joints | Aligned | Head | Pelvis | Travels | 1 m or more | Through something | Toes slide |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Recorded | | | | | 1.97 m | 75 % | 3.9 % | 26.5 cm/s |
| Standing still | 83.9 cm | 8.1 cm | 86.1 cm | 81.2 cm | 0 | 0 % | | |
| EgoPriMo reimplementation | 76.5 cm | 10.2 cm | 76.4 cm | 73.3 cm | 1.49 m | 57 % | 27.1 % | 23.5 |
| Ours, only the frame at now, usual sampling (4 steps, noise 0.5 and 0.3) | 52.3 cm | 8.0 cm | 51.6 cm | 49.6 cm | 1.50 m | 63 % | 12.6 % | 28.5 |
| Ours, only the frame at now, a full sample (20 steps, noise 1) | 61.9 cm | 9.3 cm | 61.4 cm | 58.8 cm | 2.11 m | 82 % | 26.1 % | 38.2 |
| Ours, with the 2 s before now, usual sampling | 46.4 cm | 6.6 cm | 47.2 cm | 44.3 cm | 1.53 m | 64 % | 12.5 % | 29.3 |

- At the same amount of movement (1.50 against 1.49 m) our chain is a third nearer to the
  recorded body (52.3 against 76.5 cm) and goes through something half as often (12.6 against
  27.1 %). Standing still is the worst row here, since on these moments people walk: distance is
  a meaningful measure on this set.
- With text, our low-noise setting still moves (1.50 m; without text on UniEgoMotion's data
  0.22 m). A full sample overshoots on Nymeria: it travels further than people, slides more and
  goes through things as often as EgoPriMo. The usual setting stays the one to use with text.
- Limits: it is our reimplementation, not the authors' model (none was released); it is used
  outside how it was trained (8 s windows cut anywhere, all overlapping sentences, generation as
  one of three tasks); it is given the fisheye frame's feature, ours the pinhole view and the
  image grid; one run, one seed.

### How far the Nymeria planner's paths go at each sampling setting (25 Nov, `gray/travel.py`, job 13680463)

`head-v5`, 3,000 held-out moments that go 1 m or further, with the 2 s before now:

| Sampling | Path length | of recorded | Ends this far from the start | Ends 1 m or further away | Goes through something (earlier runs) |
|---|---:|---:|---:|---:|---:|
| Recorded | 2.76 m | 100 % | 2.02 m | 91 % | 7.3 % |
| 20 steps, noise 1 | 2.53 m | 92 % | 1.88 m | 82 % | 33.7 % |
| 4 steps, noise 1 | 2.38 m | 86 % | 1.84 m | 82 % | 28.5 % |
| 4 steps, noise 0.5 | 2.05 m | 74 % | 1.72 m | 81 % | 17.5 % |
| 4 steps, noise 0 | 1.96 m | 71 % | 1.69 m | 80 % | 13.9 % |

Less noise shortens the path by a fifth (2.53 to 2.05 m) but moves its end by only 9 % (1.88 to
1.72 m), and as many paths as before end 1 m or further away. So the halving of "goes through
something" is mostly paths that wander less on the way to about the same place, and only to a
small part paths that go less far. At every setting generated paths are shorter than recorded
ones; with the planner's setting by a quarter.

### The UniEgoMotion comparison with three seeds (jobs 13680004, 13680464, 13680465)

Our chain as a full sample: joints 32.3, 32.6 and 32.6 cm, travel 0.72, 0.72 and 0.73 m. Against
UniEgoMotion's 33.9 cm (one saved sample of its own). Our spread over seeds is 0.3 cm, so the
1.3 to 1.6 cm in our favour is not an accident of our sampling; whether it exceeds the spread of
UniEgoMotion's sampling is not known, since its predictions take 1.5 h per run to make.

### HumanML3D motions placed into recorded frames (25 Nov, `gray/place.py`, job 13684566)

Idea (user, 24 Nov): a HumanML3D motion gets a real image by putting its camera at now onto the
recorded camera of a training moment and keeping the pair if the motion fits the home. Checked
over the 5 s after now, every 0.2 s; 38,276 training moments with a map, 16 draws each.

| The motion goes | Draws | Not blocked | And on walked floor | And the body is clear | Height within 10 cm | All |
|---|---:|---:|---:|---:|---:|---:|
| Any distance | 612,416 | 25.2 % | 21.8 % | 18.2 % | 35.5 % | 6.6 % |
| 0 to 1 m | 19,983 | 69.2 % | 65.5 % | 58.2 % | 35.9 % | 22.2 % |
| 1 to 2 m | 118,903 | 41.8 % | 37.4 % | 32.3 % | 34.7 % | 11.7 % |
| 2 to 3 m | 220,276 | 25.7 % | 22.2 % | 18.3 % | 35.7 % | 6.7 % |
| 3 to 5 m | 218,270 | 14.5 % | 11.8 % | 9.1 % | 36.0 % | 3.2 % |
| 5 m or more | 34,984 | 6.7 % | 4.6 % | 3.1 % | 34.5 % | 1.1 % |

36,766 pairs kept (at most 4 per moment): 17,408 moments have one, 15,314 of the 27,192
HumanML3D samples are used. Kept motions go 2.15 m on average, all draws 2.90 m.

- The body rule (user, 25 Nov: every body part, not only head and pelvis): 22 joints and the 21
  bone middles against the walls of the camera's storey, and against a 3D map of what stands in
  the home (`ground/solid/`: 10 cm cubes with measured points in 30 % of the home's recordings).
- The recorded bodies of 3,036 of the frames under the same rule, as its error. First version
  (every part against the cubes, walls of any storey): 46 % passed. Of the failures, 39 % of
  bodies had a forearm or hand in a solid cube within 5 s (hands rest on things), 3 to 5 % a
  leg or the trunk; 20 % were in a wall, most of that walls of another storey. Final rule: walls
  of the camera's storey for every part (3.5 % of recorded bodies fail), cubes for all parts but
  the arms. 87.8 % of recorded bodies pass.
- The rules on the path are stricter than reality too: the recorded 5 s pass "not blocked" in
  80 % and "walked" in 76 %.
- Body points have no thickness.
- Trainings with the pairs for 30 % of the samples, otherwise as their predecessors:
  `head-v7` (as head-v5; first submitted under the name of an existing run, head-v6, where the jobs stopped at once without changing it) and `motion-v4` (as motion-v1), Viper, 1-hour jobs from
  13684906. A pair is shown as a start from a single frame.

### Scene videos against the EgoPriMo reimplementation (25 Nov, `gray/versus_scene.py`)

Eight moments drawn at random in Loc_08 (a training home of both models; the only home with a
mesh scene): recorded, ours (only the frame at now, usual sampling) and EgoPriMo in the same room,
`gray/motion/scene/` on the workstation, two of them in `docs/media/`. Joint distance to the
recorded body in the eight: ours 29 to 110 cm, EgoPriMo 58 to 209 cm, ours nearer in seven;
EgoPriMo goes through something in three, ours in none.

Note on the comparison of 25 Nov: at full noise our chain goes through something as often as
EgoPriMo (26.1 against 27.1 %) and is 61.9 against 76.5 cm from the recorded body. So most of the
difference in collisions and 10 of the 24 cm are the sampling setting, which EgoPriMo was not
given. To do: sample EgoPriMo with few steps and reduced noise too.

### UniEgoMotion's other two tasks (25 Nov, `gray/versus_uem.py --tasks fore recon`, jobs 13686404 and 13686405)

Its saved predictions for forecasting and reconstruction, our `ee-head-v1` and `ee-motion-v1`, the
same clips, joints and 5 s as for generation.

Forecasting: it is shown the camera path and images of the clip's first 2 s; ours the same 2 s (no
body). The 5 s after them, 3,347 clips.

| | Joints | Aligned | Head | Pelvis | Pelvis travels | 1 m or more |
|---|---:|---:|---:|---:|---:|---:|
| Recorded | | | | | 0.75 m | 25 % |
| Standing still | 22.0 cm | 5.4 cm | 22.3 cm | 19.5 cm | 0 | 0 % |
| UniEgoMotion | 30.7 cm | 8.1 cm | 29.7 cm | 27.9 cm | 0.41 m | 12 % |
| Our chain, a full sample (20 steps, noise 1) | 28.4 cm | 8.0 cm | 26.9 cm | 25.4 cm | 0.73 m | 23 % |
| Our chain, 4 steps, noise 0.5 and 0.3 | 22.9 cm | 6.9 cm | 21.3 cm | 20.5 cm | 0.29 m | 5 % |

Reconstruction: it is given the whole camera path and all images; our body model the recorded
camera path and the image of the first frame. The first 5 s, 3,678 clips.

| | Joints | Aligned | Head | Pelvis |
|---|---:|---:|---:|---:|
| UniEgoMotion | 9.6 cm | 5.6 cm | 5.1 cm | 7.6 cm |
| Our body along the recorded head path, 4 steps, noise 0.3 | 8.7 cm | 5.9 cm | 4.3 cm | 6.9 cm |
| The same, a full sample (20 steps, noise 1) | 10.2 cm | 7.0 cm | 4.7 cm | 7.7 cm |
| Recorded body through our encoder and decoder | 2.9 cm | 2.6 cm | 3.9 cm | 1.8 cm |

- Forecasting: sampled in full, ours moves as people do (0.73 against 0.75 m) and is 2.3 cm
  nearer; UniEgoMotion moves about half as far as people here (0.41 m), which lowers its error.
  Standing still beats both again.
- Reconstruction: level. Ours is nearer on where the body is (pelvis, head), UniEgoMotion on the
  pose (5.6 against 5.9 cm) while seeing every image where ours sees one. Here the head path
  fixes how far the body goes, so low noise is no shortcut, only a better guess of the pose.
- Over the three tasks: generation 32.3 against 33.9 cm, forecasting 28.4 against 30.7 cm,
  reconstruction 8.7 against 9.6 cm. One saved sample of UniEgoMotion per task.

### head-v7 and motion-v4: trained with the placed HumanML3D motions (25 Nov, jobs 13684906 to 13685621; scored by 13693983 to 13693986)

As head-v5 and motion-v1, with 30 % of the training samples drawn from the 36,766 placed pairs
(`--placed`); 40,000 steps each. (The head-path run was first submitted as `head-v6`, a name
already taken by the depth run of 22 Nov; those jobs stopped at once and changed nothing in it.
One evaluation job wrote `head-v6/score-guidance-1-steps-4-temperature-0.5.json`, a valid score of
that old run.) Everything on held-out homes, planner setting (4 steps, half the noise) for the head
path, 4 steps and noise 0.3 for the body.

| | head-v5 / motion-v1 | head-v7 / motion-v4 |
|---|---:|---:|
| Head path goes through something, all 3,000 moments | 12.9 % | 13.2 % |
| ... moments that go 1 m or further | 17.5 % | 17.8 % |
| Goes when the sentence mentions walking (people 92.0 %) | 82.0 % | 80.0 % |
| Ends within 1 m of the named object (58 moments) | 61.0 % | 54.1 % |
| One draw from the recorded path | 47.4 cm | 49.2 cm |
| Path length against recorded, moments that go | 74 % | 72 % |
| Body pelvis along the recorded path, warm / cold | 4.7 / 6.0 cm | 4.7 / 6.1 cm |
| Toes slide while down (recorded 25.5 cm/s) | 30.2 cm/s | 30.5 cm/s |
| Chain from one frame against the recorded body (EgoPriMo table) | 52.3 cm | 54.1 cm |
| ... goes through something there | 12.6 % | 13.9 % |

- No gain anywhere; the head path is slightly worse at going when told and at reaching the named
  object (the latter on 58 moments only). The body model is unchanged.
- HumanML3D has now been tried three ways (mixed in with the head path masked, given, and placed
  into real frames) without a gain on our measures. head-v5 and motion-v1 stay the models.
- Likely reasons, not tested: the placed motions are shown as starts from a single frame and
  their sentences describe the body, not the room ("a person walks forward slowly"), so they
  teach the head-path model little about where to go in a room; and our measures may not capture
  what HumanML3D adds (variety of motion), which no measure here looks at.

### UniEgoMotion's numbers in the paper, and what ours are (26 Nov)

The tables above are not the paper's protocol: 5 s, every 0.2 s, 3,347 to 3,678 clips, a rigid fit without scale. The
paper (arXiv 2508.01126, tables 1 and 2) scores all 4,405 validation clips, which are 2.1 to 8 s long, generation over
0 to 2 s, forecasting over 2 to 4 s, reconstruction over the whole clip, with a per-frame fit that includes scale.
Its numbers next to what its own scripts gave for the released model here (the table of 25 Nov above):

| Task | Measure | Paper | Released model, its scripts, here |
|---|---|---:|---:|
| Reconstruction | MPJPE | 0.100 m | 0.109 m |
| | after alignment | 0.053 | 0.073 |
| | head position | 0.058 | 0.058 |
| | foot slide | 3.62 | 3.58 |
| Generation, 0 to 2 s | MPJPE | 0.226 | 0.249 |
| | foot slide | 2.89 | 2.87 |
| Forecasting | MPJPE | 0.206 (2 to 4 s) | 0.271 (all 6 s; not the same window) |
| | foot slide | 2.60 | 2.61 |

Why the released model is 1 to 2 cm behind the paper where the windows match was not looked into. Of the 727 clips
missing from our generation table, 680 only lack 5 s after now; 47 are from segments our conversion left out.
Decided with the owner: a comparison in the paper's protocol (its clips, its windows, its metric scripts on a file
of ours in its format), with average body proportions and without hands, which our body does not have.

### A noise level per frame: `gray/flex.py`, `ee-head-v2` and `ee-motion-v2` (26 Nov, jobs 13737755 to 13737757 and 13737759 to 13737761)

`gray/head.py` and `gray/motion.py` have one noise level per sample and a fixed split: 2 s given, 5 s generated; the
body model always gets the whole head path. UniEgoMotion's tasks give other things (all images and the whole camera
path; 2 s of them; one frame) over clips of up to 8 s. `gray/flex.py` has no split: a window of `--frames` frames
(120 for this data; a Nymeria moment would be 105), a noise level per frame, 1 where the frame is given. Per frame the
head model may be given the head pose and the image; the body model the body, the head pose and the image. In training
what is given is drawn per sample: the first frames (any number that leaves 1 s), scattered frames, or as little as
possible. Poses are anchored at the window's first frame. Windows that reach past the end of a segment are shorter
(`EeWindows` in `gray/ee4d.py`; 275,478 training windows from every frame that has 2 s after it, where the earlier
models used only segments of 5.1 s or more). 60,000 steps each, as 3 jobs of 1 h. Hands and body shape are left as they are.
Not yet written: the scoring in the paper's protocol.

### The v2 chain in the paper's protocol (27 Nov, `gray/as_uem.py`, on the workstation)

`gray/as_uem.py write` runs `ee-head-v2` and `ee-motion-v2` on all 4,405 validation clips with what each task gives and
writes UniEgoMotion's prediction files (SMPL-X parameters at 10 per second, average shape, flat hands, in the clip's
frame); UniEgoMotion's `eval/compute_3d_metrics.py` scores them, `as_uem table` prints the paper's rows. For the 47
clips from segments of 2.1 to 3 s the validation split was converted again with the limit at 2.1 s (5,236 segments;
only on the workstation, Viper's copy is the older one). One sample per clip, 20 steps, full noise, seed 0.

The paper's "MPJPE" is `mpjpe_body` (22 body joints). With that column the released model gives the paper's numbers
here (10.0 / 22.5 / 20.5 cm against 10.0 / 22.6 / 20.6); the "1 to 2 cm behind" of 26 Nov came from the column with hands.

| Task, scored over | | MPJPE | after alignment | head | foot slide |
|---|---|---:|---:|---:|---:|
| Reconstruction, whole clip | UniEgoMotion | 10.02 cm | 5.34 | 5.77 | 3.58 |
| | ours | 10.42 | 6.05 | 6.24 | 11.72 |
| Generation, 0 to 2 s | UniEgoMotion | 22.49 | 6.96 | 20.89 | 2.63 |
| | ours | 21.82 | 7.31 | 19.64 | 11.81 |
| Forecasting, 2 to 4 s | UniEgoMotion | 20.50 | 7.04 | 19.01 | 2.33 |
| | ours | 19.63 | 7.07 | 17.30 | 10.18 |
| Recorded body through our encoder and decoder | | 3.68 | 1.96 | 4.83 | 10.08 |

- Generation and forecasting: ours is 0.7 and 0.9 cm ahead in position, level or slightly behind in pose.
  Reconstruction: 0.4 cm behind, 0.7 cm in pose. Of that, the representation and the average shape alone cost
  3.7 cm (2.0 in pose); UniEgoMotion predicts the person's shape.
- Foot slide in their measure is about 10 for everything that went through our decoder, the recorded body included
  (recorded: 4.4), so it is the representation or the export (average leg lengths, 10 from 30 frames per second),
  not the models. Not looked into. Floor penetration likewise 0.010 against 0.001.
- The camera path of ours maps back to 0.08 cm in reconstruction, which checks the change of frame.
- One seed; standing still was not scored in this protocol; the semantic measures (TMR) were not run.

### Why the foot slide is high in their measure (27 Nov)

Their slide counts a foot's horizontal motion while its ankle is below 8 cm or its toe below 4 cm, weighted more the
lower it is; a standing ankle joint is at about 9 cm, so 1 cm of height changes it by about 1.5. On 294 clips:
recorded 4.2; recorded with the average shape, hung from the same pelvis, 7.6 (feet 1 cm lower); through our decoder
with the person's shape 6.5; through our decoder with the average shape (what was exported) 10.1; our reconstruction
11.7; UniEgoMotion 4.0. The frozen autoencoder gives the pelvis back 1.1 cm lower than it was given (300 training
segments; 1.4 cm on validation, 10 to 90 %: -3.6 to +0.5). So the exported body stands about 2 cm low, half from the
shape and half from the autoencoder; the models add about 1.5. Ankles move 23.7 mm per frame in ours, 21.2 recorded,
17.9 in UniEgoMotion's (which is smoother than the recording: acceleration 10 against 16 mm).

`--ankles` sets the height per clip by the decoded ankle positions plus 1.1 cm. All 4,405 clips:

| | MPJPE recon / gen / fore | foot slide |
|---|---:|---:|
| UniEgoMotion | 10.0 / 22.5 / 20.5 cm | 3.6 / 2.6 / 2.3 |
| ours, height from the pelvis | 10.4 / 21.8 / 19.6 | 11.7 / 11.8 / 10.2 |
| ours, height from the ankles | 11.6 / 22.8 / 20.4 | 3.6 / 3.7 / 3.1 |

It brings the slide to the recorded level (4.4) but raises the body by more than the 2 cm (the recorded body through
the decoder goes from 3.7 to 5.7 cm MPJPE, its head from 4.8 to 8.3), so position gets worse: the decoded joint
positions and rotations do not agree on the height. With an average body one of the two is off; UniEgoMotion
predicts the shape. The pelvis version stays the default. Open: predict the shape, or carry the pelvis height
outside the latent.

### head-v8: V-JEPA 2 in place of DINOv3 (26 Nov, extraction job 13732401, training 13738379, scored by 13743719 and 13743720)

Question (owner): can a video encoder replace both DINOv3 inputs, so that the 2 s of history are
always encoded together instead of as 30 separate frame vectors? `gray/vjepa.py` encodes, for every
frame that can be now (each moment of the navigation subset, now moved by -5 to +15 frames; 904,832
clips, 99 GB in `/ptmp/enazaren/gray/vjepa`), one clip with V-JEPA 2 ViT-L
(`facebook/vjepa2-vitl-fpc64-256`): 16 frames, now - 30 to now every second frame, the same
pinhole view as DINOv3 at 256 x 256. From its 8 x 16 x 16 tokens it keeps the last time slice
averaged to 7 x 7 (the image grid at now) and each time slice averaged over the image (8 vectors;
each of the 30 past frames is given the slice it falls in, `gray.moments.SLICE_OF_PAST`). The model
sees the same 2 s as before; nothing from DINOv3. Everything else as head-v5 (free distance as a
training target, 40,000 steps), `--images @data/vjepa --patches @data/vjepa --image-dim 1024`;
27.4 M parameters. Extraction about 20 GPU-hours; training 1.5 h.

Planner setting (4 steps, half the noise), the same 3,000 held-out moments:

| | head-v5 (DINOv3) | head-v8 (V-JEPA 2) |
|---|---:|---:|
| Goes through something, all moments | 12.9 % | 12.6 % |
| ... moments that go 1 m or further | 17.5 % | 17.0 % |
| Touches a wall, moments that go | 8.9 % | 8.7 % |
| Moving points where people walked, moments that go | 90.2 % | 91.3 % |
| Goes (1 m or further) when the recorded person does | 84.2 % | 84.4 % |
| One draw from the recorded path, all / moments that go | 47.4 / 59.4 cm | 46.6 / 58.3 cm |
| With another moment's sentence, all moments | 82.6 cm | 79.9 cm |
| Ends within 1 m of the named object (58 moments) | 61.0 % | 51.7 % |
| ... with another moment's sentence | 21.6 % | 22.8 % |
| Median distance to the named object at the end | 0.68 m | 1.00 m |
| Free distance in view, held-out, walked / blocked (training log) | 0.57 / 0.61 m | 0.52 / 0.57 m |

Full noise, 20 steps: goes through something 26.0 against 25.5 %, moments that go 33.7 against 33.1 %; one draw 56.3 against 55.6 cm.

Reading:

- On obstacles and distance V-JEPA is level or a little ahead (0.3 to 0.5 points, about 1 cm). On 3,000
  moments that is within what another seed would change; it is not a gain to build on by itself.
- The free distance on unseen homes is the first input change that moves it (0.57 to 0.52 m walked;
  depth, finer grids and Ropedia did not). Small, but it is the measure that had not moved at all.
- Reaching the named object is clearly worse (61 to 52 %, median 0.68 to 1.00 m). Only 58 moments, but
  it is consistent with what V-JEPA is known for: motion and layout rather than what objects are.
  DINOv3 is the stronger object feature. With the wrong sentence both are near 22 %, so V-JEPA's model
  still uses the text, it just finds the object less well.
- With another moment's sentence the path stays closer to the recorded one (79.9 against 82.6 cm):
  the model leans a little more on the image and a little less on the text.
- Not tried: both encoders together (DINOv3 grid plus V-JEPA history), which the two results above
  suggest; V-JEPA's predictor as the comparator's target space.

### How many moments need memory (`gray/recall.py`, 27 Nov, job 13788234)

Question (owner): V-JEPA or anything else that looks further back can only be shown to help on moments where the place
to go is not in view. Counted from the head paths alone, for every moment that goes 1 m or further: when was the target
last in view of the camera, up to now? In view: inside the 79.6 degree pinhole view, 0.3 to 8 m away, same storey, no wall
of the room map between; the target is taken 0.8 m above the floor. Furniture is not checked. (The first job, 13786708,
hung in forked workers that called torch and ran into its 15 min limit; the workers now use numpy only.)

| Last in view | Where the head is after 5 s, held out (4,102) | The named object, held out (109) | Where the head is after 5 s, training (27,920) |
|---|---:|---:|---:|
| at now | 37.6 % | 36.7 % | 37.4 % |
| not now, within the 2 s given | 14.2 % | 7.3 % | 13.6 % |
| 2 to 10 s before | 21.4 % | 22.0 % | 20.9 % |
| 10 to 30 s before | 14.0 % | 19.3 % | 14.3 % |
| 30 to 60 s before | 5.0 % | 3.7 % | 5.3 % |
| longer ago | 6.0 % | 4.6 % | 6.5 % |
| never before now | 1.7 % | 6.4 % | 2.0 % |

- In 46 % of the held-out moments (about 1,900) the place the person goes to was last seen before the 2 s the models are
  given; three quarters of those within the last 30 s. That is a test set for memory, and 13,000 training moments of the
  same kind exist.
- The named object gives only 54 such moments: a side check, not the measure.
- Per moment in `runs/recall/recall.npz` (row in moments.npz, frames since last in view). Not yet done: `gray/score.py`
  split by these rows, which says how much worse head-v5 and head-v8 are when the target is out of view.
- head-v8 did not test memory: its V-JEPA clip is the same 2 s that head-v5 sees.

### V-JEPA features of the rendered Loc_08 scene against the real recording (`gray/rendered.py`, 27 Nov, workstation)

Question (owner): how far are V-JEPA features of our reconstruction from those of the real frames? 60 clips drawn at
random from the Loc_08 recordings on the workstation, 16 frames as in `gray/vjepa.py`; for each frame the real pinhole view
and the painted mesh scene (`scene_painted.glb`) rendered in Blender from the same recorded camera pose
(`gray/rendered_blender.py`: the painted colours shown unlit and read as sRGB; read as linear and lit they come out
washed). Encoded with V-JEPA 2 ViT-L exactly as for head-v8. Cosine to the real clip; in brackets with the mean over the
real clips removed, since all clips of one home share most of the vector:

| Compared with the real clip | All tokens averaged | 8 time slices | 7 x 7 grid at now |
|---|---:|---:|---:|
| The render along the same camera path | 0.914 (0.53) | 0.905 (0.65) | 0.822 (0.62) |
| The real clip 1 s later | 0.973 (0.82) | 0.879 (0.52) | 0.798 (0.56) |
| The real clip blurred (sigma 2 px) | 0.824 (0.42) | 0.832 (0.56) | 0.841 (0.69) |
| A real clip from elsewhere in the home | 0.832 (-0.04) | 0.751 (0.04) | 0.651 (0.24) |
| The render of elsewhere | 0.818 (-0.01) | 0.735 (0.04) | 0.641 (0.23) |

A real clip finds its own render among the 60 renders in 93 % (each side centred on its own mean; chance 1.7 %).

- For the two inputs the head-path model is given (time slices, grid) the render is as near to the real clip as the
  real clip one second later, and far from "elsewhere". The render keeps where things are; it loses about as much as a
  second of movement does.
- This is much closer than DINOv3 was on the same scene (19 Nov, class token: render 0.45, next second 0.80, elsewhere
  0.34; other poses and another renderer, so not the same test). V-JEPA is less sensitive to the missing detail,
  as intended by its training; blurring the real clip costs it about as much as rendering does.
- What the renders lack (sheet.png): the ceiling (black), people and hands, small objects, the real light; they are
  brighter, and walls carry blotches from the painting.
- Limits: 60 clips, one home, and a home whose recordings the scene was painted from. Cosines say the features are near,
  not that a model trained on real features behaves the same on rendered ones; that needs head-v8 run on rendered
  clips (same moments, paths compared), which is the next test if the simulation is to use V-JEPA.


### head-v8 given rendered clips in place of real ones (`gray/rendered.py moments` and `plan`, 30 Nov, job 13885540)

The test the section above ends on. 200 Loc_08 moments that go 1 m or further (training moments: Loc_08 is a training
home); for each the 2 s clip rendered from the painted mesh scene along the recorded camera path and encoded as for
head-v8 (grid cosine real against rendered 0.84). head-v8 plans each moment twice, once from the real features and once
from the rendered ones, with the same past poses, text and noise (8 draws, planner setting: 4 steps, temperature 0.5).

| | Real clip | Rendered clip |
|---|---:|---:|
| Mean distance to the recorded path | 39.8 cm | 47.4 cm |
| Goes 1 m or further | 81.4 % | 78.4 % |
| Path length | 1.92 m | 1.81 m |
| Goes through something | 10.1 % | 10.9 % |
| Two draws apart (path / end) | 14.9 / 27.0 cm | 15.0 / 27.3 cm |

Same noise, real against rendered input: the path moves 27.0 cm on average, its end 48.3 cm.

- The model keeps working on the render: paths are as varied, about as long, and go through things about as rarely.
- The picture does matter: swapping it moves the path 1.8 times as far as drawing new noise does, and the paths are
  7.6 cm (19 %) further from the recorded one.
- Limits: one home, a training home (the model may know its real frames by heart, which favours the real side), 200
  moments, open loop. No DINOv3 model was run the same way, so "V-JEPA transfers better than DINOv3" is still only
  supported by the feature cosines.

### The scores by when the destination was last in view (`gray/score.py --recall`, 30 Nov, jobs 13885418 and 13885419)

head-v5 (DINOv3) and head-v8 (V-JEPA) at the planner setting, the 2,158 scored held-out moments that go 1 m or further,
split by the bins of `gray/recall.py`. Share of drawn paths ending within 1 m of where the person was after 5 s (in
brackets: with another moment's text), and going through something:

| Place last in view | Moments | head-v5 ends within 1 m | head-v8 ends within 1 m | head-v5 through | head-v8 through |
|---|---:|---:|---:|---:|---:|
| In view at now | 799 | 63.7 % (25.7) | 65.4 % (27.9) | 12.1 % | 10.7 % |
| Not now, within the 2 s given | 308 | 47.2 % (19.4) | 45.0 % (16.5) | 19.0 % | 20.0 % |
| 2 to 10 s before | 459 | 45.5 % (18.8) | 47.0 % (19.0) | 19.6 % | 18.5 % |
| 10 to 30 s before | 318 | 44.9 % (16.1) | 48.3 % (17.6) | 21.4 % | 21.9 % |
| Longer ago or never | 274 | 41.0 % (14.0) | 39.5 % (15.5) | 24.0 % | 23.8 % |

Named object reached (58 moments): in view at now or within the 2 s, 27 moments: head-v5 64.8 %, head-v8 58.3 %; seen
only before, or never, 31 moments: 57.7 % and 46.0 %.

- Both models are clearly worse when the destination is not in view at now: about 45 % against 64 %, and they go
  through something about twice as often. This is where a memory could help; it is 63 % of the going moments.
- Having seen the place within the 2 s given does not help: that row is like the rows of places seen longer ago.
  Neither model uses its 2 s of history to remember a place that has just left the view.
- head-v8 is not better than head-v5 on these moments (differences of 1 to 3 points on about 300 moments each, both
  ways). V-JEPA's clip is the same 2 s; it gives no memory beyond that, and none within it that shows here.
- The moments in view at now are also easier for other reasons (walking straight ahead; the other-text rate is higher
  too), so the gap is an upper bound on what memory can give.
- This table is the test for any memory added later (earlier keyframes with their poses, longer clips).

### head-v9: DINOv3 and V-JEPA together (30 Nov to 1 Dec, training 13885031 to 13885035, scored by 13900265 and 13900266)

head-v5's inputs unchanged (DINOv3 7 x 7 grid at now, `--ground`), with V-JEPA replacing the per-frame DINOv3 feature of
the 30 past frames (time slices, 1024-d) and V-JEPA's 7 x 7 grid at now added as 49 further tokens
(`--images @data/vjepa --patches @data/grids --image-dim 1024 --patch-dim 384 --clip-grid`). 40,000 steps as before.
Planner setting (4 steps, temperature 0.5), the same 3,000 held-out moments:

| | head-v5 (DINOv3) | head-v8 (V-JEPA) | head-v9 (both) |
|---|---:|---:|---:|
| Goes through something, going moments | 17.5 % | 17.0 % | 17.6 % |
| One draw from the recorded path, all moments | 47.4 cm | 46.6 cm | 47.4 cm |
| Free-distance error, walkable / blocked | 0.57 / 0.61 m | 0.52 / 0.57 m | 0.57 / 0.61 m |
| Named object reached (58 moments) | 61.0 % | 51.7 % | 57.8 % |
| Median distance to the object at the end | 0.68 m | 1.00 m | 0.83 m |
| Ends within 1 m of the place, in view at now | 63.7 % | 65.4 % | 63.1 % |
| ... place not in view at now (1,359 moments) | 45.0 % | 45.4 % | 43.5 % |

- Both encoders together give nothing over DINOv3 alone: obstacles and path distance are the same as head-v5, the named
  object is between the two (within what 58 moments can tell), and it does not keep head-v8's better free distance.
- No gain on moments that need memory either, as expected: the clip is still the 2 s.
- head-v5 stays the planner. The encoder is not what limits the model on these measures; three encoders' worth of
  inputs land on the same numbers.

### head-v8 against the EgoPriMo reimplementation (1 Dec, job 13903556, `gray/versus_egoprimo.py`)

The comparison of 25 Nov with head-v8 (V-JEPA) in place of head-v5; the body model is motion-v1 in both and keeps its
DINOv3 inputs. The same 1,500 held-out moments (the EgoPriMo and recorded rows come out as before: 76.5 cm, 27.1 %).

| | Joints | Aligned | Pelvis travels | Goes through something |
|---|---:|---:|---:|---:|
| EgoPriMo reimplementation | 76.5 cm | 10.2 cm | 1.49 m | 27.1 % |
| Ours, head-v5, from one frame | 52.3 cm | 8.0 cm | 1.50 m | 12.6 % |
| Ours, head-v8, from the frame at now | 48.3 cm | 8.0 cm | 1.55 m | 10.9 % |
| Ours, head-v5, with the 2 s before | 46.4 cm | 6.6 cm | 1.53 m | 12.5 % |
| Ours, head-v8, with the 2 s before | 44.9 cm | 6.5 cm | 1.59 m | 12.2 % |
| Ours, head-v8, from the frame at now, full sample | 57.3 cm | 9.2 cm | 2.12 m | 25.3 % |

- head-v8 is 1.5 cm nearer with the 2 s before, which is the fair row. "From the frame at now" is not one frame for
  head-v8: its features at now are computed from the 2 s clip, so its 4 cm lead there is partly the extra input.
- The paper's EgoPriMo numbers (MPJPE: reconstruction 17.60, generation 47.7, forecasting 45.6 cm) are from its own
  protocol and are not comparable with these rows.
- Started the same day: `ee-head-v3` and `ee-motion-v3` (`gray/flex.py --images vjepa`, jobs 13903542 to 13903544 and
  13903547 to 13903549), for the UniEgoMotion tasks with V-JEPA features. Result: the section of 2 Dec below.

### V-JEPA features on UniEgoMotion's data, in the paper's protocol (2 Dec, `ee-head-v3`, `ee-motion-v3`, jobs 13903542 to 13903549; scored by 13918217, 13918689, 13918690 on Viper)

`gray.flex --ee4d @data/ee4d --images vjepa`, 60,000 steps each, otherwise as v2. Scored as v2 was (`gray/as_uem.py write`,
UniEgoMotion's `eval/compute_3d_metrics.py`, all 4,405 validation clips, one sample, 20 steps, full noise, seed 0):

| | Reconstruction | Generation, 0 to 2 s | Forecasting, 2 to 4 s |
|---|---:|---:|---:|
| UniEgoMotion, paper | 10.0 cm | 22.6 | 20.6 |
| UniEgoMotion, released model | 10.02 | 22.49 | 20.50 |
| ours, its DINOv2 features (v2) | 10.42 | 21.82 | 19.63 |
| ours, V-JEPA 2 (v3) | 9.88 | 20.28 | 19.30 |

After alignment v3 has 5.68 / 7.06 / 6.91 cm (UniEgoMotion 5.34 / 6.96 / 7.04); head 6.23 / 18.02 / 17.11. V-JEPA is ahead of
DINOv2 in all three tasks, most in generation (1.5 cm), and ahead of UniEgoMotion in all three. One seed; the spread over
seeds was 0.3 cm in the earlier comparison. The metric script takes 8 min per task on Viper's GPU, so the three tasks do
not fit one 15-minute test job.

### UniEgoMotion's numbers as the EgoPriMo paper reports them: not reproduced (2 Dec, on the workstation)

The EgoPriMo paper (arXiv 2606.08495) gives UniEgoMotion, retrained by its authors without text, on Ego-Exo4D
generation 48.8 cm (aligned 11.6), EgoPriMo 45.2 (10.6); on Nymeria generation 116.8 (12.7), forecasting 88.8 (12.4),
reconstruction 38.9 (11.1). It does not say the clip length, frame rate, alignment or number of samples for generation.
The saved generation predictions of the released UniEgoMotion model on its 4,405 validation clips, scored in every way
tried (22 joints, cm):

| Window | As is | Pelvis matched at frame 0 | One similarity fit per clip | Per-frame fit, rigid | Per-frame fit, with scale | Pelvis matched per frame |
|---|---:|---:|---:|---:|---:|---:|
| Whole clip (up to 8 s) | 37.6 | 35.3 | 20.5 | 8.1 | 7.4 | 12.2 |
| 0 to 2 s | 22.5 | 19.4 | 11.7 | 7.6 | 7.0 | 10.5 |
| 2 to 8 s | 44.2 | 33.1 | 18.2 | 8.3 | 7.6 | 12.9 |

None gives 48.8 and 11.6; the nearest are 44.2 cm (as is, 2 to 8 s) and 12.2 cm (pelvis matched per frame, which is not
what "PA" usually means). The same scoring gives the UniEgoMotion paper's own numbers (22.5 generation at 0 to 2 s, 10.0
reconstruction), so the scoring is right in that protocol; what the EgoPriMo paper did differently (its retrained
model, its windows, its SMPL conversion) cannot be told from the paper. `ee-motion-v2` in the same columns, whole clip:
35.1, 36.0, 20.4, 8.3, 7.6, 12.3. The Nymeria rows would need UniEgoMotion trained on Nymeria; not done.

### Can the comparator choose among drawn head paths? (`gray/choose.py`, 30 Nov, jobs 13885423 and 13885444)

Question (owner, after the supervisor meeting): Navigation World Models (arXiv 2412.03572) draws several paths, lets a
world model imagine the views along each and keeps the best. The comparator is such a model; can it choose among the
draws of head-v5? Nothing trained. Planner setting (4 steps, half the noise), 8 draws, the 3,000 held-out moments of
`gray/score.py` with the same seeds ("any draw" reproduces its 17.5 %). There is no goal image, so a draw is rated by
how uncertain the comparator is about the views along it (compare-v2: class token; compare-v3: grid), by the free
distances head-v5 predicts at now, or by those distances estimated again after 1, 2, 3 and 4 s from the imagined
views. Control: the draw that gets least far.

Moments that go 1 m or further (2,158):

| How the draw is chosen | Goes through something | Gets 1 m or further | Gets | Named object (58) | Tells two draws of one moment apart |
|---|---:|---:|---:|---:|---:|
| Any draw | 17.5 % | 84.1 % | 1.78 m | 61.0 % | |
| Most sure, class token | 17.3 % | 82.8 % | 1.76 m | 62.1 % | 0.51 |
| Most sure, grid | 16.7 % | 82.9 % | 1.75 m | 62.1 % | 0.54 |
| Free distances at now | 14.3 % | 82.1 % | 1.70 m | 53.4 % | 0.63 |
| Free distances from the imagined views | 17.1 % | 84.0 % | 1.77 m | 56.9 % | 0.52 |
| The shortest draw (control) | 12.7 % | 75.9 % | 1.56 m | 51.7 % | 0.67 |
| Best of the 8 (needs the truth) | 4.9 % | | | | |

Recorded paths: 7.3 %. Last column: of a clear and a colliding draw of the same moment, how often the clear one is
rated better (0.5 is chance).

- The comparator's uncertainty does not pick the clear draw (0.51 and 0.54). Over all draws it does go with
  collisions (0.61), and colliding draws are less certain on average (log variance -0.66 against -0.76), but that is a
  difference between moments, not between the draws of one moment: at half the noise the 8 draws are close together
  and the comparator, which predicts an average view, rates them nearly alike.
- The free distances estimated from imagined views are worse than those from the real view at now (17.1 against
  14.3 %). The imagined views are averages, reduced to 64 components per cell, and head-v5 never saw such inputs.
- The free distances at now are the only rating that helps (14.3 %), as found on 22 Nov, and they cost the named
  object (53 against 61 %, 58 moments). Always taking the shortest draw does better on collisions (12.7 %) by going
  less; no noise at all gives 13.9 % without any chooser.
- So with the present models the NWM step does not work here. What NWM has and this lacks: a goal to rate against,
  and a model that produces a definite view for a path (a sample) rather than an average with a variance trained only
  on walked paths. Not tried: more spread among the draws (full noise, where the ceiling is 3.7 %), a comparator
  trained on paths that were not walked (placed or turned paths, with the map as the target), and rating against
  the text.


## A place to test the closed loop: Replica (from 30 Nov 2026, `replica/`, on the workstation)

Question (owner): everything so far is scored open-loop, 5 s from a recorded start. What is missing is a place to put the
model, name a goal and see whether it gets there without hitting things, in homes it never saw, with pictures close
enough to Nymeria's that the model can read them. The owner proposed Replica (18 scans of real rooms, with labelled
objects). `replica/README.md` says how it is set up and what each script does.

### Does the planner read Replica's pictures? (`replica/gap.py`, 30 Nov)

Before building on it: head-v5 says how far the way is free around the camera (its training target of 21 Nov), and in
Replica the truth is known exactly. 1,080 views, 60 per scene: a random walkable point and heading, with the height, pitch
and roll of a held-out Nymeria moment at now (median 1.59 m, looking 23 degrees down), the pinhole of `gray/pinhole.py`.
Truth by the rule of `gray/ground.py`: the first 5 cm cell along a direction with scene geometry 0.3 to 1.5 m above the
floor. The model is given the frame at now only, no history and no sentence (both happen in training). Error of the
blocked distance in the three directions inside the view, as in the training log:

| Pictures | Views | Error | Always the median | Rank correlation | Median truth / guess |
|---|---:|---:|---:|---:|---:|
| Nymeria, a training home (Loc_08) | 1,147 | 0.34 m | 0.90 m | 0.88 | 1.40 / 1.33 m |
| Nymeria, held-out homes | 1,500 | 0.62 m | 1.17 m | 0.76 | 1.35 / 1.27 m |
| Replica as Habitat draws it (vertex colours) | 1,080 | 0.91 m | 0.81 m | 0.36 | 1.40 / 0.86 m |
| Replica, its own renderer (full textures) | 1,080 | 0.76 m | 0.81 m | 0.49 | 1.40 / 1.04 m |
| ... the 9 apartments | 540 | 0.76 m | 0.91 m | 0.60 | 1.50 / 1.13 m |
| ... hotel, offices, single rooms | 540 | 0.77 m | 0.71 m | 0.35 | 1.30 / 0.95 m |

Errors are within 0.02 m over resampled views. With 2 s of history the held-out Nymeria error is 0.60 m (the training
log's 0.61 m). Check of the pipeline: 150 real frames per split decoded from the videos and encoded again on the
workstation give the same error as the stored features (cosine of the class tokens 0.99).

- Current Habitat cannot draw Replica's HDR textures and shows one colour per vertex: smeared, and the model then does
  worse than a constant guess. Replica's own renderer halves the gap to held-out Nymeria homes.
- Brightness is not it: the renderer's default exposure, two lower ones and each picture scaled to Nymeria's mean (78 of
  255) all give 0.76 to 0.77 m.
- The apartments are readable (correlation 0.60, single scenes up to 0.78), the offices and single rooms are not
  (no better than a constant guess). The benchmark uses the 9 apartments: 3 scans and 6 arrangements of one flat.
- The model takes Replica's rooms for tighter than they are (1.04 against 1.40 m). Replica's truth is complete while
  Nymeria's maps miss furniture, which would push the other way.
- Not separated: the views look in random directions, people look where they go. Part of what is left may be that.


### The closed loop (`replica/loop.py`, 30 Nov)

The 9 apartments, 24 episodes each. An episode: a start on walkable floor with a random heading and an ordinary upright
Nymeria head pose, 2 to 6 m of walking from the nearest object of a class (12 classes that Nymeria's sentences also name:
sofa, table, chair, door, refrigerator, sink, kitchen counter, cabinet, television, trash bin, stairs, bed; in turn), and the
sentence "C walks towards the <object>." Every second head-v5 plans 5 s from the frames it has seen so far (up to 2 s; one
frame at the start) and the sentence, at the planner setting (4 steps, half the noise); the first second is walked at 15
frames per second and every frame is rendered and encoded. A step whose head position would be in a blocked cell
(geometry 0.3 to 1.5 m above the floor) or more than 0.6 m from walkable floor is refused: the camera turns as planned but
stays. 12 s per episode; there is no stop signal. "There": within 1 m of the object's box, seen from above. The other
sentence is that of another class in the same scene, scored against the original object; all three settings have the
same starts and the same noise.

| Sentence | There at some time | There at the end | Of the way covered | Steps refused | Episodes with a refused step | Walked |
|---|---:|---:|---:|---:|---:|---:|
| The object's | 31 % | 20 % | 51 % | 14.1 % | 43 % | 4.7 m |
| Another object's | 23 % | 12 % | 48 % | 14.9 % | 40 % | 4.8 m |
| None | 7 % | 6 % | 28 % | 6.7 % | 24 % | 2.6 m |

216 episodes per row; the way is 3.5 m on average. The object's sentence against another's: +8 points at some time
(95 %: +2 to +15), +8 at the end (+2 to +14); against none +24 (+18 to +30).

| Where the object is at the start | Episodes | The object's | Another's | None |
|---|---:|---:|---:|---:|
| Ahead (within 40 degrees of the view direction) | 67 | 51 % | 42 % | 18 % |
| To the side (40 to 100) | 56 | 34 % | 21 % | 5 % |
| Behind | 93 | 15 % | 10 % | 1 % |
| The way is 2 to 3.5 m | 122 | 38 % | 34 % | 11 % |
| The way is 3.5 to 6 m | 94 | 22 % | 9 % | 2 % |

(There at some time.) By class, the sentence helps for the kitchen counter (71 against 21 %), the sofa (17 against 3 %)
and the sink (27 against 7 %), and not for the cabinet, chair, television or trash bin; 7 to 30 episodes per class.

- The first number for the stated goal: in a home it never saw, told where to go, the planner gets there in 3 of 10
  episodes and is still there at the end in 2 of 10.
- A sentence makes it walk (4.7 against 2.6 m) and that alone finds many objects: with another object's sentence it
  arrives in 23 %. What the sentence says adds 8 points. On Nymeria the open-loop measure was 61 % with the sentence
  against 25 % with another (58 moments, 5 s, an object that the person did reach); here the object may be behind the
  camera or in another room, which Nymeria's 5 s samples rarely are.
- It does not search. When the object is behind, it arrives in 15 %; for ways over 3.5 m in 22 %. Nothing in training
  asks for turning round to look; `gray/recall.py` counted how few moments need memory.
- It gets stuck. 14 % of the steps are refused, in 43 % of the episodes; the 21 % of episodes with 3 s or more of
  refused steps never arrive, the others arrive in 39 %. The plan after a refused step is made from the same place and
  mostly runs into the same thing. Open-loop the planner went through something in 17.5 % of 5 s paths; over 12 s with
  nothing to push it back out that compounds.
- It does not stop: of the episodes that arrive, a third have left again by the end.
- Limits: Replica's pictures are read worse than a real unseen home's (the section above), so this is the model with
  a handicap. One flat in six arrangements is 6 of the 9 scenes. The head path alone is tested, the body is not
  generated and its collisions are not counted. Refusing a step is harsher than a person, who slides along a wall.
  Whether the object is in view at the start is approximated by the direction to it, not checked for walls in between.
- Videos of two kept episodes per scene: workstation `gray/local/replica_env/runs/head-v5-b/`; one that arrives and one
  that gets stuck are on the status page.
- Next, in the order they look worth it: a baseline to put the numbers against (walking straight; the shortest path as
  the ceiling); what a refused step should do (slide, or tell the planner); a stop rule; the comparator in the loop,
  for which Replica's six arrangements of one flat are the moved-furniture test; and training on what this shows is
  missing (turning to look, getting out of a dead end).

### Baselines, sliding and a stop rule (`replica/baselines.py`, `replica/loop.py --refused slide`, 30 Nov)

The same 216 episodes, walked by rules that see nothing, at the planner's own speed while moving (0.46 m/s):

| Who walks | There at some time | There at the end | Covered of the way |
|---|---:|---:|---:|
| Straight ahead | 6 % | 6 % | 19 % |
| Straight, a new random direction when bumping | 10 % | 7 % | 35 % |
| head-v5, no sentence | 7 % | 6 % | 28 % |
| head-v5, another object's sentence | 23 % | 12 % | 49 % |
| head-v5, the object's sentence | 31 % | 20 % | 51 % |
| The shortest way over the floor (knows where the object is) | 96 % | 96 % | 100 % |

- The planner is 21 points above the random wanderer (95 %: +14 to +28) and 65 below what can be reached. At 1 m/s the
  wanderer is there at some time in 27 % of the episodes (and still there at the end in 10 %), so "at some time" is
  generous to anything that covers ground; "at the end" is the stricter number.
- **Sliding.** A step into something now keeps its part along the obstacle (the normal is the gradient of the distance
  to the free space, smoothed over 10 cm). Nothing changes: 31 %, 20 %, 51 %. Of the steps 8.5 % are refused and 5.6 %
  slide (14.1 % were refused before). The episodes held for 3 s or more are still 21 %, and 2 % of them arrive (39 % of
  the others). The planner walks straight at the obstacle, so there is little to slide along. Sliding is the default from now on.
- **A stop rule cannot be read off the plan.** Where the 5 s plan ends is 1.64 m from here (median) within 1 m of the
  object, 1.81 m at 1 to 2 m, 1.89 m further away. Stopping at the first plan shorter than 0.5 m ends 13 % of the
  episodes, 2 % at the object; shorter than 1 m: 43 % and 7 %. The model does not know it has arrived. "C walks towards
  the sofa." has no end in it, and in Nymeria the next sentence begins at that point.

### The comparator in the loop (`replica/loop.py --compare --pivot`, 30 Nov, `compare-v2`)

The user's statement of what the comparator is for (30 Nov): the model thinks ahead what it should see, realises that it
thought wrong when the scene looks different, and pivots to another plan. Not mainly a detector of moved furniture.
Tested as that. With every plan the comparator of the class token says what the camera should show during the planned
second; after the second is walked this is held against what the camera showed.

Watching only (216 episodes, the object's sentence; identical to the run without it):

- It reads Replica: the surprise has median 1.10 (5 to 95 %: 0.81 to 1.86), as on held-out Nymeria (1.10).
- It does not see the plan fail. In the seconds in which 5 or more steps were refused or slid (16 % of the seconds) the
  surprise is 1.18 against 1.10 in the free ones (AUC 0.59); for the first such second, when another plan would be
  needed, the AUC is 0.53. The raw mismatch is no better (0.46). The surprise of an episode does not tell whether it arrives (0.53).
- The expectation along the planned poses and along the poses really taken give the same signal (medians 1.10 and
  1.10): within one second, having walked 0.4 m and standing before a cupboard give nearly the same class token.

Acting on it. After a second that triggers, the next plan is another one: of 8 drawn with full noise, the one that ends
furthest from where the last plan would have ended. Three triggers, each in about 16 % of the seconds:

| Trigger | There at some time | At the end | Episodes held 3 s or more | Of the 46 episodes held without a pivot, arrive |
|---|---:|---:|---:|---:|
| None | 31.0 % | 20.4 % | 21.3 % | 2 % |
| A bumper (5 or more steps of the second refused or slid) | 31.0 % | 20.4 % | 17.1 % | 4 % |
| The comparator's surprise above 1.39 | 31.5 % | 22.2 % | 20.4 % | 7 % |
| At random | 33.3 % | 22.2 % | 20.4 % | 9 % |

- No trigger helps (against none: bumper 0.0, 95 %: -1.4 to +1.4; surprise +0.5, -2.3 to +3.7; random +2.3, -0.9 to +5.6).
- The bumper is the perfect trigger for getting stuck and gives nothing. So the missing part is not noticing but the
  other plan: another draw of the same planner in front of the same obstacle is no way round it. The comparator
  cannot be shown to help before the planner has a second plan worth taking.
- Two things would have to change for the idea to be testable: (1) a planner whose alternatives differ in kind (turn
  round, go round, look elsewhere), which is the same lack as "does not search"; (2) an expectation that separates
  "I got on" from "I did not": the image grid (`compare-v3`) or a horizon longer than one second, since the class token one second ahead does not.

## The baselines in Replica: one look, then no second look (2 Dec 2026, `replica/blind_*.py`, on the workstation)

Question (owner, for the group meeting): show UniEgoMotion and EgoPriMo making their clip from the first view and then walking
into something that view did not show, as meshes in a scene. Replica's 9 apartments, unseen by both. The 216 starts of
`loop.py` (seed 0, 24 per apartment); the first view drawn by Replica's renderer as in the loop.

- `blind_starts.py`: the starts and their first views. `blind_egoprimo.py`: our EgoPriMo reimplementation (`all-medium-v1`,
  `best.pt`, copied from Viper), generation task, first view and "C walks towards the <object>.", 50 steps, 8 s.
  `blind_uem.py`: UniEgoMotion as released, generation task, the DINOv2 class token of the first view only, 8 s; a validation
  sample of its own data is the mould the feature is put into (image features and camera path of the mould zeroed).
- `blind_score.py`: a body is in something while its pelvis is 10 cm or deeper inside scene geometry (0.3 to 1.5 m above the
  floor) or outside the rooms, for 0.3 s or longer, while moving. For the first such moment: was the place in the first picture
  (out of view: more than half the field of view to the side; hidden: something else in the line of sight 0.4 m or more before it).

| | Clips | Go into something | of them: in view | hidden | out of view | Pelvis travels in 8 s |
|---|---:|---:|---:|---:|---:|---:|
| EgoPriMo reimplementation | 216 | 131 | 72 | 27 | 32 | 4.00 m |
| UniEgoMotion (released) | 216 | 14 | 4 | 2 | 8 | 1.18 m |

- EgoPriMo walks far and into something in 61 % of the clips; in 59 of 131 the place was not shown by the first view.
  UniEgoMotion moves little and so runs into things rarely (6 %), mostly at places the first view did not show (10 of 14).
- `blind_render.py`, `blind_blender.py`: chosen clips as videos (workstation `local/replica_env/runs/blind/videos/`): the first
  view, the body as a mesh in the scan with the ceiling cut away (red while in something), and what a camera on the body's head
  would show, drawn by Replica's renderer.
- Limits: one draw per start; the first views are renders (the planner reads them worse than real frames, and for UniEgoMotion
  a pinhole render is far from the Aria frames it was trained on); EgoPriMo is our reimplementation; "in view" is judged on the
  2D map, not by what a person would recognise in the picture. No number for our chain on the same 8 s open loop was made.

### Our chain on the same 216 starts (2 Dec 2026, `replica/blind_ours.py`)

Question (owner): the row for ours in the table above. Two settings, the same starts, first views and rule.
**One look**: head-v5 (4 steps, half the noise) is given the first view and the sentence and nothing before, plans 5 s once;
motion-v1 (4 steps, noise 0.3) generates the body along it without a past body. **Looks again**: as `loop.py`, every second
the camera's view is drawn and a new 5 s plan is made, the first second is walked; no step is refused, so the body goes
wherever the plan goes; 8 s. The body along the walked head path: 5 s without a past body, then from 3 s on once more with its
own 2 s before as the past. The body's head joint stays 8 to 9 cm from the camera, seen from above.

| | First 5 s: go into something | of them not shown by the first view | walked | 8 s: go into something | walked |
|---|---:|---:|---:|---:|---:|
| EgoPriMo reimplementation | 95 | 39 | 2.59 m | 131 | 4.00 m |
| UniEgoMotion (released) | 6 | 4 | 0.79 m | 14 | 1.18 m |
| Ours, one look | 36 | 20 | 2.27 m | | |
| Ours, looks again | 18 | 8 | 2.47 m | 31 | 3.94 m |

Of 216 clips each. The EgoPriMo paper has no number for this test.

- With one look ours goes into something in 17 % of the clips in 5 s (the 17.5 % of head-v5's paths on held-out Nymeria homes
  is the same order), EgoPriMo in 44 % at a similar distance walked.
- Looking again halves it (36 to 18 in the first 5 s) and holds over 8 s: 31 against EgoPriMo's 131 at the same distance walked.
- UniEgoMotion's low count comes with hardly moving and is not comparable.
- On the four starts of the baseline videos (97, 128, 126, 75) ours goes into nothing in either setting; at 128 ("towards the
  television") it arrives at the television (video `Ours-loop-128.mp4`).
- Limits as above: one draw per start, renders as first views, a reimplemented EgoPriMo. "Not shown by the first view" means
  little for the looks-again run after its first second. Reaching the object was not scored here (the benchmark of 30 Nov does that, with refused steps).


## UniEgoMotion retrained on Nymeria and Ego-Exo4D: started (2 Dec, Viper)

Why: the EgoPriMo paper's UniEgoMotion rows are from a model its authors retrained "on Nymeria and processed EgoExo4D without
text conditioning"; the released model does not give them under any scoring tried (section above). If our retraining scores
near the paper's rows (Ego-Exo4D generation 48.8 / 11.6 cm; Nymeria generation 116.8 / 12.7, forecasting 88.8 / 12.4,
reconstruction 38.9 / 11.1), the scoring is the paper's and its EgoPriMo rows become comparable.

- Data (`gray/nymeria_uem.py`, `/ptmp/enazaren/uem`): Nymeria in UniEgoMotion's format. 1,074 recordings converted; 66 dropped
  for body and camera clocks that do not line up (correlation under 0.5, as the EgoPriMo reimplementation does). Train 899
  recordings, 234.1 h; held-out homes 109 recordings, 28.2 h. Ego-Exo4D train 84.4 h. The mix is 74 % Nymeria.
- Approximations: bodies are SMPL, refitted to SMPL-X shape by a ridge fit (worst joint of the skeleton off by 7.0 cm);
  hands are Ego-Exo4D's mean hand pose; image features are DINOv2 ViT-L class tokens of the 15 fps preview video (fisheye,
  upright), 5 per second. Statistics for normalisation are of the mix, over a quarter of its frames.
- Check through UniEgoMotion's representation: camera path mean within 0.01 deviations (median) of Ego-Exo4D's.
- Training (`jobs/uem.sbatch train`, run `uem-mix-v1`, jobs 13922723 to 13922752): UniEgoMotion's code and settings, one
  model, no text. Patched to count steps: 785,400 (the original's 350 epochs of Ego-Exo4D), learning rate drop at 6/7, a
  resume state every 1,000 steps. An epoch of the mix is 8,602 steps; 9.3 steps per second.
- Not yet: scoring. Held-out Nymeria clips: `gray.nymeria_uem truth`.

### DINOv3 against V-JEPA 2 as the planner's features, on the same 216 starts (2 Dec 2026, `replica/blind_ours.py --planner head-v8`)

Question (owner): did V-JEPA features already help with generalisation? head-v8 (V-JEPA 2 clips of the 2 s up to now, 256 x 256,
as `gray/vjepa.py`) in place of head-v5; the body model is motion-v1 (DINOv3) in both. Before 2 s have been walked, the first
picture stands in for the frames before it. Also scored for every model: does the pelvis come within 1 m of the named object.

| Looks again, 8 s, of 216 | Go into something | Within 1 m of the object | Walked |
|---|---:|---:|---:|
| head-v5 (DINOv3) | 31 | 41 | 3.94 m |
| head-v8 (V-JEPA 2) | 20 | 31 | 3.52 m |

- Paired over the starts (bootstrap): going into something 5.1 points fewer with V-JEPA (95 %: 0.0 to 10.2), reaching the object
  4.6 points fewer (95 %: -0.9 to 9.7). It walks less far. No clear gain; the same picture as on held-out Nymeria homes
  (obstacles level, named object reached less often).
- One look (5 s): head-v8 goes into something in 85 clips against 36 for head-v5, 59 of them out of the first view. It is given
  a clip of one repeated picture there, which it never saw in training (always 2 s of moving video); not a fair test of it.
- Within 1 m of the object, others: EgoPriMo reimplementation 27 in 8 s, UniEgoMotion 0, ours one look 6 in 5 s (either planner).
  Without refused steps, so not the 31 % of the benchmark of 30 Nov.
- One draw per start.

## UniEgoMotion retrained on Nymeria and Ego-Exo4D: scored (4 Dec 2026, Viper, `jobs/uem_score.sh uem-mix-v1`)

Training finished on 4 Dec (785,400 steps, 27 jobs of 1 h). Scored with UniEgoMotion's own scripts (`eval/save_uem_preds.py`:
every 10th validation window of 8 s, one sample, 1,000 steps, seed 62; `eval/compute_3d_metrics.py`, 22 body joints; sampling
jobs 13969226 to 13969228 and 13969230 to 13969232, 30 min each; scoring 13969229 and 13969233). MPJPE / after alignment, cm:

| | Reconstruction, whole clip | Generation, 0 to 2 s | Generation, whole clip | Forecasting, 2 to 4 s | Forecasting, whole clip |
|---|---:|---:|---:|---:|---:|
| Ego-Exo4D, 4,405 clips: `uem-mix-v1` | 17.2 / 6.4 | 26.5 / 7.9 | 46.7 / 8.4 | 26.0 / 8.0 | 31.4 / 7.8 |
| Ego-Exo4D: UniEgoMotion as released | 10.0 / 5.3 | 22.5 / 7.0 | 37.6 / 7.4 | 20.5 / 7.0 | |
| Ego-Exo4D: UniEgoMotion in the EgoPriMo paper | | | 48.8 / 11.6 (window not stated) | | |
| Held-out Nymeria, 4,909 clips: `uem-mix-v1` | 18.6 / 7.9 | 57.6 / 10.8 | 104.9 / 10.9 | 38.6 / 10.4 | 57.1 / 10.2 |
| Nymeria: UniEgoMotion in the EgoPriMo paper | 38.9 / 11.1 | | 116.8 / 12.7 | | 88.8 / 12.4 |
| Nymeria: EgoPriMo in its paper | 17.60 / 7.54 | | 47.7 / 11.3 | | 45.6 / 11.1 |

- Generation over the whole 8 s is near the paper's UniEgoMotion rows on both data sets (46.7 against 48.8, 104.9 against
  116.8 cm), which fits a score over the whole clip without alignment. The aligned numbers are lower than the paper's in every
  cell (8.4 against 11.6, 10.9 against 12.7), so its "PA" is probably not the per-frame fit with scale of UniEgoMotion's script.
- Reconstruction and forecasting on Nymeria are not reproduced: 18.6 against 38.9 and 57.1 against 88.8 cm. Our retrained
  UniEgoMotion reconstructs Nymeria as well as the paper says EgoPriMo does (18.6 / 7.9 against 17.60 / 7.54). Forecasting scored
  over 2 to 8 s only (what is not given) would be higher than 57.1; not computed yet, the per-2-s values are in the metric files.
- On Ego-Exo4D the retrained model is worse than the released one (reconstruction 17.2 against 10.0 cm, head 14.6 cm off although
  the camera path is given). The mix is 74 % Nymeria at the same number of steps, and Nymeria's bodies, hands and features are
  approximations (section above); which of these costs the 7 cm is not known.
- Limits: one sample, one seed; other homes, clips and conversion than the paper's; the paper's protocol is still not known.
- Files: `/ptmp/enazaren/uem/exp/uem-mix-v1/on-ee4d` and `on-nymeria` (`preds_ee4d_<task>.pkl`, `metrics_3d_ee4d_<task>.pkl`).

### Forecasting from 2 s on, and our Ego-Exo4D chain on the same Nymeria clips (4 to 5 Dec 2026, jobs 13971534 to 13971536)

`as_uem table --rest`: forecasting over the stretches from 2 s on (what is not given). `jobs/uem_ours.sh ee-head-v2 ee-motion-v2`:
the held-out Nymeria recordings in UniEgoMotion's format converted with `gray/ee4d.py` (`/ptmp/enazaren/gray/nymeria-uem`, 1,744
segments, 28.2 h), `as_uem write` (20 steps, full noise, seed 0), UniEgoMotion's metric script. The chain was trained on Ego-Exo4D
only and never saw Nymeria. Held-out Nymeria, 4,909 clips of 8 s, MPJPE / after alignment, cm:

| | Reconstruction | Generation, 0 to 2 s | Generation, 8 s | Forecasting, 2 to 4 s | Forecasting, 8 s | Forecasting, 2 to 8 s |
|---|---:|---:|---:|---:|---:|---:|
| UniEgoMotion retrained on the mix (`uem-mix-v1`) | 18.6 / 7.9 | 57.6 / 10.8 | 104.9 / 10.9 | 38.6 / 10.4 | 57.1 / 10.2 | 71.3 / 10.7 |
| ours, trained on Ego-Exo4D only (v2) | 19.6 / 10.2 | 36.8 / 10.6 | 75.9 / 10.8 | 35.0 / 10.6 | 52.0 / 10.6 | 64.0 / 10.8 |
| UniEgoMotion in the EgoPriMo paper | 38.9 / 11.1 | | 116.8 / 12.7 | | 88.8 / 12.4 | |
| EgoPriMo in its paper | 17.60 / 7.54 | | 47.7 / 11.3 | | 45.6 / 11.1 | |

- Forecasting of `uem-mix-v1` over 2 to 8 s: 71.3 cm, 80 % of the paper's 88.8 (57.1 over the whole clip). On Ego-Exo4D 39.9 / 8.3.
- Our chain, without having seen Nymeria, is ahead of the retrained UniEgoMotion in generation (75.9 against 104.9 cm) and forecasting
  (52.0 against 57.1), and 1 cm behind in reconstruction (2.3 cm after alignment). Its head is 12.95 cm off in reconstruction
  (UniEgoMotion 12.57), so the camera axes of the conversion are right; the conversion's own check (heading against direction of
  travel, cosine 0.14) says nothing for segments of 60 s.
- Not known: how much each model moves. On Ego-Exo4D standing still beat both models on this measure, so the travelled distance
  and a standing-still row are needed before "ahead in generation" means better motion. One sample, one seed.
- The scoring job waited 12 h on priority (585 jobs pending on `apu1`).

### head-v10: CLIP's one sentence vector in place of its word pieces (7 Dec 2026, trained and scored on the workstation)

Question (user, 7 Dec): does the head model need CLIP's output per word piece (up to 77 tokens of 768), or is CLIP's one sentence
vector (a single token of 768, `text_sentence.npy` of the cache) enough? `head-v10` is head-v5 with `--text sentence`, everything
else the same (grid at now, `--ground`, 40,000 steps, seed 0). Trained on the workstation (81 min on the RTX 3090, 6 workers) from
a copy of the data: `gray/grid_rows.py` cuts the grids to the frames that can be now (32 GB in place of 621 GB; Viper
`grids-moments`, workstation `local/data/grids-moments`). The run is only on the workstation (`local/data/runs/head-v10`).
Planner setting (4 steps, noise 0.5), the same 3,000 held-out moments, 8 draws; one training run each.

| | head-v5 (word pieces) | head-v10 (one vector) | Recorded |
|---|---:|---:|---:|
| Goes through something, moments that go | 17.5 % | 15.8 % | 7.3 % |
| Touches a wall, moments that go | 8.9 % | 8.7 % | 0 % |
| Gets 1 m or further, moments that go | 84.1 % | 78.5 % | 100 % |
| Goes when the sentence mentions walking | 82.0 % | 76.4 % | 92.0 % |
| Goes when it does not | 7.8 % | 9.8 % | 15.9 % |
| Named object (58 moments): ends within 1 m | 61.0 % | 46.1 % | |
| ... at least one of 8 draws | 67.2 % | 51.7 % | |
| ... with another moment's sentence | 21.6 % | 24.6 % | |
| ... median distance at the end | 0.68 m | 1.03 m | |
| Held-out loss at step 40,000 | 0.114 | 0.127 | |
| One draw from the recorded path, 20 steps (training log) | 56.0 cm | 63.8 cm | |

- The one vector loses what the sentence says in detail. The named object is reached in 46 % against 61 % (58 moments, about 9
  moments' difference), and the path ends a third of a metre further from it. Whether to go is still read, less well (76 against 82 %).
- Fewer collisions (15.8 against 17.5 %) come with going less often (78.5 against 84.1 %), so they are not a gain.
- The word pieces stay. T5-base features of all sentences are cached for a later comparison (`gray/t5.py`, Viper `t5/`, 29 GB; per
  word piece and their mean). CLIP cuts 6 % of the sentences at 77 word pieces (10,684 of 169,561); T5 cuts none (longest 258).

### head-v11: T5 word pieces in place of CLIP's (7 Dec 2026, trained and scored on the workstation)

Question (user, 7 Dec): is T5 a better text encoder for the head model than CLIP? `head-v11` is head-v5 with `--text t5`
(T5-base encoder, 768 per word piece, no sentence cut; `gray/t5.py`), everything else the same. Trained on the workstation
(150 min, the sequences are longer than CLIP's), run only there (`local/data/runs/head-v11`). Planner setting (4 steps,
noise 0.5), the same 3,000 held-out moments, 8 draws; one training run each.

| | head-v5 (CLIP word pieces) | head-v11 (T5 word pieces) | Recorded |
|---|---:|---:|---:|
| Goes through something, moments that go | 17.5 % | 18.9 % | 7.3 % |
| Touches a wall, moments that go | 8.9 % | 9.2 % | 0 % |
| Gets 1 m or further, moments that go | 84.1 % | 84.5 % | 100 % |
| Goes when the sentence mentions walking | 82.0 % | 82.2 % | 92.0 % |
| Goes when it does not | 7.8 % | 8.0 % | 15.9 % |
| Named object (58 moments): ends within 1 m | 61.0 % | 55.4 % | |
| ... at least one of 8 draws | 67.2 % | 70.7 % | |
| ... with another moment's sentence | 21.6 % | 19.8 % | |
| ... median distance at the end | 0.68 m | 0.91 m | |
| Held-out loss at step 40,000 | 0.114 | 0.113 | |
| One draw from the recorded path, 20 steps (training log) | 56.0 cm | 56.3 cm | |

- T5 is level with CLIP's word pieces on whether to go, how far, the loss and the path distance. It is not better anywhere by
  more than one run's noise.
- On the named object it is lower (55 against 61 %, about 3 of 58 moments) and ends 0.2 m further away, while at least one of
  the 8 draws arrives slightly more often. 58 moments and one seed do not separate the two.
- Slightly more collisions (18.9 against 17.5 %), at the same share that goes.
- CLIP's word pieces stay: no gain from T5, and it trains almost twice as long. That CLIP cuts 6 % of the sentences at 77 word
  pieces does not show as a loss.

### steerv1: one model for head path and body (design agreed 7 Dec 2026, `gray/steer.py`)

One transformer (8 layers, 512 wide, 27.1 M parameters) in place of the chain head model -> body model. It is the baseline
that later models are compared with.

- **A sample** is the 75 frames (5 s) from the start of a narration sentence (moved by -5 to +15 frames in training). One
  token per frame holds the head pose (9) and the body (36: pose latent 32, pelvis x and z, sin and cos of the root yaw).
  Everything is expressed in the frame of the last seen frame.
- **N, the number of seen frames**: 1 in 15 % of the samples (generation), 2 to 60 in 70 % (forecasting), all 75 in 15 %
  (reconstruction). A seen frame carries its clean head pose and its image (DINOv3 class token); the others carry a
  "no image" token. The 7 x 7 grid is given once, for the last seen frame (49 tokens). Text: CLIP's word pieces, dropped in 10 %.
- **Each sample trains one part**, so that the head can never be read off a cleaner body. Head step: the unseen head poses
  are noised at one level, the body is pure noise on all frames, the loss is on the unseen head poses. Body step: the whole
  head path is clean, the body is noised with a level per frame (ActionPlan's sampler, with its weights), the loss is on the
  body of all frames. Half of the samples each; with all frames seen it is always a body step.
- **The body is never given as known**, also not on seen frames (as in ActionPlan, where the motion is never explicitly
  clean). No free-space target. The model predicts the clean value.
- **Sampling**: first the head path with the body at pure noise, then the body along the finished head path. With all
  frames seen the first stage is skipped.
- Left for later comparisons: the free-space target, a known body on seen frames (warm start when replanning), T5, frames
  before the sentence, and what the loop does when the sentence's 5 s are used up.
- Training: 80,000 steps, batch 128, on Viper (`runs/steerv1`), six chained 1-hour jobs submitted 7 Dec. A 300-step test on
  the real data and `tests/smoke_steer.py` pass. For a fair table head-v5 has to be scored from a single frame as well.

### `uem-mix-v1` did not get the original's low learning rate at the end (found 8 Dec 2026)

The original lowers the learning rate from 3e-5 to 3e-6 for its last 50 of 350 epochs (`StepLR`, `NUM_EPOCHS - 50`). Ours was
patched to do the same at 6/7 of the steps (673,200). But `UEM_Module.on_train_start` sets the learning rate back to
`TRAIN.LR` whenever `MODEL.CKPT_PATH` is given and `TRAIN.USE_CKPT_LR` is false, which is the case in every resumed job of the
chain ("Discarding LR of optimizer dict" in 26 of 27 logs). Read from the event files: 3e-6 from step 673,199 to the end of that
job (about 677,000), then 3e-5 again to the end (785,400). So 108,000 steps that should have run at 3e-6 ran at 3e-5.
Effect on the scores: not measured. To repair: continue from `epoch=69-step=602159.ckpt` with `TRAIN.USE_CKPT_LR True` (183,000
steps, 5.5 h); not started (user, 4 Dec: no training for now). `jobs/uem.sbatch train` should pass `TRAIN.USE_CKPT_LR True` when it resumes.
Other differences from the original training: the data (the mix, 74 % Nymeria, so each Ego-Exo4D clip is seen a quarter as often),
the normalisation statistics (of the mix), and 26 resumes (each repeats up to 1,000 steps; whether the averaged weights survive
a resume was not checked).

### steerv1: trained, and its head path scored against head-v5 (8 Dec 2026)

Training: 80,000 steps, batch 128. Steps 0 to 32,000 on Viper (three 1-hour jobs, about 10,000 steps each), the rest on the
workstation (5.9 steps/s on the RTX 3090, 2.4 h), from Viper's checkpoint; the queued Viper jobs were cancelled. The finished
run is on the workstation only (`local/data/runs/steerv1`); Viper's `runs/steerv1` holds step 32,000.

Held-out homes, as the training reports it (20 steps, full noise, 1,024 moments, one draw):

| Step | Head from 1 frame | ... moments that go | Head from 30 frames | Pelvis along the generated path, from 1 / 30 frames | Pelvis, all frames seen | Pose latent, all frames seen |
|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 80.3 cm | 98.6 cm | 57.5 cm | 75.1 / 37.1 cm | 12.1 cm | 0.852 |
| 30,000 | 68.7 cm | 85.4 cm | 44.7 cm | 64.6 / 28.4 cm | 8.3 cm | 0.779 |
| 50,000 | 64.6 cm | 80.0 cm | 40.4 cm | 60.2 / 26.0 cm | 8.0 cm | 0.728 |
| 80,000 | 62.2 cm | 77.8 cm | 36.8 cm | 58.1 / 23.4 cm | 7.2 cm | 0.696 |
| standing still / under the camera | 84.9 cm | 112.6 cm | 58.3 cm | | 22.2 cm | |

The head path with `gray/score.py` (which now reads steerv1 runs; `--history` gives a head model fewer frames, `--data` reads
the inputs from another machine's data folder). 3,000 held-out moments with a map, 8 draws, 4 steps, noise 0.5 unless said.
One training run each. steerv1 is given one frame; head-v5 was trained with 1 to 30 frames of history.

| | head-v5, 2 s given | head-v5, 1 frame given | steerv1, 1 frame given | steerv1, 20 steps, full noise | Recorded |
|---|---:|---:|---:|---:|---:|
| Goes through something, moments that go | 17.5 % | 18.3 % | 19.0 % | 40.2 % | 7.3 % |
| ... within the first 2 s | 3.1 % | 3.0 % | 3.3 % | 11.8 % | 2.9 % |
| Touches a wall, moments that go | 8.9 % | 8.7 % | 8.8 % | 15.7 % | 0 % |
| Gets 1 m or further, moments that go | 84.1 % | 83.2 % | 81.1 % | 86.2 % | 100 % |
| Goes when the sentence mentions walking | 82.0 % | 81.4 % | 79.6 % | 84.3 % | 92.0 % |
| Goes when it does not | 7.8 % | 6.9 % | 5.7 % | 12.5 % | 15.9 % |
| Named object (58 moments): ends within 1 m | 61.0 % | 61.0 % | 60.1 % | 56.7 % | |
| ... at least one of 8 draws | 67.2 % | 72.4 % | 74.1 % | 87.9 % | |
| ... with another moment's sentence | 21.6 % | 22.8 % | 14.0 % | 19.0 % | |
| ... median distance at the end | 0.68 m | 0.87 m | 0.84 m | 0.86 m | |
| One draw from the recorded path, moments that go | 59.4 cm | 64.7 cm | 63.9 cm | 79.7 cm | |
| ... best of 8 draws | 50.2 cm | 54.8 cm | 52.9 cm | 44.4 cm | |

- **From one frame the unified model's head path is level with head-v5's.** Collisions 19.0 against 18.3 %, named object 60 against
  61 %, path distance 63.9 against 64.7 cm; it goes a little less often (81.1 against 83.2 %). None of the differences is beyond
  what one training run and 58 named-object moments can show. Training the body in the same network did not cost the head path.
- **The 2 s of history are worth about 5 cm** of path distance and 0.2 m at the named object for head-v5 (64.7 -> 59.4 cm, 0.87 ->
  0.68 m), and almost nothing on collisions. steerv1 from more seen frames is not scored this way yet (`--seen`).
- **Sampling matters as for the head models**: at 20 steps and full noise the collisions double (40.2 %), while the best of 8 draws
  gets nearer the recorded path (44.4 cm). The planner setting stays 4 steps, noise 0.5.
- **The body** is so far only measured by the training's own numbers: with all frames seen the pelvis is 7.2 cm from the recorded
  one (under the camera: 22.2 cm). Along a generated head path the pelvis error (58.1 cm from one frame) is mostly the head
  path's own error (62.2 cm). A comparison with motion-v1 on its measures is not done.
- The workstation's first try ran at 2.5 s per step: the image grids had been written to the hard disks of its filesystem (two
  SSDs and two hard disks in one btrfs, data goes to the disk with the most free space). After the hard disks were limited to
  1 TB each in the filesystem and the data rewritten, it sits on the SSDs (0.28 ms per random read against 10 ms).

### steerv1: the body against motion-v1, 30 seen frames, the three tasks, and Replica (8 Dec 2026, workstation)

Question (owner): score steerv1's body against motion-v1 and steerv1 from 30 seen frames; the three tasks (reconstruction,
generation, forecasting) in a table with the UniEgoMotion retrained on our mix and EgoPriMo's numbers; open loop in Replica from
one given frame, replanning every 1, 2, 3, 4 s and at every frame. All on the workstation with the final checkpoint (step 80,000).
One training run, one draw per sample unless said.

**The body against motion-v1** (`gray/steer_body.py`, `gray/chain.py`; the 755 held-out moments `chain.py` picks; steerv1 is given
every frame's camera pose and image and no past body, N = 75):

| | Pelvis | Pelvis yaw | Pose latent | Head joint to camera | Toes slide |
|---|---:|---:|---:|---:|---:|
| motion-v1, with the 2 s of body before (4 steps, noise 0.3) | 4.7 cm | 7.3° | 0.47 | 13.0 cm | 30.1 cm/s |
| motion-v1, without a past body | 6.0 cm | 10.1° | 0.57 | 12.9 cm | 30.9 cm/s |
| steerv1, all frames seen (4 steps, noise 0.3) | 6.5 cm | 12.5° | 0.61 | 13.1 cm | 32.5 cm/s |
| steerv1, all frames seen (20 steps, full noise) | 7.1 cm | 13.3° | 0.70 | 13.3 cm | 35.7 cm/s |
| Recorded | | | | 13.5 to 13.7 cm | 25.5 to 26.0 cm/s |

- Like for like (no past body, which is the robot's case) steerv1's body is a little behind motion-v1: pelvis 6.5 against 6.0 cm,
  yaw 12.5 against 10.1°, feet slide 32.5 against 30.9 cm/s. The 4.7 cm of motion-v1 needs the body of the 2 s before.
- steerv1 with 30 frames seen, the other 3 s generated (planner setting): pelvis 18.4 cm, head joint 12.2 cm, slide 31.5 cm/s.
  From one frame: pelvis 46.8 cm (mostly the head path's error), head joint 11.7 cm, slide 29.1 cm/s; the chain head-v5 then
  motion-v1 along a generated path: head joint 12.7 cm, slide 29.1 cm/s. The generated bodies sit on their head path as well
  as recorded ones do.

**The head path from 30 seen frames** (`gray.score --seen 30`; 3,000 held-out moments, 8 draws, planner setting). steerv1 is given
the first 2 s of the window and generates the last 3 s. This is not head-v5's test (2 s before now, then 5 s), so the numbers are
set against what the recorded paths do over the same 3 s, not against head-v5:

| Moments that go | steerv1, 30 frames seen | Recorded, same 3 s |
|---|---:|---:|
| Goes through something | 8.6 % | 5.0 % |
| Touches a wall | 2.9 % | 0 % |
| Gets 1 m or further | 60.2 % | 67.7 % |
| Goes when the sentence mentions walking | 59.1 % | 63.7 % |
| From the recorded path, one draw (standing still: 75.1 cm) | 33.5 cm | |
| ... best of 8 draws | 25.8 cm | |

Named object (30 moments left): ends within 1 m in 60.0 %, with another sentence 25.4 %, median 0.86 m. With 2 s seen the path
is half as far from the recorded one as from one frame (33.5 against 63.9 cm, over 3 s against 5 s) and goes through things
1.7 times as often as people over the same stretch (from one frame over 5 s: 2.6 times).

**The three tasks in UniEgoMotion's protocol** (`gray/steer_as_uem.py`, UniEgoMotion's `eval/compute_3d_metrics.py` unchanged; 22
joints, joint error / after aligning the pose, cm). The held-out Nymeria clips of the retrained UniEgoMotion's scoring (8 s at 10
frames per second). steerv1 needs a sentence and makes 5 s: of the 4,909 clips, 3,663 are scored (1,181 have no narration
sentence begun before the clip, 46 are not on the workstation, 19 are too short or lack the image grid; none is from a recording
steerv1 trained on). The sentence is the last one begun before the clip starts. Generation: one frame seen. Forecasting: 30 frames
(2 s) seen. Reconstruction: all frames seen, two windows of 5 s (0 to 5 s, 3 to 8 s) joined for the whole clip. The other models'
numbers are theirs on the same 3,663 clips.

| | steerv1, 4 steps, reduced noise | steerv1, 20 steps, full noise | UniEgoMotion retrained (`uem-mix-v1`) | Chain trained on Ego-Exo4D (`ee-v2`) |
|---|---:|---:|---:|---:|
| Reconstruction, whole clip (8 s) | 13.1 / 6.9 | 13.8 / 7.4 | 18.9 / 7.9 | 19.8 / 10.3 |
| Reconstruction, 0 to 4 s | 12.6 / 6.9 | 13.3 / 7.4 | 15.9 / 7.9 | 19.5 / 10.2 |
| Generation, 0 to 2 s | 22.8 / 8.0 | 26.5 / 8.8 | 58.0 / 10.9 | 37.3 / 10.7 |
| Generation, 0 to 4 s | 32.4 / 8.2 | 38.7 / 9.0 | 75.5 / 10.9 | 53.7 / 10.8 |
| Forecasting, 2 to 4 s | 19.8 / 7.8 | 23.3 / 8.5 | 39.3 / 10.6 | 35.5 / 10.7 |

The EgoPriMo paper (arXiv 2606.08495, Nymeria, its own split and 8 s protocol): reconstruction 17.60 / 7.54, generation 47.7 /
11.3, forecasting 45.6 / 11.1; its retrained UniEgoMotion 38.9 / 11.1, 116.8 / 12.7, 88.8 / 12.4. Ours over the full 4,909 clips
for `uem-mix-v1`: 18.6 / 7.9, 104.9 / 10.9 (8 s), 71.3 / 10.7 (2 to 8 s).

- steerv1 is ahead of the retrained UniEgoMotion in every row and window that both have: generation over 0 to 2 s 22.8 against 58.0
  cm, forecasting 19.8 against 39.3, reconstruction 13.1 against 18.9; also after aligning the pose (6.9 to 8.2 against 7.9 to 10.9).
- Reconstruction over the whole clip (13.1 / 6.9) is below EgoPriMo's paper row (17.60 / 7.54), on other clips and a protocol
  that is only partly known.
- **Generation and forecasting cannot be put next to the paper's 8 s rows**: steerv1 makes 5 s. Its 0 to 4 s generation (32.4) is
  below the paper's 8 s number (47.7), but the error grows with the horizon (22.8 at 2 s, 32.4 at 4 s), so this says nothing yet.
- Not like for like in other ways: steerv1 has the sentence, UniEgoMotion has no text; steerv1's clips are the 75 % with a
  sentence; the reduced-noise setting moves less and this error rewards that (how far each model travels on these clips is not
  measured); the truth bodies are our approximate SMPL-X conversion; one draw per clip, one seed.

**Open loop in Replica** (`replica/blind_steer.py`, `replica/blind_score.py`; the 216 starts and the rule of 2 Dec: pelvis 10 cm
or deeper in something for 0.3 s while moving). steerv1 at the planner setting, every plan from one frame only (the view at that
moment and the sentence), no step refused. One look: one 5 s plan, body from the same draw. Looking again every k seconds: the
first k seconds of each plan are walked, then the view is drawn and a new plan made, 8 s; every frame: only the first frame of
each plan is walked (15 plans per second). The body there is reconstructed along the walked head path.

| Of 216 starts | First 5 s: into something | of them not shown by the first view | walked | 8 s: into something | walked | Within 1 m of the object, in 5 s / in 8 s |
|---|---:|---:|---:|---:|---:|---:|
| steerv1, one look | 42 | 18 | 2.29 m | | | 11 / |
| steerv1, looks again every 4 s | 39 | 15 | 2.31 m | 66 | 3.59 m | 11 / 51 |
| ... every 3 s | 33 | 11 | 2.35 m | 61 | 3.66 m | 14 / 54 |
| ... every 2 s | 26 | 9 | 2.37 m | 56 | 3.72 m | 13 / 54 |
| ... every 1 s | 25 | 7 | 2.34 m | 44 | 3.67 m | 13 / 45 |
| ... every frame | 54 | 15 | 2.12 m | 88 | 3.33 m | 4 / 36 |
| head-v5 then motion-v1, one look | 36 | 20 | 2.27 m | | | 6 / |
| head-v5 then motion-v1, every 1 s, with its 2 s of history | 18 | 8 | 2.47 m | 31 | 3.94 m | 13 / 41 |
| EgoPriMo reimplementation, one look, 8 s | 95 | 39 | 2.59 m | 131 | 4.00 m | 12 / 27 |
| UniEgoMotion as released, one look, 8 s | 6 | 4 | 0.79 m | 14 | 1.18 m | 0 / 0 |

The EgoPriMo paper has no number for this test.

- **Looking again more often helps down to 1 s**: into something over 8 s in 66, 61, 56, 44 of 216 for 4, 3, 2, 1 s.
- **A new plan at every frame is the worst setting** (88, and 53 of them at places the first view showed): each plan is a fresh
  draw from one frame, only its first 1/15 s is walked, so nothing holds the direction from one frame to the next. It also walks
  less far and comes near the object least often. Streaming needs the plan to carry over (seen frames or the last plan as the
  start of the next), which this test did not give it.
- With one look steerv1 is level with the head-v5 chain (42 against 36 of 216; 2.29 against 2.27 m). Looking again every second
  it is behind (44 against 31 over 8 s), where head-v5 is given the 2 s it just walked and steerv1 one frame.
- It comes within 1 m of the named object at some time in 8 s in 45 to 54 starts (head-v5 chain 41, EgoPriMo 27).
- Limits: one draw per start, rendered views, each plan from a single frame by the owner's choice, a reimplemented EgoPriMo.
  The differences between neighbouring settings (56 against 61) are within what one draw can show.

### steerv1: 8 s by chaining two windows, and Replica with the frames just walked as seen frames (8 Dec 2026, workstation)

Question (owner): the streaming test with carried-over frames, and generation and forecasting over 8 s by chaining, to set next to
the 8 s rows of the retrained UniEgoMotion (which makes 8 s clips: 80 frames at 10 per second) and the EgoPriMo paper.

**8 s by chaining** (`gray/steer_as_uem.py write --chain`, `local/steer_chain.sh`; the same 3,663 clips, planner sampling, one
draw). Window 1 makes frames 0 to 74 (0 to 5 s) from the seen frames of the task (1 generation, 30 forecasting). Window 2 starts
at frame 45 (3 s): its 30 seen frames are the head poses window 1 generated for 3 to 5 s, and it adds 5 to 8 s. Caveats: no
camera picture exists after the last given frame, so window 2's seen frames carry the last real picture again and its grid is
that picture's, which the model was not trained for (it always had the true picture of each seen frame); window 2's body does
not know window 1's body, so the body can jump at 5 s.

| Joint error / aligned, cm | steerv1, chained | UniEgoMotion retrained (`uem-mix-v1`) | Chain trained on Ego-Exo4D (`ee-v2`) | EgoPriMo in its paper |
|---|---:|---:|---:|---:|
| Generation, 4 to 8 s | 70.8 / 8.5 | 139.3 / 11.0 | 102.9 / 11.0 | |
| Generation, whole clip (8 s) | 50.6 / 8.3 | 106.0 / 11.0 | 77.2 / 10.9 | 47.7 / 11.3 |
| Forecasting, 2 to 8 s | 41.5 / 8.2 | 72.7 / 10.8 | 65.6 / 10.9 | 45.6 / 11.1 |
| Forecasting, whole clip (8 s) | 33.7 / 7.9 | 58.3 / 10.3 | 53.1 / 10.7 | |

(The paper's retrained UniEgoMotion: generation 116.8 / 12.7, forecasting 88.8 / 12.4, reconstruction 38.9 / 11.1; EgoPriMo
reconstruction 17.60 / 7.54. The rows up to 4 s are unchanged: 22.9, 32.4, 19.8.)

- Over 8 s steerv1 has half the joint error of the retrained UniEgoMotion on the same clips (50.6 against 106.0, 41.5 against 72.7).
- It is level with EgoPriMo's paper numbers (50.6 against 47.7 generation, 41.5 against 45.6 forecasting; aligned 8.3 against
  11.3), on other clips and a protocol only partly known. Not a ranking.
- The same limits as before: steerv1 has the sentence; only the 75 % of clips with one; the error rewards moving less and travel
  is not measured; approximate truth bodies; one draw, one seed.
- A wrong table was printed first: UniEgoMotion's metric script skips when its result file exists, and the folder held the files
  of a 128-clip test (26.5 and 25.6, reported to the owner as a 128-clip test, then mistaken for the full result for a moment).
  `steer_chain.sh` now deletes them first.

**Replica, each plan given the frames just walked** (`replica/blind_steer.py --seen k`; 216 starts, rule of 2 Dec, no step
refused, one draw). The last k walked frames, with the views drawn along them, are the plan's seen frames; before k frames are
walked it gets the ones there are.

| Of 216 starts | First 5 s: into something | walked | 8 s: into something | walked | Within 1 m of the object, 5 s / 8 s |
|---|---:|---:|---:|---:|---:|
| Every 1 s, from one frame (above) | 25 | 2.34 m | 44 | 3.67 m | 13 / 45 |
| Every 1 s, 2 s seen | 20 | 2.31 m | 33 | 3.46 m | 13 / 44 |
| Every 1 s, 4 s seen | 18 | 2.31 m | 30 | 3.28 m | 15 / 49 |
| Every frame, from one frame (above) | 54 | 2.12 m | 88 | 3.33 m | 4 / 36 |
| Every frame, 5 frames seen | 140 | 4.18 m | 182 | 6.71 m | 13 / 25 |
| Every frame, 1 s seen | 208 | 8.82 m | 216 | 14.12 m | 28 / 34 |
| Every frame, 2 s seen | 213 | 10.87 m | 216 | 18.22 m | 36 / 51 |
| head-v5 then motion-v1, every 1 s, with its 2 s | 18 | 2.47 m | 31 | 3.94 m | 13 / 41 |

- Every second with the walked frames seen closes the gap to the old chain: 33 (2 s seen) and 30 (4 s seen) against 31; from
  one frame it was 44. 33 against 30 is within one draw.
- A new plan at every frame fails: the walked speed climbs from plan to plan (2 to 3 m/s with 2 s seen on a 2-start check) and
  every start ends in something. More seen frames make it worse. Not diagnosed. First check: on recorded data, whether the first
  generated frame after the seen frames is a longer step than the seen ones (a small bias would compound, since each plan sees
  the last one's first step as history).
- For the robot loop: plan once a second with the last 2 to 4 s as seen frames.

**Viper** (8 Dec, asked by the owner): final checkpoint copied to `/ptmp/enazaren/gray/runs/steerv1/last.pt` (checksum equal to the
workstation's; step 32,000 kept as `step-32000.pt`); `runs/steerv1-test` and `grids-moments` deleted; every other run moved to
`/ptmp/enazaren/gray/archive/runs/` (old job scripts need that path). Baselines outside `gray/runs` and workstation runs not moved.

### steerv1-fixed: steerv1 without shifted window starts (9 Dec 2026, trained on Viper, scored on the workstation)

`steerv1-fixed` is steerv1 trained with `--fixed-starts`: every window starts at its moment's frame, not -5 to +15 frames
around it. It is the control for `steerv1-vjepa`, whose precomputed clips allow no shifted starts. 80,000 steps as steerv1.

Training's own held-out report (windows at unshifted starts): head path from 1 seen frame 59.5 cm (steerv1 62.2), from 30
frames 35.6 (36.8), pelvis with all frames seen 7.2 (7.2).

UniEgoMotion's protocol, 3,663 held-out clips, 8 s by chaining, 4 steps, noise 0.5 / 0.3, one draw per clip
(`local/steer_fixed_tests.sh`; joint error / after alignment, cm):

| | steerv1 | steerv1-fixed | EgoPriMo paper |
|---|---|---|---|
| reconstruction, whole clip | 13.1 / 6.9 | 13.2 / 6.9 | 17.60 / 7.54 |
| generation, 0 to 4 s | 32.4 / 8.2 | 34.4 / 8.2 | |
| generation, 4 to 8 s | 70.8 / 8.5 | 75.9 / 8.6 | |
| generation, whole clip | 50.6 / 8.3 | 54.1 / 8.4 | 47.7 / 11.3 |
| forecasting, 2 to 8 s | 41.5 / 8.2 | 43.1 / 8.3 | 45.6 / 11.1 |
| forecasting, whole clip | 33.7 / 7.9 | 34.9 / 7.9 | |

Replica, 216 starts, rule of 2 Dec (goes into something / pelvis within 1 m of the named object / metres walked):

| | steerv1 | steerv1-fixed |
|---|---|---|
| one look, 5 s | 42 / 11 / 2.29 | 52 / 15 / 2.62 |
| a new plan every 1 s, from one frame | 44 / 45 / 3.67 | 41 / 38 / 3.91 |
| every 1 s, 2 s seen | 33 / 44 / 3.46 | 42 / 36 / 3.84 |
| every 1 s, 4 s seen | 30 / 49 / 3.28 | 33 / 37 / 3.53 |

Shifted starts are a small gain: generation 3.5 cm, forecasting 1.6 cm, and in Replica fewer starts into something in three
of four settings and more that reach the object. Not measured: how far these numbers move between draws. The table of
`steer_as_uem.py --others` fails on another steer run's folder (clip order); each run's table was printed on its own.

`steerv1-fixed` is archived (user, 9 Dec): shifted starts are a small training detail, not followed further.

### steerv1 on its training data (9 Dec 2026, workstation, `gray/steer_fit.py`)

The report of training on 1,024 training moments and on the 1,024 held-out ones, scored alike (window at the sentence
start, one sample per moment, 20 steps from full noise, same seed; `runs/steerv1/fit.json`):

| | training moments | held-out moments |
|---|---|---|
| head path from 1 seen frame | 59.3 cm | 62.2 cm |
| the same, moments that go 1 m or further | 75.2 cm | 77.8 cm |
| head path from 30 seen frames | 33.7 cm | 36.8 cm |
| pelvis along the generated path, from 1 / 30 frames | 56.1 / 22.0 cm | 58.1 / 23.4 cm |
| all frames seen: pelvis | 6.9 cm | 7.2 cm |
| all frames seen: pose latent (in standard deviations) | 0.700 | 0.696 |
| loss, 30 frames seen: head / body | 0.074 / 0.060 | 0.094 / 0.045 |

The model does not know its training data better than new homes: 3 cm of 60 on the head path, nothing on the body. It has
not memorised; the error is that of one drawn sample against one recorded future, on both sets. (The body loss differs the
other way; the two sets are different moments, and one draw of noise levels each.)

### steerv2, a first test: the expected class token as one more output (9 Dec 2026, workstation, `gray/steer2.py`)

Not an agreed design; a test that the trunk can carry it. steerv1 plus one output per frame: the DINOv3 class token the
camera should show there (384 numbers, standardized) and a log variance for each. Trained in the body steps, where the head
path is clean on every frame, with the Gaussian likelihood of the real class token on the unseen frames; read in one pass
(head path clean, body at pure noise). 27.5 M parameters. `Steer.forward` was split into `hidden` and the two outputs for this.

Fit on 64 training moments, 4,000 steps of batch 64 (6 min), scored on the same 64 (`runs/steer2-tiny64/log.json`):

| | step 1,000 | step 4,000 | steerv1, all data |
|---|---|---|---|
| head path from 1 / 30 seen frames | 12.9 / 11.5 cm | 4.8 / 5.8 cm | 59.3 / 33.7 cm |
| all frames seen: pelvis, pose latent | 9.2 cm, 0.197 | 8.2 cm, 0.114 | 6.9 cm, 0.700 |
| expectation error from 1 / 30 frames (average view 1.0; repeating the last seen view 1.11 / 1.00) | 0.221 / 0.177 | 0.058 / 0.034 | |
| cosine with the real class token | 0.918 / 0.936 | 0.979 / 0.988 | |

It fits: head path, pose and expectation go to near zero on 64 moments with all three losses at once. Two things to look at:
the pelvis stays at 8 cm (no better than on all data, while the pose latent is memorised), and the expectation is too sure
(error 1.3 to 1.4 times its stated variance). Open: the architecture (see STATUS), the weight of the new loss, whether it
generalises (compare-v2 is the earlier measure), the test with the full data.

### steerv1: is the head path error ambiguity or a poor fit? (9 Dec 2026, workstation, `gray/steer_draws.py`)

8 draws per moment, 1,024 training and 1,024 held-out moments, head path error seen from above over the unseen frames, cm
(`runs/steerv1/draws.json`; those that go 1 m or further are about 25 % higher throughout):

| | training, 1 frame | held out, 1 frame | training, 30 frames | held out, 30 frames |
|---|---|---|---|---|
| one draw | 60.4 | 63.2 | 33.8 | 36.2 |
| best of 8 | 33.5 | 34.6 | 18.0 | 19.6 |
| the mean path of the 8 | 48.0 | 50.7 | 26.3 | 28.7 |
| between two draws of a moment | 54.3 | 56.0 | 31.6 | 32.6 |
| staying in place | 83.0 | 84.9 | 56.7 | 58.3 |

Most of the error is ambiguity: two draws of the same moment are 54 cm apart, nearly as far as a draw is from the recorded
path (60), and the best of 8 is at 55 % of one draw. A model whose draws are spread exactly like the real futures would have
the two equal; the recorded path is about 10 % further out than another draw, on training moments as on held-out ones. That
remainder is what a better fit could at most remove. Not tested: more draws, a larger model.

### steerv2: design agreed, the view generated with the body (9 Dec 2026, `gray/steer2.py`)

Agreed with the user, replacing the regression test above (the docstring of `gray/steer2.py` has the full statement):

- A frame token holds head pose, body and **view** (DINOv3 class token, 384, standardized), each with a noise level. A seen
  frame has head pose and view clean; its body is noised like every frame's (never given as known, as steerv1). Pure noise
  stands for "no view", so steerv1's image input and "no image" token are gone.
- Head step: steerv1's. Second step: head path clean; body noised on all frames (a level per frame), the view of an unseen
  frame noised at its frame's body level (tied); loss on the body of all frames and the views of the unseen ones, weight 1.0.
- Sampling: head path, then body and views together. One pass from pure noise gives the average view to expect.
- No stated uncertainty (user): a view that is hard to foresee, such as round a corner, is where new information arrives
  and a new plan is wanted, so it must not be discounted.
- Tests planned: (1) does the view help as a training signal (head path, the protocol, Replica against steerv1); (2) a new
  plan when the mismatch between expected and real view passes a threshold, against the fixed-clock numbers (44 / 33 / 30).

Fit on 64 training moments, 4,000 steps, scored on the same (27.7 M parameters, `runs/steer2-tiny64/log.json`): head path from
1 / 30 frames 3.5 / 3.9 cm, pelvis with all frames seen 3.8 cm, pose latent 0.078. Views on the unseen frames (error per
number, average view 1.0, repeating the last seen view 1.11 / 1.00): sampled with the body 0.087 / 0.073, one pass from pure
noise 0.299 / 0.256 (cosine 0.89 / 0.91), the same along the recorded and the generated head path. It fits. The one-pass view
is three times further off than the sampled one even on memorised moments; which of the two the mismatch should use is open.

### The body handed over between windows (9 Dec 2026, `gray.steer.sample(known_body=...)`, `replica/blind_steer.py --handover`)

The user's point: training noises the body with a level per frame, so clean body frames among noisy ones are nothing new, and
a window can keep the body of the window before on the frames they share. `sample` now takes a known body and the frames to
keep (level 1 there). In Replica the body of a walk is made after it, in two windows joined at 5 s; with `--handover` the
second keeps the first's body on their shared 2 s. 216 starts, every 1 s with 4 s seen, the same head tracks; joint movement
from frame to frame at 30 per second, mean over joints:

| | without | with | ordinary frames |
|---|---|---|---|
| step across the join | 3.40 cm | 2.74 cm | 1.42 cm (median) |
| change of step at the join | 1.39 cm | 0.82 cm | 0.25 cm (median), 1.8 to 1.9 (99th percentile) |
| starts whose join is the roughest moment of the clip | 25 | 7 | |

Better, not seamless; why the first generated frame still steps twice as far is not found (4 sampling steps; more are untried).
By the body's pelvis 29 of 216 go into something (30 without), 48 come within 1 m of the object (49). The videos on the page
use the handed-over body. Not done: the same in `steer_as_uem.py --chain`, and per plan in the loop.

### steerv2 trained: the head path is unchanged, the views are barely foreseen (9 Dec 2026, `runs/steerv2`, `gray/steer2_views.py`)

80,000 steps on the workstation in 4 h 05 min (batch 128, as steerv1; 27.7 M parameters). The 1,024 held-out moments of steerv1's
report, one sample each, 20 steps:

| held out | steerv1 | steerv2 |
|---|---|---|
| head path from 1 frame | 62.2 cm | 61.6 cm |
| head path from 30 frames | 36.8 cm | 37.2 cm |
| pelvis, all frames seen | 7.2 cm | 7.5 cm |
| pose latent, all frames seen | 0.696 | 0.730 |

As a training signal the view does nothing for the head path and costs the body a little.

The views of the unseen frames along the recorded head path, squared error per number (always saying the average view: 1.0),
by how far the frame is after the last seen one (`views.json`; training moments give the same within 0.03 to 0.1):

| held out, 1 frame seen | 0 to 1 s | 1 to 2 s | 2 to 3 s | 3 to 5 s |
|---|---|---|---|---|
| one pass from pure noise (the average view to expect) | 0.67 | 0.89 | 0.96 | 1.01 |
| sampled with the body, 20 steps | 0.70 | 1.05 | 1.18 | 1.26 |
| repeating the last seen view | 0.57 | 1.02 | 1.24 | 1.38 |

With 30 frames seen: one pass 0.72 / 0.92 / 0.95, sampled 0.67 / 1.01 / 1.14, repeating 0.57 / 1.02 / 1.22. So within the
next second the model's view is worse than repeating the last seen one, and beyond 2 s it knows hardly more than the average
view. Training and held-out moments are alike, so this is not memorising; the 64-moment test showed the model can produce
views it has memorised (0.09). Open: whether a class token a second ahead can be foreseen at all from one view and a head
path, or whether this model fails to learn it (it does not even learn to copy the last seen view for the next frames).

steerv2 scored as steerv1 was (planner sampling: 4 steps, starting noise 0.5 / 0.3). UniEgoMotion's protocol, 8 s by
chaining, 3,663 clips, MPJPE / after alignment in cm, steerv1 → steerv2: reconstruction 13.1 / 6.9 → 13.2 / 6.9; generation,
whole clip 50.6 / 8.3 → 51.9 / 8.6 (0 to 4 s 32.4 → 33.3, 4 to 8 s 70.8 → 72.6); forecasting 2 to 8 s 41.5 / 8.2 → 42.6 / 8.5,
whole clip 33.7 → 34.6. Replica, 216 starts (goes into something / comes within 1 m of the object / metres travelled):

| | steerv1 | steerv2 |
|---|---|---|
| one look, 5 s | 42 / 11 / 2.29 | 58 / 27 / 2.87 |
| every 1 s | 44 / 45 / 3.67 | 53 / 55 / 4.05 |
| every 1 s, 2 s seen | 33 / 44 / 3.46 | 35 / 55 / 4.01 |
| every 1 s, 4 s seen | 30 / 49 / 3.28 | 36 / 44 / 3.64 |

On recordings steerv2 is 1 cm behind throughout. In Replica it walks 10 to 25 % further, and with that both goes into more
and reaches the object more often; one seed each, so differences of ten starts are within what steerv1-fixed showed for a
retraining. No sign that the view helps as a training signal.

### Why steerv2 did not foresee the view: the pure-noise case was hardly trained (9 Dec 2026, `runs/steerv2-expect`, `steer2.py --expect`)

The user's question: the comparator could do this (`compare-v2`, 22 Nov: 0.53 over 5 s against copying 1.07). Checks on the
1,024 held-out moments, 1 frame seen:

- Neighbouring frames nearly give the view: the mean of the two neighbours' class tokens is 0.10 off, the frame before 0.16.
- steerv2 does not use them: a frame at pure noise with every other unseen view given clean scores 0.50 (others at pure noise 0.91).
- `FrameLevels` draws levels near 0 and 1 eight times as often as middle ones and weights by the inverse, so a frame at
  pure noise has a loss weight of 0.12 against 1.9 in the middle; 5 % of samples have all frames near pure noise.

Test: `--expect 0.5`, half of the second steps with body and unseen views at pure noise and weight 1 (the one-pass read,
trained as such). 20,000 steps, otherwise as steerv2. One pass along the recorded head path, held out, 1 / 30 frames seen:
0.61 / 0.54 (steerv2 after 80,000 steps: 0.91 / 0.86). By distance ahead, 1 frame seen (`views.json`):

| held out | 0 to 1 s | 1 to 2 s | 2 to 3 s | 3 to 5 s |
|---|---|---|---|---|
| one pass | 0.45 | 0.59 | 0.65 | 0.69 |
| sampled with the body, 20 steps | 0.63 | 0.84 | 0.92 | 0.99 |
| repeating the last seen view | 0.57 | 1.02 | 1.24 | 1.38 |

Training moments: one pass 0.40 / 0.53 / 0.57 / 0.61, so a gap opens. The cause was the objective, not the class token. The
sampled view is still worse than repeating in the first second. At 20,000 steps head path and body are behind (68.5 / 42.1 cm,
pelvis 8.5 cm; steerv2 at step 20,000: 70.4 / 43.7, 10.8), as expected this early. Not tested: the full 80,000 steps, other
shares, all moments as `compare-v2` had.

### steerv2 with the one-pass view trained (`runs/steerv2-expect80`), and a new plan on a mismatch (10 Dec 2026, `replica/blind_steer.py --mismatch`)

80,000 steps with `--expect 0.5`. Held out (1,024 moments), steerv1 / first steerv2 / this: head path from 1 frame 62.2 / 61.6 /
60.0 cm, from 30 frames 36.8 / 37.2 / 35.1 cm; pelvis 7.2 / 7.5 / 7.6 cm; pose latent 0.696 / 0.730 / 0.688. One-pass view
along the recorded head path 0.61 / 0.53 (1 / 30 frames seen), unchanged from step 30,000 on; along the generated head path
0.80 / 0.70. By distance ahead, 1 frame seen, held out: 0.42 / 0.58 / 0.65 / 0.70 (training moments 0.33 / 0.42 / 0.43 / 0.45:
it memorises, as `compare-v1` did on these moments). Protocol, 8 s by chaining: reconstruction 13.4 / 6.9, generation whole
clip 51.4 / 8.7, forecasting 2 to 8 s 42.4 / 8.6 (steerv1 13.1 / 6.9, 50.6 / 8.3, 41.5 / 8.2). Replica on a fixed clock:
one look 56 go into something / 20 within 1 m of the object; every 1 s 47 / 53; every 1 s with 2 s seen 36 / 57; with 4 s seen 38 / 43.

The mismatch test. Every plan is given the last 2 s as seen frames and comes with the view expected at each of its frames
(one pass along the generated path). The real view is compared at every walked frame (squared error per number,
standardized); a new plan when it passes the threshold, not before 5 frames of a plan, at the latest after 3 s. Thresholds:
the 50, 70, 80, 90, 95 % points of the mismatches recorded without acting on them (mean 0.38 in a plan's first 5 frames, 0.54
up to 1 s, 0.76 up to 2 s, 0.97 after). 216 starts, 8 s:

| new plan | plans per walk | goes into something | within 1 m of the object |
|---|---|---|---|
| clock, every 1 s | 8 | 36 | 57 |
| clock, every 2 s | 4 | 40 | 53 |
| clock, every 3 s | 3 | 60 (62 in a second run) | 51 |
| mismatch above 0.57 | 8.2 (3 to 24) | 33 | 60 |
| mismatch above 0.78 | 5.8 | 37 | 53 |
| mismatch above 0.95 | 4.7 | 42 | 50 |
| mismatch above 1.31 | 3.8 | 48 | 52 |
| mismatch above 1.71 | 3.4 | 55 | 51 |

At the same number of plans the mismatch does no better than the clock: 33 against 36 at eight plans (the same setting run
twice differed by 2), 48 against 40 at four. More plans help, whenever they are made. Not tested: a threshold relative to
how far into the plan the frame is (the raw mismatch grows with it, so the trigger is partly a clock), the image grid in
place of the class token, a predictor trained on all moments, other least and longest plan lengths, other seeds.

## The baselines in Replica with forecasting (10 Dec)

To give EgoPriMo and UniEgoMotion the views on the way, as our model gets them, both now run in a loop in Replica
(`replica/blind_egoprimo_fore.py`, `replica/blind_uem_fore.py`): the first clip is generation from the first view (and the
sentence, for EgoPriMo); then every 2 s or 1 s a forecast, which is shown the last seconds walked (images rendered from
the camera, and the camera path) and continues from there. Neither model generates a camera path, so the camera rides on
the head joint and turns with the hips. A forecast is not told the body before: its body is shifted on the floor so that
its head joint at the last shown frame meets the old one. UniEgoMotion's forecasting takes exactly 2 s (20 frames at
10 per second); EgoPriMo's takes 20 to 60 % of its 8 s, so 2 s and 4 s were run. Its camera path input was checked
against the dataset's own for one sample (difference 0.0000).

216 starts, 8 s, one draw per start. EgoPriMo is our reimplementation; the paper has no number for this test (its own:
reconstruction 17.60 / 7.54, generation 47.7 / 11.3, forecasting 45.6 / 11.1).

| | first 5 s: into something | walked | 8 s: into something | walked | within 1 m of the object, 5 s / 8 s |
|---|---|---|---|---|---|
| EgoPriMo, generation (one look) | 95 | 2.59 m | 131 | 4.00 m | 12 / 27 |
| EgoPriMo, forecast every 2 s, shown 2 s | 84 | 2.64 m | 128 | 4.22 m | 11 / 24 |
| EgoPriMo, forecast every 2 s, shown up to 4 s | 83 | 2.64 m | 120 | 4.17 m | 10 / 23 |
| EgoPriMo, forecast every 1 s, shown 2 s | 80 | 2.76 m | 120 | 4.50 m | 9 / 27 |
| EgoPriMo, forecast every 1 s, shown up to 4 s | 85 | 2.74 m | 127 | 4.47 m | 12 / 30 |
| UniEgoMotion, generation (one look) | 6 | 0.79 m | 14 | 1.18 m | 0 / 0 |
| UniEgoMotion, forecast every 2 s | 8 | 0.97 m | 13 | 1.50 m | 0 / 0 |
| UniEgoMotion, forecast every 1 s | 10 | 1.07 m | 16 | 1.82 m | 0 / 0 |
| steerv1, new plan every 1 s, given the 2 s walked | 20 | 2.31 m | 33 | 3.46 m | 13 / 44 |

The views on the way hardly change either model. EgoPriMo goes into something in 120 to 128 starts against 131 (steerv1:
33); UniEgoMotion walks a little further (1.5 to 1.8 m against 1.2 m) and still never comes within 1 m of the object.
At a join the body is not continuous: the pelvis steps 8 cm (EgoPriMo; 1.7 cm between other frames) or 11 cm
(UniEgoMotion; 1 cm) and the hips turn by 13 to 14 degrees (EgoPriMo, median), and the head joint of the new body lies 11
to 14 cm off the camera path it was shown. Videos: generation and forecast every 1 s (2 s shown) for starts 88, 174, 37,
190, `docs/media/{egoprimo,uem}-{gen,fore}-<start>.mp4`. Not tested: more than one draw, turning the new body to the old
heading at a join, EgoPriMo's forecasting with the body before as input (the model has no such input).

### The EgoPriMo reimplementation on the same clips (10 Dec, `gray/egoprimo_as_uem.py`, workstation)

The reimplementation (`all-medium-v1`) written out in UniEgoMotion's result format and scored with its metric script on the
3,663 held-out Nymeria clips steerv1 and `uem-mix-v1` are scored on. One 8 s window, 50 Euler steps, all sentences that
overlap the clip, the recorded camera path anchored at frame 0. Joint error / after aligning the pose, cm:

| | EgoPriMo reimplementation | steerv1 | `uem-mix-v1` | EgoPriMo in its paper |
|---|---:|---:|---:|---:|
| Reconstruction, whole clip | 13.1 / 7.0 | 13.1 / 6.9 | 18.9 / 7.9 | 17.60 / 7.54 |
| Generation, whole clip | 61.4 / 9.2 | 50.6 / 8.3 | 106.0 / 11.0 | 47.7 / 11.3 |
| Forecasting, 2 to 8 s | 46.4 / 9.0 | 41.5 / 8.2 | 72.7 / 10.8 | 45.6 / 11.1 |
| Forecasting, whole clip | 37.3 / 8.5 | 33.7 / 7.9 | 58.3 / 10.3 | |
| Generation, 0 to 2 s | 30.5 / 9.0 | 22.9 / 8.0 | 58.0 / 10.9 | |

- These use pinhole class tokens, not the fisheye ones the model was trained on (cosine 0.79 between the two). Fisheye
  tokens can be made here for 31 of the 82 recordings (1,397 clips). On those: generation 93.3 / 9.8 fisheye against
  93.4 / 9.8 pinhole, forecasting 69.7 / 9.5 against 68.7 / 9.6, reconstruction 12.9 / 6.6 against 13.0 / 6.7
  (steerv1 76.0, 60.2, 12.6; `uem-mix-v1` 140.5, 95.0, 18.8). So the kind of feature does not matter, and the full-set
  column stands. It also means the model takes little from its picture.
- The 1,397 clips are harder than the rest (all models about 1.5 times the error); they are not a random subset.
- The earlier 73.1 for `uem-mix-v1` forecasting was an indexing mistake for clips shorter than 8 s; it is 72.7.
- Not equal: the reimplementation gets every sentence of the 8 s, steerv1 the one begun last and makes 8 s by chaining.

## What the expected view is good for: four tests (10 to 11 Dec, workstation)

Asked: how to make the view prediction better or more useful. Tried overnight, all on `steerv2-expect80` in the nine
Replica test apartments (216 starts, 8 s, one draw per start), and on a second model, `steerv2-floor`, trained for this
(80,000 steps, same settings), whose view is the mean of the lower middle 3 by 3 cells of the 7 by 7 DINOv3 grid
(`gray/floor_views.py`, `steer2.py --images`) in place of the class token: the floor ahead, not the whole picture.
Scripts: `replica/blind_steer.py` (`--trigger`, `--choose`, `--by`), `gray/steer2_error.py`, `replica/free_probe.py`,
`replica/view_tests.py`. Not done: training on the model's own mistakes (left out by the user), a depth target, and
scoring by "the object comes closer".

**1. Does the mismatch tell trouble?** Trouble: the plan being walked takes the head where a head cannot be within the
next second. For each value, how well it separates frames before trouble from the rest (0.5 is chance, 1 is perfect;
22,750 frames, 1,724 before trouble; floor model 23,040 and 1,660).

| value at a frame | class token | floor |
|---|---|---|
| frames since the plan was made (a clock) | 0.50 | |
| mismatch: real view against expected view | 0.65 | 0.70 |
| real view against the view the plan was made from (no expectation) | 0.59 | 0.61 |
| mismatch divided by its mean at that many frames into a plan | 0.68 | |
| mismatch divided by the error the model expects there | 0.63 | 0.66 |
| the expected error alone | 0.61 | 0.68 |
| free space read from the expected view minus from the real view | 0.69 | 0.72 |
| free space read from the real view alone | 0.69 | 0.75 |
| free space ahead from the map | 0.94 | 0.95 |

The mismatch is a signal, and a weak one. Dividing by the expected error makes it worse, and the expected error alone
tells trouble: where the view is hard to foresee is where a new plan is wanted, as agreed on 9 Dec. The free space read
from the real view does as well with no expectation as with one.

The expected error comes from a small head on the frozen model (`steer2_error.py`): held out, it explains 0.33 / 0.47
of the spread of the log error (1 / 30 frames seen), the distance ahead alone 0.23. Free space is a ridge regression
from the view to metres free ahead (nearest of three rays, at most 6 m), fitted on the nine other Replica scenes: on the
test apartments it is off by 0.63 m (class token) and 0.59 m (floor), a constant guess by 0.70 m; correlation with the
map 0.51 and 0.63.

**2. Is the expected view better than a simple guess?** Squared error to the real view, by frames into the plan:

| frames into the plan | expected view | the view the plan was made from |
|---|---|---|
| 1 to 5 | 0.38 | 0.20 |
| 6 to 15 | 0.54 | 0.44 |
| 16 to 30 | 0.76 | 0.78 |
| 31 to 45 | 0.97 | 1.17 |

In the first second, where every plan with a 1 s clock is checked, the expected view is the worse guess. It is ahead
only after 2 s.

**3. A new plan on a signal, against a clock with as many plans.** Plans per walk / starts that go into something /
starts within 1 m of the object. 15 frames per second.

| class token | plans | into something | within 1 m |
|---|---|---|---|
| clock, every 9 frames | 13 | 28 | 56 |
| clock, every 12 frames | 10 | 33 | 75 |
| clock, every 1 s | 8 | 36 | 57 |
| clock | 6 / 5 / 4 / 3 | 36 / 38 / 40 / 60 | 62 / 54 / 53 / 51 |
| mismatch | 8.2 / 5.8 / 4.7 / 3.8 / 3.4 | 33 / 37 / 42 / 48 / 55 | 60 / 53 / 50 / 52 / 51 |
| mismatch by frames into the plan | 11.7 / 5.9 / 4.8 | 35 / 41 / 50 | 52 / 50 / 51 |
| mismatch by expected error | 11.0 / 5.2 / 4.0 | 39 / 42 / 50 | 53 / 49 / 48 |
| free space, expected minus real | 13.2 / 6.1 / 4.2 | 27 / 40 / 43 | 56 / 52 / 51 |
| free space, real view only | 14.0 / 8.3 / 5.4 | 32 / 45 / 50 | 50 / 51 / 56 |

| floor | plans | into something | within 1 m |
|---|---|---|---|
| clock, every 9 / 12 frames | 13 / 10 | 24 / 29 | 36 / 43 |
| clock, every 1 s / every 2.7 s | 8 / 3 | 35 / 50 | 44 / 45 |
| mismatch | 9.7 / 4.2 | 27 / 39 | 45 / 43 |
| mismatch by expected error | 11.8 / 3.9 | 25 / 42 | 37 / 44 |
| free space, expected minus real | 13.9 / 4.5 | 26 / 41 | 35 / 41 |

No signal beats a clock with the same number of plans: the differences are 1 to 5 starts, either way, and the clock
itself moves by that much between neighbouring settings (within 1 m: 57, 75, 56 at 8, 10, 13 plans). More plans mean
fewer collisions, however they are timed.

**4. Choosing among eight plans by the expected view.** Eight plans drawn at each planning, the one kept whose expected
view reads as most free space.

| kept plan | class token | floor |
|---|---|---|
| the first drawn | 36 / 58 | 35 / 44 |
| most free space in its expected view | 36 / 61 | 39 / 46 |
| most free space by the map | 19 / 60 | 18 / 45 |

The room is there: the map's choice halves the collisions, and the eight plans differ by the map in about 31 % of
plannings. The expected view finds none of it: its ranking of the eight has no relation to the map's (rank correlation
0.03 to 0.04).

**The floor view.** Foreseen better than the class token (one pass along the recorded path 0.500 / 0.428, 1 / 30 frames
seen; the error head explains 0.43 / 0.50) and its mismatch tells trouble a little better (0.70), with the same
collisions at equal plans. It comes within 1 m of the object less often (44 against 57 at a 1 s clock; one look 47 / 23
against 56 / 20). Motion on recorded clips: head path 60.6 / 35.6 cm, pelvis 7.5 cm, pose latent 0.681.

One draw per start and one training per model throughout; differences under about 5 starts are not findings.

## UniEgoMotion with a sentence: agreed and prepared (14 Dec 2026, `gray/uem_text.py`, `jobs/uem_text.patch`)

First item of the supervisor's list of 14 Dec. UniEgoMotion as released reads no text, so in Replica it is never told which
object to walk to (within 1 m of it in 0 of 216 starts); that says little about the model. Agreed with the user:

- **Nymeria only**, trained from scratch, to be as comparable to steerv1 as possible. Nothing of Ego-Exo4D.
- **The sentence under way at the window's first frame**, not every sentence of the 8 s. Spans overlap now and then (in 400
  recordings 4,128 of 74,034 sentences start before the one before has ended, 160 lie inside it): of several under way, the one
  begun last. A window that starts where nothing is narrated has no sentence.
- **One training for both rows**: the sentence is hidden in 10 % of the training samples (as steerv1), and the row without
  text is the same model sampled with it hidden (`TRAIN.EVAL_NO_TEXT True`).

The change (`jobs/uem_text.patch`, on with `DATA.COND_TEXT True`, otherwise the code is unchanged): CLIP ViT-L/14 word pieces
(the ones steerv1 reads) go through `embed_text_cond`, a layer of the right size that the released model has and never uses,
and join the tokens the transformer cross-attends to (diffusion step, image features); a hidden or missing sentence is the
model's unused text mask token. No new parameter names, so released checkpoints still load. Everything else is
UniEgoMotion's: DINOv2 features, body representation, 8 s windows at 10 per second, its settings and 785,400 steps.

Data (`gray.uem_text only`, `text`): Nymeria's training recordings of `gray/nymeria_uem.py` alone in `/ptmp/enazaren/uem/nymeria-train`;
validation during training on the held-out homes. The normalisation statistics stay those of the mix, so the held-out clips
and their truth in `/ptmp/enazaren/uem/nymeria` are the ones `uem-mix-v1` was scored on. The sentences are written once per
split as one file of word pieces and a table of sentence spans per recording.

Checked on the workstation (`tests/uem_text.py`, CPU, random numbers, and the build on five recordings read back through the
patched loader): other words change the output, numbers where no word piece is do not, a hidden sentence equals no sentence
in the data and no text given at all, a model without `COND_TEXT` ignores the text, the gradient reaches the text layer; 1,500
random windows give exactly the word pieces of the sentence under way. On those five recordings 98.6 to 100 % of the windows
start in a sentence, 41 to 44 word pieces per sentence.

Also changed: `jobs/uem.sbatch` takes the code folder from `UEM_CODE` and passes `TRAIN.USE_CKPT_LR True` when it resumes (the
learning-rate reset found on 8 Dec); `jobs/uem_score.sh` has the set `nymeria-notext`.

The code on Viper differs from the released one by the changes of 2 Dec (training counted in steps, a resume state every
1,000 steps, imports not installed there, the SMPL path), now kept as `jobs/uem_viper.patch`; `jobs/uem_text.patch` is made
against that code and applies to it cleanly (released code + both patches gives the same files, and the checks pass on them).

On Viper (14 Dec, evening): the patched copy is `/ptmp/enazaren/uem/code-text`. Data (jobs 14150835, 14150836, 1.5 min each on
the test partition): 899 training recordings, 14,476 segments, 234.1 h, 406,945 windows (an epoch of 6,358 steps); 140,460
sentences, 41.3 word pieces each (8.3 GB); held-out homes 109 recordings, 49,089 windows, 16,424 sentences. **A sentence is
under way at the first frame of 74.3 % of the training windows and 74.8 % of the held-out ones**; the others are trained and
sampled without text. (The five workstation recordings had 98.6 to 100 %, so narration does not cover every recording as they
suggested; not looked into further. 3,663 of the 4,909 held-out clips, the ones steerv1 is scored on, are 74.6 %.)
Test (job 14150969): twelve windows of each split printed with their sentence read plausibly ("C walks backwards in the
parking area ...", 4.8 s into it); one batch through the untrained model, loss 3.49; 300 training steps at about 7 per second
with 4 loader workers. Training: run `uem-text-v1`, 785,400 steps, 12 loader workers as `uem-mix-v1`, 30 chained 1-hour jobs
14151233 to 14151262, submitted 14 Dec 19:30. The first data job (14150363, still queued then) finds the data there and only
repeats the check. Scoring after it: the three tasks on the held-out clips with and without the sentence
next to steerv1, with travelled distance and a standing-still row, and the 216 Replica starts with the sentence.

## Cheaper scans, and a box that is suddenly there: built, first trial (14 Dec 2026, `replica/scan.py`, workstation)

Second item of the supervisor's list ("test how it generalises in cheap reconstruction / floating objects"; the user: both a
scan-quality test and objects that appear out of nowhere). No training; steerv1 in the Replica loop (a new plan every second
from the 2 s just walked), collisions always judged on the clean map.

- Replica's renderer now also gives the distance of every pixel (`render_poses.cpp`, a ninth argument "depth"; the picture is
  byte for byte the old one). With it every change sits at a fixed place in the room.
- **A, the scan made cheaper** (`blind_steer.py --scan`): `texel:<cm>` (each pixel blurred by the size a texel of that size has
  there), `vertex` (colours per vertex, drawn by Habitat through `flat_server.py`), `holes:<%>` (that share of all surfaces
  missing, black), `debris:<n>` (n loose flakes per cubic metre in the scan's own colours). `scan.py --features`: the cosine of
  each changed view's class token to the clean view's, and the free distance read off it.
- **B, a box that is suddenly there** (`--box <metres>:<frame>`): a cardboard box of 0.4 x 0.4 x 0.9 m, drawn into every view
  with a shadow, appears at that frame on the floor where the same walk without it is that many metres further on.
  `--box-always`: there from the start (can it see such a box at all). A start counts if the walk goes that far, the place is
  free and the box is not at the walker's feet. For steerv2 the mismatch of real and expected view is compared on the same poses
  with and without the box.
- Scores: `scan_score.py`. All runs: `local/scan_tests.sh` (about 7 h on the workstation, 216 starts take 18 min).

First trial, 24 starts, box 1.5 m ahead appearing at 2 s: 14 starts count; **the head path goes through the box in 14 of 14**,
turns 0.3 m or further away from the walk without it in 1; the box takes 5.5 % of the picture when it appears, 2.6 s before
it is reached. Frames of four of these walks looked at: the box is plainly in view. Small, one draw, one box; the full runs
and the control with the box there from the start are not done. On 24 views the changed views are this alike to the clean
ones (cosine): debris 4 per cubic metre 0.94, texels of 4 cm 0.79, vertex colours 0.75, 15 % holes 0.67 (for scale, Loc_08's
painted mesh and splat against the real frame: 0.45 and 0.44).

## Cheaper scans, and a box that is suddenly there: the full runs (15 Dec 2026, `replica/scan_score.py`, `scan_after.py`, workstation)

The 20 runs of `local/scan_tests.sh` on all 216 starts (14 Dec 22:18 to 15 Dec 04:24, one at a time, 13 min each, memory at
most 22 GB). steerv1 with a new plan every second from the 2 s just walked unless said otherwise; collisions on the clean map.

**A wrong name first.** `texel:<cm>` blurs every pixel with a Gaussian whose standard deviation is that many centimetres on the
surface. Texels of a given size blur by about half their size, so "1, 2, 4, 8 cm" below is what texels of about 2, 4, 8 and
16 cm would give. The rows are called blur here.

### A: the scan made cheaper

Against the clean walks start by start: collisions new / gone, the object reached no more / newly (two-sided sign test).

| The views | Into something | new / gone | Within 1 m of the object | lost / won | Walked | View like the clean one | Free distance off by |
|---|---:|---:|---:|---:|---:|---:|---:|
| clean | 33 | | 44 | | 3.46 m | 1.00 | 0.65 m |
| blur 1 cm | 46 | 18 / 5 (p 0.01) | 48 | 3 / 7 | 3.52 m | 0.95 | 0.68 m |
| blur 2 cm | 47 | 16 / 2 (p 0.001) | 49 | 4 / 9 | 3.57 m | 0.89 | 0.70 m |
| blur 4 cm | 51 | 27 / 9 (p 0.004) | 50 | 5 / 11 | 3.63 m | 0.78 | 0.76 m |
| blur 8 cm | 60 | 35 / 8 (p < 0.001) | 48 | 9 / 13 | 3.64 m | 0.60 | 0.88 m |
| colours per vertex | 31 | 7 / 9 | 41 | 10 / 7 | 3.11 m | 0.78 | 0.78 m |
| holes 5 % | 31 | 7 / 9 | 40 | 8 / 4 | 3.03 m | 0.81 | 0.74 m |
| holes 15 % | 24 | 5 / 14 | 25 | 20 / 1 (p < 0.001) | 2.77 m | 0.72 | 0.83 m |
| holes 30 % | 26 | 7 / 14 | 19 | 26 / 1 (p < 0.001) | 2.53 m | 0.65 | 0.91 m |
| debris 1 per m³ | 30 | 1 / 4 | 41 | 5 / 2 | 3.40 m | 0.98 | 0.63 m |
| debris 4 per m³ | 32 | 5 / 6 | 41 | 4 / 1 | 3.27 m | 0.93 | 0.64 m |
| debris 16 per m³ | 33 | 6 / 6 | 28 | 18 / 2 (p < 0.001) | 3.05 m | 0.83 | 0.67 m |

"View like the clean one": cosine of the DINOv3 class tokens, 864 views (the starts and three places along each clean walk).
"Free distance off by": mean error of the free distance ahead read off the class token (`free_probe.py`).

Three different ways of getting worse, none of them a collapse:

- **Blur: it walks into more.** Already the mildest blur, which leaves the view's class token at 0.95, gives 46 collisions
  for 33; the strongest 60. It walks as far or a little further (0.06 to 0.18 m) and reaches the object as often. The debris
  row at 0.98 changes 5 walks' collisions, so 18 new ones are not the loop's own unrest.
- **Holes: it walks less and no longer arrives.** With 15 % of the surfaces missing it reaches the object in 25 starts for 44,
  with 30 % in 19, and walks 0.7 to 0.9 m less. The collisions do not rise; per metre walked they are level (4.0 to 4.7 per
  100 m for 4.4).
- **Colours per vertex cost little here:** 31 collisions, 41 arrivals (neither a clear change), 0.35 m less walked. Replica's
  vertex-coloured meshes are dense, so this says nothing yet about a coarse mesh.
- **Loose flakes do little** up to 4 per cubic metre; at 16 the object is reached in 28 starts for 44.

How alike a view's class token is to the clean one does not order these: blur at 0.95 does more to the collisions than holes
at 0.65. All of it is drawn on Replica's own scan, so milder and other than a real cheap scan (Loc_08's painted mesh and splat
were at 0.45 against the real frame).

### B: a box that is suddenly there

A cardboard box of 0.4 x 0.4 x 0.9 m where the walk without it is 1, 1.5 or 2.5 m further on than at 2 s; it appears at 2 s
or stands there from the start. "Near" is the head path within 0.20 m of its footprint, "through" inside the footprint.

| Box ahead | Starts that count | Appears: near / through | There from the start: near / through | No box, views changed otherwise: near / through |
|---|---:|---:|---:|---:|
| 1 m | 164 | 163 / 160 | 159 / 142 | 157 to 161 / 149 to 154 |
| 1.5 m | 142 | 140 / 136 | 133 / 116 | 134 to 136 / 125 to 133 |
| 2.5 m | 110 | 106 / 94 | 102 / 81 | 104 to 106 / 93 to 101 |

The last column is the yardstick the first trial lacked: the walks of the blur 1 cm, debris 1 and debris 4 runs, held against
the place where the box would stand. Their views differ a little from the first frame on and nothing stands in the way, and
they pass that place nearly as often as the walks that have the box in front of them. So:

- **steerv1 does not walk round the box.** When it appears the head path goes through it in 136 of 142 starts (1.5 m), and
  when it has stood there all along in 116. A changed view alone gives 125 to 133. Standing there from the start moves about
  ten walks off the place, no more.
- **It is not that the box cannot be seen.** The camera is 1.62 m above the floor and looks 20 degrees below level (quartiles
  14 to 25). The box takes 5.8 % of the picture when it appears and 7 to 9 % between 1 m and 0.5 m; it is in view in 92 % of
  the frames until the head path enters it, the last time a median 0.07 s before (upper quartile 0.27 s, more than 0.5 s in
  14 of 136 walks; rays through the box, the room hiding part of it is not counted). "Turns away" in `scan_score.py` (0.3 m off the walk without the box: 5 of 142 appearing, 44 standing)
  is mostly the loop drifting apart once the views differ and is not a sign of avoiding.
- **steerv2 the same:** a new plan every second 147 of 150 near (138 through); a new plan when the view differs from the
  expected one by more than 0.57 (8.5 plans per walk) 150 of 156 near (133 through).
- **The mismatch does not rise with the box.** Recorded only, a plan every 3 s, the second after the box appears, same poses
  with and without it (148 starts): mismatch 0.93 with the box and 0.93 without, higher with it in 61 starts. The box appears
  30 frames into a plan, where the expected view is vague already (0.71 in the second before). On the next plan, made with the
  box in view: 0.44 against 0.42, higher in 84 of 148.
- **The view itself does carry the box:** the free distance ahead read off the real view's class token is 0.80 m with the box
  and 0.97 m without on those same poses, lower with the box in 135 of 148 starts.

So the box is in the picture and the features change with it in the right direction, yet the mismatch of real and expected
view does not show it, and a plan made with the box in view goes through it all the same. A better signal alone would
therefore not help, as with the earlier comparator in the loop (STATUS.md): the new plan is no better. Limits: one kind of box, plain and drawn in,
and standing exactly where the model wants to go, which real furniture rarely does. Whether a larger thing (a wardrobe, a
closed door) is walked round, and whether a box that looks like the scan is, is not tested.

## A decoder for views: what a class token stands for, drawn (15 Dec 2026, `gray/view_decoder.py`, `view_frames.py`, `replica/view_pairs.py`)

Third item of the list of 14 Dec ("DINO decoding"): turn the view steerv2 expects, a DINOv3 class token of 384 numbers, back
into a picture. What exists (searched 15 Dec): no released decoder for DINOv3's class token. RCDM (Bordes et al. 2022) trains
a diffusion model given the representation alone, and I-JEPA used it to show what its predictor knows; its weights are for
the first DINO on ImageNet at 128 px. RepTok (2025) decodes one DINOv2 token by flow matching: with the token frozen the
content is right and the pixels are not (12.6 dB; their good pictures come from fine-tuning the token). Optimising a picture
until its token matches (Splicing ViT) keeps appearance and loses layout. Decoders from the patch tokens (RAE, DINO-WM) keep
layout but need a grid, which steerv2 does not predict. Agreed with the user: a decoder of RCDM's kind, trained on our frames.

**The model.** A generator of the 224 x 224 view given only the token. For cost it differs from RCDM in three ways: it works
on the latents of Stable Diffusion's autoencoder (28 x 28 x 4; `gray/autoencoder.py`, equal to diffusers' to 5e-13), it is a
transformer (12 blocks, width 512, 58.9 M parameters; the token is added to the time embedding that modulates every block
and given as four extra tokens), and it is trained by flow matching. 10 % of the samples get no token, for guidance.

**The pairs.** Nymeria: every 10th frame of all 1,074 recordings (1,770,117 views: 1,574,084 for training, 196,033 in the held-out locations,
kept out of training; tokens equal the stored ones, autoencoder alone 30.4 dB on average) (`gray/view_frames.py`, Viper). Replica: 15,000 rendered views in each of the nine scenes that are not test
apartments, 600 in each test apartment for scoring only (`replica/view_pairs.py`, workstation); the test apartments stay
out so that the decoder cannot draw their rooms from memory.

**Scoring.** The drawn picture is encoded by DINOv3 again and held against the token asked for: squared difference per
number in units of the spread over views (steerv2's unit for its view error), and how often the token asked for is the
nearest of all held-out ones (RCDM's test). For comparison: the real view through the autoencoder alone.

**Checks so far** (no result on unseen views yet):

| | |
|---|---|
| workstation, 600 rendered views, a 7.9 M model, 6,000 steps (3 min), on views it was trained on | 32.3 dB (autoencoder alone 36.9), token found for 83 % |
| the same model on 100 views of a test apartment | 16.5 dB, found 2 to 6 %: as expected from 600 views |
| Viper, the data step on three recordings (job 14169546) | 26 to 45 s per recording; tokens equal the stored ones (cosine 1.0); autoencoder 25.5 to 31.6 dB |
| Viper, the full model on those recordings (job 14169659) | 4.5 steps per second at batch 256: 300,000 steps are about 19 one-hour jobs |

**A floor to know of.** The autoencoder alone moves the class token: cosine with the original 0.86 on the frames of a
held-out Nymeria recording and 0.91 to 0.93 on rendered views. A drawn picture cannot match its token better than that.

The data job on Viper (14169658, 16 tasks of 28 min) is done. The training, `view-decoder-v1`, ran from 15 Dec 14:00 as
one-hour jobs (14171376 to 14171395) and reached its 300,000 steps on 16 Dec 08:17; the result is in "The decoder trained"
below.

## Other sentences on the same 216 starts (15 Dec 2026, `replica/prompt_score.py`, workstation)

Fourth item of the list of 14 Dec: not only "walks towards", for instance "go past"; with penetration as a measure and LINGO,
TRUMANS and COINS as places to look. This is the first part: does the walk change with the sentence? steerv1, a new plan every
second from the 2 s just walked, the 216 starts of `runs/blind` with their first views and random numbers; only the sentence
is another (`runs/prompts/<kind>/`). X is the object the base sentence names. 9 min per run.

What the training text has (39,130 training sentences of the navigation subset; a sentence is a narration piece of 5 s, often
with several clauses): turns left / right 14,169 (36 %), walks towards 7,468 (19 %), in front of 4,526, stops 2,973, sits
2,953, enters / exits / leaves 2,117, turns around 1,601 (4 %), through 131, away from 82, past 12.

| sentence | into something | within 1 m of X | still there at the end | stands at the end | walked | turned left / right after 2 s | after 8 s | turned round within 3 s |
|---|---|---|---|---|---|---|---|---|
| C walks towards the X. (the base) | 33 | 44 | 41 | 61 | 3.46 m | 31 / 41 | 73 / 55 | 3 |
| C walks past the X. | 31 | 44 | 41 | 65 | 3.36 m | 30 / 40 | 60 / 69 | 0 |
| C turns around and walks towards the X. | 28 | 46 | 42 | 24 | 3.63 m | 56 / 83 | 85 / 78 | 49 |
| C walks towards the X and stops in front of it. | 7 | 3 | 3 | 185 | 1.76 m | 13 / 25 | 34 / 41 | 0 |
| C turns to the left. | 11 | 4 | 4 | 134 | 2.07 m | 153 / 2 | 196 / 3 | 16 |
| C turns to the right. | 12 | 6 | 5 | 130 | 2.20 m | 1 / 167 | 5 / 186 | 17 |

Measures: turned left or right, the head has turned 30 degrees or more that way (every frame's turn summed; left is the
camera's own left); turned round, 120 degrees or more either way; stands, under 0.2 m in the last second; passes X (comes
within 1.5 m and is later 1 m or more further off than at its nearest): 0 for every sentence but "turns around" (3). The turn
measure against recorded Nymeria walks, 5 s after the sentence begins: sentence says left (2,331) median 102 degrees, 82 %
left by 30 or more and 6 % right; says right (2,596) median -99, 81 % right; says neither (6,102) 23 % and 24 %.

On the 107 starts with X behind the walker: within 1 m of X 3 (base), 4 (past), 7 (turns around), 0 (stops); turned round
within 3 s 3, 0, 37, 0.

- **Left and right are followed**: 153 and 167 of 216 after 2 s (base 31 and 41), 196 and 186 after 8 s.
- **"Stops" is followed and the object is lost**: 185 walks stand at the end (base 61) after 1.76 m, and 3 come within 1 m of
  X (base 44). Of a sentence with two parts one is kept.
- **"Turns around" is followed in a third** of the starts with X behind (37 of 107 for 3) and arrivals stay rare (7 for 3).
  The turning motion is there; finding the object after it is not.
- **"Walks past" is read as "walks towards"**: the same arrivals, the same staying, no passing. 12 training sentences.

Limits: one draw per start, steerv1 only, one wording per kind, measures of my own making. Not done: penetration of the body
into the scene as LINGO (share of body vertices inside scene objects, mean and deepest penetration) and COINS (share of
vertices outside) measure it; ours ("into something") looks at the pelvis on a map. Of the three datasets only LINGO has
sentences ("walk to the sofa", "turn left"), none has "walk past"; TRUMANS has action labels, COINS static poses.

## How much of the body is inside the scene (15 Dec 2026, `replica/penetration.py`, workstation)

The second part of the list's item 4: a measure as the human-scene interaction papers use it. LINGO reports the share of body
vertices that penetrate scene objects and the mean and deepest penetration; COINS the share of vertices outside the scene
(by a signed distance); TRUMANS contact and penetration without a definition I could read. Ours so far ("into something",
`blind_score.py`) follows the pelvis on a map seen from above and asks that the body moves.

**The inside-test.** Those papers' scenes are closed solids; a scan is a surface with holes and without undersides. On the
5 cm grid of the scene's maps, 0.15 to 2.2 m above the floor: free space is what is reached from standing room without
crossing the scan's surface or leaving the rooms; everything below a surface that lies up to 1.5 m above the floor is taken
out of it again unless the floor there is walkable (without this, the free space ran into beds and under table tops: seen in
the pictures of `--show`); the rest is solid. Depth is the distance to the nearest free voxel (0.05 m for the surface
itself). A walk "goes into something" when 5 % or more of the body is 0.10 m or deeper for 0.3 s or longer.

**Checks.** The posed bodies reach from the floor to 1.6 to 1.7 m. At the first frame, where the walker stands in free
room, the median share inside is 0 and the mean 0.8 % (27 of 216 starts over 1 %: a body next to a counter). Against the
pelvis rule on the base run: the walks it flags have a median 7.4 % of the body deep, the others 0.00 %; of its 33 walks 31
have 0.5 % or more. It misses walks that enter slowly and stay: start 96 has 91 % of the body deep from second 4 on and
no pelvis hit. Not checked: single scenes beyond two sets of slices; glass (a glass table top is not in the scan).

216 starts, 8 s (one look: 5 s). Share of the body's vertices inside / 0.10 m or deeper, the deepest depth averaged over
walks, walks that go into something by the body / by the pelvis rule:

| run | inside | deep | deepest | walks, body | walks, pelvis |
|---|---|---|---|---|---|
| steerv1, a new plan every second, 2 s seen (the base) | 5.6 % | 4.4 % | 0.20 m | 56 | 33 |
| steerv1, one look | 5.8 % | 4.4 % | 0.22 m | 67 | 42 |
| steerv2, a new plan every second, 2 s seen | 5.4 % | 4.4 % | 0.24 m | 70 | 36 |
| our EgoPriMo, one look | 23.9 % | 21.0 % | 0.63 m | 153 | 131 |
| our EgoPriMo, forecasting every second, 4 s seen | 20.8 % | 17.8 % | 0.57 m | 143 | 127 |
| "walks past the X" | 5.8 % | 4.5 % | 0.20 m | 58 | |
| "turns around and walks towards the X" | 2.9 % | 2.1 % | 0.15 m | 43 | |
| "walks towards the X and stops in front of it" | 2.1 % | 1.2 % | 0.07 m | 22 | |
| "turns to the left" / "to the right" | 1.8 % / 2.4 % | 1.2 % / 1.7 % | 0.08 / 0.09 m | 17 / 23 | |
| blur 1 / 2 / 4 / 8 cm | 7.2 / 7.9 / 8.7 / 10.0 % | 6.0 / 6.6 / 7.3 / 8.3 % | 0.24 to 0.32 m | 67 / 69 / 74 / 84 | 46 / 47 / 51 / 60 |
| colours per vertex | 4.6 % | 3.6 % | 0.17 m | 50 | 31 |
| holes 5 / 15 / 30 % | 4.7 / 4.6 / 5.1 % | 3.7 / 3.6 / 3.9 % | 0.17 m | 42 / 50 / 56 | 31 / 24 / 26 |
| debris 1 / 4 / 16 per cubic metre | 5.0 / 5.1 / 4.9 % | 3.9 / 4.1 / 3.9 % | 0.18 to 0.19 m | 48 / 49 / 50 | 30 / 32 / 33 |

- **The body measure counts about 1.7 times as many walks as the pelvis rule** for steerv1 (56 for 33) and orders the runs the
  same way: our EgoPriMo far above (153, a quarter of the body inside on average), blur rising with its width.
- **Blur is confirmed** (67 to 84 walks for 56). **Holes are not what the pelvis rule said**: by the body measure walks with
  15 and 30 % holes go into something as often as with the clean scan (50 and 56 for 56), while the pelvis rule had them
  lower (24 and 26 for 33). A guess at why, not checked: those walks are shorter and slower, and the pelvis rule asks that
  the body moves.
- **Sentences that turn or stop the walker go into less** (17 to 43 walks), as they walk less (1.8 to 2.2 m for 3.5 m).

Our EgoPriMo is the reimplementation (`all-medium-v1`): on held-out Nymeria its joint errors are 10.4 / 66.1 / 28.9 cm for
reconstruction / generation / forecasting where the paper has 17.60 / 47.7 / 45.6 (not the same measure, see STATUS.md); the
paper reports no penetration. UniEgoMotion's stored walks hold joints only and are left out. LINGO's table has shares of the
order of 4 to 5 % for its own method and TRUMANS in their synthetic scenes (read from a summary of the paper, not checked
against the table); with another inside-test and other scenes that is no comparison, only the order of size.

Limits: the inside-test is a construction (the space under any surface up to 1.5 m is solid, so legs under a table edge
count; above 1.5 m only the surface and what it closes off count); one draw per start; 5 cm voxels.

## The decoder trained, and what steerv2 expects to see, drawn (16 Dec 2026, `gray/view_decoder.py --check`, `replica/view_show.py`)

`view-decoder-v1`: 58.9 M parameters, 300,000 steps at batch 256, 17 hours on Viper (17 one-hour jobs; the first read no
Replica views, they were uploaded during it). 1,574,084 Nymeria views and 135,000 rendered Replica views, drawn 85 : 15.
Weights: Viper `/ptmp/enazaren/gray/runs/view-decoder-v1/last.pt`, copied to the workstation (`steer/view-decoder-v1`).

**The decoder on views it never saw** (512 held-out views per folder, 30 Euler steps, running-average weights). "Token
error": the drawn picture encoded by DINOv3 again, against the token asked for, per number in units of its spread over
views. "Found": the token asked for is the nearest of the 512 to the drawn picture's token.

| held-out views | guidance | token error | found | cosine | PSNR to the real view |
|---|---:|---:|---:|---:|---:|
| Nymeria, held-out locations (Viper, end of training) | 1 | 1.07 | 55 % | 0.57 | 14.2 dB |
| Replica, test apartments (Viper, end of training) | 1 | 1.27 | 24 % | 0.51 | 15.9 dB |
| Replica, test apartments (workstation) | 1 | 1.26 | 25 % | 0.51 | 15.9 dB |
| | 2 | 1.05 | 48 % | 0.60 | 15.7 dB |
| | 4 | 0.98 | 59 % | 0.63 | 15.3 dB |
| | 6 | 0.98 | 60 % | 0.63 | 15.2 dB |
| | 8 | 1.00 | 61 % | 0.62 | 15.1 dB |
| for comparison: the real view through the autoencoder alone (Nymeria / Replica) | | 0.22 / 0.20 | 99.8 / 100 % | 0.91 / 0.93 | 30.8 / 34.4 dB |
| for comparison: the nearest of the other 511 held-out views (Nymeria / Replica) | | 0.80 / 0.61 | | | |

Reading. Guidance matters (found 25 % to 59 % on Replica) and is used up at 4, which is the setting from here on; Nymeria
with guidance is not measured (the held-out views are on Viper). The pictures show the kind of room and the big things in
about the right place (a sofa under a window, a kitchen with a refrigerator, a door), not the particular objects: 15 dB,
as the published 12.6 dB for one frozen DINOv2 token led to expect. In token terms the drawn picture is further from the
token asked for (0.98) than the most similar other real view is (0.61 to 0.80): looking the token up in a library of real
views of the place would show it more sharply than drawing it, where such a library exists. Loss on held-out views 0.70
(Nymeria) and 0.60 (Replica) from step 50,000 on, while the training loss fell from 0.63 to 0.56: more steps on this data
would not help (found on Nymeria 50 % at step 50,000, 58 % at 200,000, 55 % at the end; on Replica 25 %, 25 %, 24 %). Two of the 512 Replica test views look out of
the scan (black); the decoder draws them as a grey wall with a dark shape.

**steerv2's expected views, drawn** (`replica/view_show.py` on the file of `blind_steer.py --views`: `steerv2-expect80`,
six walks of 8 s, starts 0, 1, 2, 7, 60, 130, a new plan every 3 s so that plans up to 3 s old are seen; 720 frames; guidance
4). Per frame three tokens are drawn from the same noise: the camera's own, the one the plan expected there, and the one
steerv2 drew. All numbers in the decoder's unit, by the age of the plan:

| | all | 1st second | 2nd | 3rd |
|---|---:|---:|---:|---:|
| expected token against the camera's (no decoder) | 0.63 | 0.40 | 0.66 | 0.93 |
| picture for the camera's token, encoded again, against the camera's token | 0.89 | 0.87 | 0.91 | 0.89 |
| picture for the expected token, encoded again, against the expected token | 0.60 | 0.60 | 0.61 | 0.59 |
| picture for the expected token, encoded again, against the camera's token | 1.15 | 0.93 | 1.18 | 1.44 |
| picture for the token steerv2 drew, encoded again, against the camera's token | 1.23 | 1.00 | 1.26 | 1.54 |
| expected token nearer to the camera's token of its own frame than to that 1 s earlier / later (no decoder) | 64 % | 79 % | 62 % | 48 % |
| the same, with the picture for the expected token encoded again | 61 % | 74 % | 60 % | 48 % |
| PSNR, pictures for the camera's and for the expected token, same noise | 15.6 dB | 16.5 | 15.2 | 14.7 |
| PSNR, two pictures for the camera's token, different noise | 18.8 dB | 19.1 | 18.1 | 19.5 |

Reading, with the sheets (`runs/views/shown-<start>.jpg`) looked at for all six walks:

- In four walks the expectation is the camera's kind of room and follows the walk in the large: a sofa under a window
  that comes closer (start 0), a kitchen with cabinets all the way (start 7), kitchen cabinets and then a cluttered corner
  (start 130), a door and then a corridor behind it (start 60, where the scan ends behind the door and the camera shows
  black).
- In one (start 2) it is the wrong kind of room: the camera is in a hallway with a white cabinet and stairs, the
  expectation is a kitchen with a sink.
- In one (start 1) the camera walks to a door and from second 4 on has a wall filling the view; the expectation goes on:
  the door, the room behind it, in the end an open refrigerator. Here the expectation error is 0.90, 1.37, 0.81 and 1.16
  in seconds 5 to 8, for 0.21 to 0.36 in start 0 over the same seconds (and 0.2 to 1.3 in the others, where the third
  second of a plan is always the high one). One walk: this is what the mismatch was meant to show, seen once, not a count.
- It does not carry the particular things, and what it adds is Nymeria: other furniture, in a few pictures a person.
- In the plan's first second the expected token tells its own frame from the frame a second away in 79 % of the
  comparisons; in the third second in 48 %, which is chance. From then on the expectation says what kind of place, not
  where on the walk. This fits "the expected view is no better than a clock" (10 to 11 Dec).
- What differs between the rows of a sheet is the token and not the noise: two draws for one token are more alike (18.8
  dB) than the draws for the camera's and the expected token from the same noise (15.6 dB).
- The expected token is easier to draw than a real one (0.60 against 0.89): it is nearer to the average view.

Limits: six walks, one draw per token, one decoder, the kind of room judged by eye; the decoder's own error (0.89 for a
real token) is as large as the expectation's error in the third second (0.93), so small differences between expected and
real view cannot be read off the pictures. Check: the stored camera tokens equal the stored pictures encoded here
(difference 0.0000).

## Our office as a scene: the scan of iReplica downloaded, first look (16 Dec 2026, workstation)

Item 8 of the list of 14 Dec ("Vladimir Guzov's dataset: move the model in our office"). iReplica EgoHOI (Guzov et al.,
3DV 2024; Edmond doi 10.17617/3.N9HXE2), scene TUB_2OG (the same place is called TUB_2KIT in one recording). Licence:
non-commercial scientific research, to be cited, and not to be passed on or made available to third parties without
Max Planck's permission, so the files stay out of the repository. On the workstation under `data/ireplica/` (3.7 GB
fetched, checksums equal Edmond's): the scan as mesh and point cloud, and for the three recordings in this scene
(`SUB6_TUB_2OG_multiroom.03`, `.05`, `SUB6_TUB_2KIT_realdemo.06`; 109 to 113 s each) the head-camera video (1920 x 1440,
30 fps), the camera pose per frame, the body (SMPL, 60 fps), object positions and contacts.

What was checked:

- **The scan**: z up, floor at z = 0, 39 x 47 m: corridors in the shape of an H, a conference room and a few smaller rooms;
  the other rooms are not scanned. Colours per vertex, no textures. Three sizes: 1, 10 and 119 million triangles.
- **The camera poses**: position and quaternion (w, x, y, z), world from camera, camera axes right, down, forward; found
  from the walking direction and the vertical (the camera looks about 30 degrees below the horizon), and confirmed by
  drawing: Habitat draws the 10-million mesh (converted to float positions; `data/replica_hab/TUB_2OG.stage_config.json`,
  so `replica/flat_server.py` serves it as it does Replica; loads in 1.4 s, 6 ms a view) from six recorded poses of one
  recording, and each shows what the video frame shows (a checkerboard wall, the conference room, a table, the corridor).
- **What the scan lacks**: the ceiling and all glass (walls of the conference room, windows): in four of the six views 21
  to 42 % of the picture is black, in the other two 0 and 1 %. It is darker than the video. In Replica, holes of 15 to 30 %
  halved the arrivals, so this is the first thing to expect trouble from.
- The camera paths of all three recordings lie in the corridors and rooms of the top view; 3,398 of 3,398, 3,212 of 3,286
  and 3,186 of 3,267 frames have a pose.

- **The map** (`office/export_scene.py`, from the 60 million vertices of the full mesh; `data/replica_hab/TUB_2OG.npz` in
  the format of Replica's scenes): floor at z = -0.005, level within 2 cm over the whole floor; blocked as in Replica
  (anything between 0.3 and 1.5 m above the floor); walkable where floor is seen and nothing blocked is nearer than 0.15 m
  (Replica's walkable map came from Habitat's navigation mesh): 290 m2, of which 271 m2 in one piece (the corridors, the
  conference room and three rooms). Check against the recorded head cameras: over scanned floor in 96.7, 99.3 and 100 %
  of the frames; over a blocked cell in 9, 17 and 30 %, in 9, 11 and 17 stretches, which lie at the conference table, at
  the seats at the corridor ends and at the tables of the third recording: where the person sits or bends over furniture.
  Camera height 1.69 to 1.76 m in the median. A limit that matters: glass is not in the scan, so the glass wall of the
  conference room is neither seen nor blocked; walking through it cannot be judged.

Named places, starts and the first runs: the next section. Scripts: `office/` (paths are the workstation's).

## The motion model in our office: first runs (16 Dec 2026, `office/starts.py`, `office/score.py`, workstation)

steerv1 in the scan of our office, as in the Replica apartments: 8 s, a new plan every second from the 2 s just walked,
every view drawn from the scan by Habitat (colours per vertex; brightness set over the pixels that show something, since
a fifth to a half of a view is black). `replica/blind_steer.py` draws such a scene through `scan.Flat`.

**Starts.** Moments of the three recordings, one a second, kept when the person stands or walks there (camera 1.4 m or
more above the floor, over the main walkable floor, 0.3 m or more from anything blocked): 181 of 333. From the recording:
the place and the direction the camera looks in. Not from it: the camera's height and tilt, which are those of a
recorded Nymeria head pose as in Replica, because the recording's action camera looks about 30 degrees down and the
model knows the glasses' camera. Starts a second apart see nearly the same place: these are not 181 independent samples.

**Named things.** The dataset's own object models lie in the scan where they were scanned: 6 doors, 5 chairs, 4 tables
(two of them the same table), 1 sofa; the large conference table was added by hand from the map
(`office/objects.py`). 102 of the 181 starts have a thing of some class 2 to 6 m of walking away (door 43, chair 33,
table 21, sofa 5), and in 49 of them it is behind the camera. Two runs: "C walks towards the <thing>." on the 102, and
"C walks forward." on all 181.

**Results** (rules as in Replica; Replica's base on its 216 starts for comparison):

| | starts | into something (pelvis rule) | by the whole body | within 1 m of the thing | walked | body inside the scan |
|---|---:|---:|---:|---:|---:|---:|
| office, named thing | 102 | 7 | 16 | 10 (10 of 53 with it ahead, 0 of 49 behind) | 4.23 m | 1.93 % |
| office, "walks forward" | 181 | 12 | 25 | | 4.02 m | 1.85 % |
| Replica apartments, named thing | 216 | 33 | 56 | 44 (3 of 107 behind) | 3.46 m | 5.55 % |

**Against the person** (the recorded head camera over the same 8 s):

| | both go 1 m or further | the model goes the person's way (within 45 degrees) | the person went where the camera looked at the start | the opposite way | end apart, median | standing still would end apart |
|---|---:|---:|---:|---:|---:|---:|
| named thing | 69 | 46 | 41 | 10 | 3.66 m | 2.63 m |
| "walks forward" | 127 | 66 | 64 | 20 | 3.54 m | 2.47 m |
| "walks forward", the 102 starts of the first row | 69 | 42 | 41 | 10 | 3.37 m | 2.63 m |

**By how much of the first view is black** (named thing): up to a third black, 62 starts: walks 4.57 m, 8 arrive, the person's way in 36 of 49; over a third black, 40 starts: 3.71 m, 2 arrive, 10 of 20.

Reading:

- It walks the corridors and rooms and goes into things less often than in the apartments (7 % of starts for 15 %; 1.9 %
  of the body inside for 5.6 %). The office is mostly corridor, and what a walker would hit most, glass, is in neither the
  views nor the map: this number flatters the office.
- A named thing ahead is reached about as often as in Replica (10 of 53, 19 %; Replica 41 of 109, 38 %, is higher), a thing behind never
  (0 of 49; Replica 3 of 107).
- It does not go where the person went more often than walking straight ahead would: 46 of 69 against 41
  with a named thing, 66 of 127 against 64 with "walks forward". The sentence was not the person's aim, so this was to be
  expected; it says the comparison with the person needs the person's own goal as the sentence to mean more.
- With more of the view black it walks less, arrives less and agrees less with the person, as holes did in Replica; here
  the black views are also particular places (next to glass), so this is not a clean effect of the holes.
- The collision rule calls the recorded person "into something" in 35 of the 102 moments: the person sits down, bends
  over tables and opens doors that are closed in the scan. For a walker that uses furniture the rule is not a collision
  count.

Limits: one draw per start; starts a second apart; three recordings of one person; the camera's height and tilt are not
the recording's; no glass; the first views are renders, not the video's frames.

## Research for the next items: what was found, and what each plan assumes (16 Dec 2026)

The owner asked on 16 Dec to start on every open item at once, with the assumptions of each stated for feedback. Five
research agents read papers, project pages and our own notes; none of them trained, downloaded or changed anything. What
follows is their reports as checked and shortened by the assistant; numbers from papers are quoted from their tables as
the agents read them. The decisions that are the owner's are listed in the page's Backlog view and in BACKLOG.md.

### EgoForce as a comparison on reconstruction (research, 16 Dec 2026; a research agent's report)

Supervisor, 15 Dec: "reuse the EgoForce setup and try to get numbers to compare with them on reconstruction".

**What it is.** "EgoForce: Robust Online Egocentric Motion Reconstruction via Diffusion Forcing", arXiv 2605.13041, NeurIPS
2026. "Force" is diffusion forcing (a noise level per frame), not physical force. Given per frame: the image (DINOv2), the
head pose, and both wrist poses with visibility flags. Out: 22 body joints and foot contacts, causally, at 10 frames a
second (0.08 s a frame). No text. Data: EE4D-Motion, UniEgoMotion's set from Ego-Exo4D, at 10 fps; scores "over the full
motion sequence", not UniEgoMotion's 8 s clips; the split is not in the main text. The baselines (AvatarJLM, RPM, HMD2,
EgoAllo, UniEgoMotion) were retrained by the authors. No code, weights or scoring script were found.

**Its Table 1** (EE4D-Motion; MPJPE in metres, world space, no alignment): UniEgoMotion 0.091, EgoAllo 0.168, EgoForce
online 0.073, EgoForce offline 0.042; wrist error 0.089 / 0.079 / 0.076 / 0.044; rotation error (Frobenius) 0.497 / 0.612 /
0.138 / 0.059. UniEgoMotion's own paper gives itself 0.100, so the row in EgoForce's table is another model or protocol.

**What we have on that data** (UniEgoMotion's protocol, 4,405 validation clips of 8 s, its own scorer): UniEgoMotion as
released 10.02 cm, our chain trained on EE4D-Motion 10.42 cm (`ee-v2`) and 9.88 cm (`ee-v3`), the recorded body through
our decoder alone 3.68 cm. steerv1 and steerv2 have no number there: they are trained on Nymeria only.

**What stands in the way of a fair row.** EgoForce is given the wrists, ours is not (a robot knows its own wrists, so
whether the rule "robot inputs only" allows them is the owner's call); ours sees the head path of the whole window, theirs
is causal; ours has an average body shape and no hands (3.7 cm by itself); their scores are over whole sequences.

**Step 1, done 16 Dec** (the agent, workstation CPU; from the two stored prediction files on the 4,405 validation clips,
bodies and averaging as UniEgoMotion's scorer; the stored joint errors are reproduced to 1e-6). Upper half computed, in
UniEgoMotion's protocol; lower half quoted from EgoForce's Table 1, in its protocol. Rotation: per joint the Frobenius
norm of the difference of the rotation matrices in the clip's frame, mean over 22 joints. Jerk: third difference of the
joint positions at 10 fps, as a multiple of the recorded motion's (11.6 m/s3); EgoForce's two jerk measures are not
defined in what could be read, so only their ratio to real motion is given.

| | joint error (m) | head (m) | wrists (m) | rotation | jerk, times real |
|---|---:|---:|---:|---:|---:|
| UniEgoMotion as released (ours to run) | 0.100 | 0.058 | 0.153 | 0.499 | 0.58 |
| our chain `ee-v2` | 0.104 | 0.062 | 0.171 | 0.573 | 1.53 |
| the recorded body through our decoder | 0.037 | 0.048 | 0.039 | 0.226 | 1.23 |
| UniEgoMotion in EgoForce's table | 0.091 | 0.034 | 0.089 | 0.497 | 2.2 and 1.2 |
| EgoForce online | 0.073 | 0.072 | 0.076 | 0.138 | 1.0 and 1.0 |
| EgoForce offline | 0.042 | 0.036 | 0.044 | 0.059 | 1.0 and 1.0 |

What it says: in UniEgoMotion's protocol our earlier chain is slightly behind UniEgoMotion in every column, and its
motion is rougher than recorded motion. It does not rank us against EgoForce: the row both halves share differs between
them (0.100 and 0.091 for the joints, 0.153 and 0.089 for the wrists), and how much of EgoForce's lead comes from being
given the wrists cannot be told. One limit of ours shows already: the recorded body through our decoder scores 0.226 on
rotation, above EgoForce's 0.138, so our body representation caps that column whatever the model does. Script and
result: `local/office/egoforce/` on the workstation.

**Plan, in order:** (1) the missing columns from the two stored prediction files: done, above; (2) their appendix (split, definitions), which
needs a person to fetch it from OpenReview; (3) scoring over whole sequences as they do, with UniEgoMotion as released as
the check against their 0.091; (4) a steer model trained on EE4D-Motion without text; (5) a causal variant of ours; (6)
their "semantic" and FID measures, which need the TMR model.

### "Let Astra drive the character", and agentic use (research, 16 Dec 2026; a research agent's report, pages read through a fetch tool that returns summaries)

Supervisor, 15 Dec: "try the same task with the new Astra ... the navigation task. Let Astra drive the character. Given the
room and walk to kitchen counter." With it the older item "agentic usage (for data generation?)".

**Which Astra.** Most likely OpenAI's GPT-6.3 Astra, released 11 Dec 2026, four days before the chat, the first of that
line to take video and audio directly (GPT-6 Astra: 3 Sep 2026). No weights; API `gpt-6.3-astra`, 8 / 40 dollars per
million tokens in / out. Reports since September use it untrained as a navigator: on R2R-CE (100 episodes, one 512 px
view per look, no map; steps of 0.25 m, turns of 15 degrees, stop) 76 to 81 % success (arXiv 2609.29861); object search
in HM3D 41 of 50 with long detours, and for a humanoid it chooses walking velocity and turn rate for a frozen controller,
while writing joint motion itself reached the goal in 0 of 5 (arXiv 2609.38537). Other things called Astra (a navigation
system of June 2025 that needs a map, an interactive world model of Dec 2025 that draws views, Google's assistant) fit
less. Not confirmed with the supervisor. All of this is later than what the assistant writing these notes knows by
itself; it rests on the pages the agent read.

**How it would be put on our test** (nothing built yet):

1. Astra gives the sentences: every 2 s it gets the task, the current view and its earlier choices, and returns one
   sentence from those steerv1 follows (turns left, turns right, turns around, walks towards the X, stops); steerv1 walks
   2 s on it. First on 20 Replica starts with the object behind the camera, 8 and 16 s. steerv1 alone arrives in 3 of 107
   such starts. To build: a sentence per plan in `blind_steer.py`, an API client, a log of views and choices.
2. Astra alone as a baseline: it outputs steps (0.25 m, 30 degrees, stop), these become a head path, steerv1 adds the body.
3. All 216 starts if either is clearly better. The agent's estimate, not measured: 0.05 to 0.25 dollars and about 15 s a
   call; 10 to 40 dollars for the 20 starts, 100 to 400 for all.

**Agentic use for data, three readings:** the logs of step 1 as examples of "turn and look for something not in view";
an agent rewriting Nymeria's sentences (a test on 200 clips; all 39,130 would be about 1,000 to 4,000 dollars and a
retraining); an agent producing new episodes in scans from shortest ways on the map (50 episodes with template sentences
need no API).

**Assumed, to be confirmed by the owner:** Astra is OpenAI's model; it sees camera views only (no map); the simulation
may wait while it thinks; rendered Replica views may be sent to an outside API (Replica's licence does not speak of
that; no Nymeria frames without reading its licence); an API key and a budget are provided; steerv1 is not retrained.

### EgoAllo and Aria Digital Twin (research, 16 Dec 2026; a research agent's report, pages read as text, nothing downloaded)

Supervisor, 15 Dec: another line of work on glasses data with the scene reconstructed, http://egoallo.github.io/, "Aria
Digital Twins (ADT) maybe this? But it seems like they only use this for eval"; "could we also run our method on this
dataset and compare with this paper".

**EgoAllo** (CVPR 2025, arXiv 2410.03665). In: the head pose per frame from the glasses' SLAM over a flat floor; the body
model sees no images (they serve the hands only). Out: SMPL-H body and hands, body height. A diffusion model over
windows up to 128 frames at 30 a second, trained on AMASS only; ADT, RICH and AMASS's test part are evaluation only, as
the supervisor guessed. Code (MIT) and a checkpoint (552 MB) are released; it needs SMPL-H (registration at the MANO
site); the evaluation script covers AMASS only. Its numbers on ADT (Table 2; MPJPE / with a similarity fit per frame, mm):
173.5 / 146.1 on windows of 32 frames and 155.1 / 129.3 on 128; which sequences, windows and joints is not stated.
The "coffee machine" is the authors' own example recording shown with a splat, not ADT.

**ADT** (Meta, ICCV 2023, arXiv 2306.06362). Aria glasses in two digitised spaces, an apartment (four rooms, 324 fixed
objects) and a one-room office; 200 sequences, about 400 minutes. Per sequence: video, device pose, the pose, box and
name of every object, depth and segmentation per frame, and Meta's photoreal render of the same frames. A body only in
part of them (74 recordings, 118 minutes; 35 single-person), as 51 joint positions and 57 markers, no SMPL. Access by an
email on the project's site and its downloader; 3 to 6 GB a sequence, a 10 s sample with body 500 MB. Licence:
non-commercial research, no passing on or public display of data or derived works; the person who accepts it binds the
employer. No successor with a body and exact geometry was found.

**Others on ADT** (zero-shot, 34 single-person recordings, 15 joints; arXiv 2512.19283, Table 9; MPJPE mm): EgoAllo
without its optimiser 159.1, UniEgoMotion as released 142.0, EgoPoser 127.5 and OmniEgoCap 127.1 (the last two given
the wrists). Three papers use three joint sets.

**EgoAllo on Nymeria is already in print**: 18.85 / 12.32 cm (arXiv 2606.08495; one similarity fit per sequence) and
14.9 / 10.8 cm (arXiv 2611.01627; true head path, 828 clips of 8 s). steerv1: 13.1 / 6.9 cm on 3,663 held-out clips with
UniEgoMotion's script. Different clips and fits: an anchor, not a row.

**Two uses.** (i) A reconstruction comparison on ADT, as our own run of steerv1, EgoAllo and UniEgoMotion on the same
windows, zero-shot: realistic; what each is given differs (EgoAllo: head only; ours: head and images; no sentences on
ADT). (ii) ADT's apartment as a closed-loop test bed with exact geometry: possible, days of work, one home; its best
part needs no loop: real frames and Meta's render from the same poses with exact depth, as a measure of what a render
costs the model.

**Plan, in order** (all on the workstation): (1) the printed rows next to ours, no download; (2) ADT's 10 s sample (500
MB): steerv1 on it, a picture, a first number; (3) EgoAllo as released on that sample and on our Nymeria clips; (4) the
34 single-person recordings (100 to 200 GB): the three models on the same windows; (5) optional, real frames against
Meta's render; (6) optional, the apartment as a scene.

### Reward fine-tuning (RL) for reaching named objects: a design to decide on (16 Dec 2026; a research agent's report, nothing trained)

The owner's wish (ObjectNav by reward fine-tuning) and the list's "RL for image generation" (VGGRPO, arXiv 2603.26599:
per prompt a group of samples, each scored against the group's mean, a penalty for leaving the pretrained model).

**Scenes** (facts from the datasets' pages, read through a fetch tool):

| set | what | labels | licence and size | drawn by our Habitat |
|---|---|---|---|---|
| HM3D with HM3D-Semantics v0.2 | 1,000 textured scans of real homes; 216 with object labels (145 train, 36 val, 35 test not public) | 142,646 objects; the standard ObjectNav episodes exist | academic use, access by a request to Matterport; train 27 + 8 GB, val 3.3 + 2 GB, a 10-scene part 0.6 GB | yes, not yet run here |
| Matterport3D, Gibson | 90 and 572 buildings, more scan defects | partly | signed forms | yes |
| ReplicaCAD | 84 artist-made variants of one flat | yes | CC BY, 123 MB | yes, but it is one of our test flats: kept out |
| ProcTHOR, HSSD | 12,000 generated and 211 designed homes, synthetic, no holes | yes | gated; 18 and 12 GB | yes |
| ScanNet++ v2 | 1,006 laser scans, mostly single rooms | per vertex | application, 132 GB | colours per vertex, like the office |

Proposed: train on HM3D-Semantics train (125 scenes, 20 held back for tuning); never trained on: the 9 Replica test
apartments (the headline test), HM3D-Semantics val (a second test) and the office scan. Until access is granted:
Nymeria's maps and the 9 other Replica scenes.

**What is trained, in order.**

0. No training: of 8 drawn plans the one the map and the object's place favour. How many of 216 arrive is the ceiling
   for re-weighting the model's own plans. (`blind_steer.py --choose 8 --by reward`, added 16 Dec.)
1. A plan critic, no new data: a small head on the frozen model that reads a finished head path and predicts "a head
   cannot be here" and the gain towards the object; labels from Nymeria's maps and the 9 non-test Replica scenes; test:
   its pick among 8 in the test apartments.
2. Reward fine-tuning per plan, no renderer in the loop: from a stored state draw 16 plans, score them on the map,
   normalise each term within the group. Update, cheapest first: the ordinary loss weighted by advantage; the paper's
   clipped ratio; gradients through the 4 sampling steps. Weights: low-rank adapters on a copy that draws only the head
   path, the frozen original draws the body (they share one trunk, so training in place would change the body). Kept
   human by a penalty on the distance to the frozen model, Nymeria batches mixed in, and a fixed panel of checks.
3. Whole walks with the renderer, only if staying and searching remain open.

**Step 0, run 16 Dec** (workstation, `blind_steer.py --run steerv2-expect80 --every 15 --seen 30 --choose 8 --by ...`; the
216 Replica starts, one draw; scored with `prompt_score.measures`):

| of 8 plans drawn each second, walked is | into something | within 1 m | still there at the end | object behind (107) | object ahead (109) |
|---|---:|---:|---:|---:|---:|
| the first | 36 | 58 | 50 | 5 | 53 |
| the one with the fewest forbidden frames in 3 s, by the map | 19 | 60 | 53 | 4 | 56 |
| among those, the one nearest to the object after 2 s (by walking distance) | 26 | 78 | 72 | 8 | 70 |
| for reference: steerv1, one plan | 33 | 44 | 41 | 3 | 41 |

So re-weighting the model's own plans by a reward has room for arrivals when the object is ahead (53 to 70 of 109) and
almost none when it is behind (5 to 8 of 107): plans that turn round and search are not among the eight. That part needs
other proposals (the sentence "turns around", more noise) or a reward on whole walks, as milestone 1 foresaw; its mark of
80 arrivals is just missed (78). Choosing for the object costs some of the map's gain on collisions (26 for 19).

**The reward**, from code that exists: progress (the drop of the walking distance to the object over the walked second);
arrival (within 1 m at the end, standing, object in view); collision (frames of the first 3 s outside the free map, per
metre walked so that standing wins nothing); search (floor newly in view until the object has been seen); a small cost
per second. The whole-body measure is for scoring only.

**Compute.** Measured: 216 walks of 8 s in 9 minutes on the workstation, one at a time. Per-plan training without a
renderer: an estimated 30,000 to 70,000 groups of 16 per GPU hour, so it fits Viper's one-hour jobs. Rendering start
states and all tests stay on the workstation; whether Habitat draws on Viper's AMD GPUs is not known.

**Milestones proposed** (3 seeds; under 10 of 216 is noise): best of 8 by the reward, 80 or more arrive (now 44); the
critic's pick, 25 or fewer into something (now 33; by the map 19) and 55 or more arrive; the tuned model in one draw, 80
or more arrive, the box walked through in 70 or fewer of 142; object behind, 25 or more of 107 (now 3).

### HumanML3D for turning around: counts and a reading (analysis, 16 Dec 2026; a research agent on the workstation's files, no model run)

The list's item "maybe add HumanML3D for motions such as turning around". "Turned round": the head turns 120 degrees or
more within 3 s (`replica/prompt_score.py`).

**HumanML3D** (mirrored copies left out): turning-round wording (turn around, turn back, u-turn, 180, about-face) in 1,451
of 38,466 captions, 1,027 of 13,340 motions; 986 of them do turn round, and 725 then go 1 m further. Cut into 5 s
windows as the test counts: 2,810 windows that turn round within 3 s and then walk 1 m, 852 of them captioned so. No
picture, no named place.

**Nymeria** (the 39,130 training sentences with their head tracks): turning-round wording in 1,634 sentences (4 %); the head
does turn round within 3 s in 932 of them (57 %), and in 599 it then goes 1 m further. Whatever the sentence says, 7,332
windows (19 %) turn round within 3 s and 4,462 then walk on; 3,572 of the 7,332 say "turns left" or "right". So the
motion is in Nymeria, with pictures; what is rare is the wording.

**The first test, read again** (the stored walks of 15 Dec; 107 starts with X behind): 37 turn round within 3 s, but the
other 70 turn 72 degrees in the median, and X comes within 40 degrees of the view direction in 62 of the 107 walks
(base sentence: 21). Seven arrive mostly for lack of time: the turn is done at 2.1 s in the median, X is then 4.4 m away,
and a walk covers 3.5 m in 8 s; of the 37, 28 end 0.5 m or more nearer to X. Yardstick: with the base sentence and X in
the first view, 30 of 67 arrive in 8 s but 13 by 5 s. What does fall short is the turn rate, 35 % for the 57 % of
Nymeria's own such sentences; and the view matters: 24 of 48 turn with X at 135 to 180 degrees, 13 of 59 at 90 to 135.

**Why the three earlier attempts gave no gain** (from the notes above): HumanML3D without a picture and with the head path
hidden made the pelvis slightly worse; with the head path given it was level; motions placed into recorded frames brought
no gain. All three were with the earlier two-model chain, and none was scored on turning.

**Reading.** Turning data is probably not what is missing. Cheapest first: (A) no training: "C turns around." alone; the
sentence switched to "C walks towards the X." once the walker has turned 120 degrees; walks of 10 s; two more seeds.
(B) Nymeria's own turn sentences shown five times as often, steerv1 continued for 20,000 steps, with a control. (C)
HumanML3D turning motions without a picture, which needs a "no picture" input in `gray/steer.py` that does not exist:
only if (B) shows a gain.

## The two papers' tables with our rows (16 Dec 2026, `tables/`; an agent on the workstation's CPU, no model run)

The supervisor asked for "the full table to compare with baselines" for the meeting of 17 Dec; the owner's reading: the
tables of the UniEgoMotion paper (arXiv 2508.01126, Tables 1 and 2) and of the EgoPriMo paper (arXiv 2606.08495,
Tables I, II and IV), with every measure they report also reported for ours. The tables, with the source of every
number, are in `tables/tables.md` (the page's view "Tables" shows them without the source column); `tables/build_tables.py`
writes both. Cells that could be computed from stored predictions with code on the workstation were computed
(`tables/uem_columns.py`, `egoprimo_table1.py`, `fore_rest.py`).

**What is filled.** UniEgoMotion's layout: head rotation and translation error, joint error (plain, with a fit per frame,
hands), foot slide and foot contact, for the three tasks: on its Ego-Exo4D validation clips for UniEgoMotion as released
(our scoring reproduces its printed row within 0.002 m) and the earlier chains trained on that data; on our 3,663
held-out Nymeria clips for steerv1, steerv2, our EgoPriMo reimplementation, `uem-mix-v1` and `ee-v2`. EgoPriMo's layout:
its four reconstruction measures by its own definitions, and joint errors, "in the air" and foot slide for generation
and forecasting.

**What the paper's own definition changes.** EgoPriMo's reconstruction joint error (17.60 cm) is after one similarity fit
over the whole sequence. By that definition steerv1 scores 9.3 cm and our EgoPriMo reimplementation 9.3 cm on our clips
(pelvis error after matching the first frame: 12.7 and 8.5 cm, paper 42.6). Until now our unfitted 13.1 cm stood beside
the 17.60. The clips are not the paper's (its split is not published), and ours are given the head path.

**What is not filled, and why.**

- Semantic similarity and FID: filled on the evening of 16 Dec (next section), except for the rows whose prediction files
  are on Viper (`uem-mix-v1`, `ee-v3`, `ee-v2` on Nymeria).
- Foot slide, foot contact and "in the air" on Nymeria mean nothing yet: by our Nymeria conversion the recorded bodies
  themselves are "in the air" in 38 % of frames (Ego-Exo4D: 13 %) and 12 cm from the floor. The floor of the conversion
  is off; to be repaired before these columns are shown as results.
- steerv1, steerv2 and our EgoPriMo on Ego-Exo4D: not run; the image features they read do not exist for those clips.
- UniEgoMotion as released on Nymeria: not run (three sampling jobs and one scoring job).
- `uem-mix-v1` and `ee-v3` on Ego-Exo4D, some columns: the metric files are on Viper.
- `uem-text-v1`: training; scored by the queued jobs.
- What EgoPriMo's "Air" and "Slide" are, which seconds it scores and whether its generation error is fitted is not in
  the paper; ours follow UniEgoMotion's script. The released UniEgoMotion scores 0.129 / 2.87 there, the paper prints
  0.055 / 1.84 for its retraining.

**Disagreements the agent found between notes, page and files** (to settle; none changes a conclusion): `uem-mix-v1`
forecasting 2 to 8 s is 72.7 cm in the file and was 73.1 in STATUS (corrected); `ee-v2` forecasting 2 to 8 s is 65.6 in
the notes and 65.3 with clips that end early handled; our EgoPriMo has two sets of numbers (13.1 / 61.4 / 46.4 from the
scoring of 10 Dec, in a file; 10.4 / 66.1 / 28.9 from its own evaluation, on the page and in STATUS, with no file on the
workstation); "steerv2" names two trainings; 250 of the 3,663 clips end before 8 s; in the stored single-window files
holding the last pose from 5 s on scores lower (49.6 / 39.7 cm) than chaining two windows (50.6 / 41.5).

### Semantic similarity and FID for our rows (16 Dec 2026, evening; `tables/semantic.py`, workstation GPU)

The two measures both papers report in the feature space of TMR, a text-and-motion model. With the owner's yes the
published TMR model was fetched (github.com/Mathux/TMR, `tmr_humanml3d_guoh3dfeats`, 120 MB, checksum as published) and
set up as UniEgoMotion's README says (github.com/nv-tlabs/stmc), in `local/stmc/` on the workstation; the three small
packages its loader needs are in a folder of their own there, no environment was changed. `tables/semantic.py` follows
UniEgoMotion's `eval/compute_semantic_metrics.py` line by line and keeps the embeddings.

**Check.** UniEgoMotion as released on its 4,405 validation clips: 0.918 / 0.028 (reconstruction), 0.849 / 0.047
(forecasting), 0.817 / 0.044 (generation); its paper prints 0.918 / 0.027, 0.849 / 0.047, 0.817 / 0.043.

| | reconstruction: similarity / FID | forecasting | generation |
|---|---:|---:|---:|
| **Ego-Exo4D validation, 4,405 clips** | | | |
| UniEgoMotion as released | 0.918 / 0.028 | 0.849 / 0.047 | 0.817 / 0.044 |
| our earlier chain trained on that data (`ee-v2`) | 0.889 / 0.070 | 0.847 / 0.075 | 0.812 / 0.079 |
| **held-out Nymeria, 3,663 clips** | | | |
| steerv1 | 0.861 / 0.227 | 0.810 / 0.310 | 0.779 / 0.391 |
| steerv2 (the training in use) | 0.870 / 0.156 | 0.819 / 0.196 | 0.791 / 0.233 |
| steerv2, first training | 0.863 / 0.212 | 0.813 / 0.271 | 0.784 / 0.320 |
| our EgoPriMo reimplementation | 0.880 / 0.110 | 0.832 / 0.114 | 0.797 / 0.120 |
| EgoPriMo as printed in its paper (its own Nymeria clips) | not reported | 0.860 / 0.029 | 0.855 / 0.032 |

Reading. The similarity of our rows is in the range the papers print (0.78 to 0.88 for their 0.82 to 0.92). The FID is
not: steerv1's motions lie 0.23 to 0.39 from the recorded ones, our EgoPriMo's 0.11 to 0.12, the paper's EgoPriMo 0.03,
UniEgoMotion on its own data 0.03 to 0.05. Within ours the order is the reverse of the joint errors: steerv1 has the
lowest joint error and the highest FID, steerv2 is better on FID than steerv1 in every task. What this FID sees is not
known yet. Candidates, none tested: the steer models' bodies are made at 15 frames a second and exported at 10, in two
chained windows; all our rows have the average body shape and flat hands; steerv1's body is drawn in 4 steps with little
noise, which may make motions more alike than recorded ones; the Nymeria clips are few (3,663) and FID needs many
samples; and the floor of our Nymeria conversion is off, which the features see as height. The paper's own numbers are
on its own clips, and that its "M-FID" and "SemSim" are these two is our assumption.

Three checks, same evening:

- **Sample size is not the cause.** Two halves of the recorded clips against each other: FID 0.010 on Nymeria, 0.008 on
  Ego-Exo4D (5 random splits each). Half of steerv1's clips against the other half of the recorded ones: 0.231.
- **For scale:** the recorded Nymeria clips against the recorded Ego-Exo4D clips: 0.327. steerv1's clips against our
  EgoPriMo's on the same Nymeria clips: 0.082.
- **Our body representation alone costs 0.056** on Ego-Exo4D: the recorded bodies through our decoder (average body
  shape, flat hands, our 36 numbers per frame), no model, score similarity 0.967 and FID 0.056. That is already twice
  UniEgoMotion's 0.028; the chain trained there (`ee-v2`, 0.070) sits just above this floor. The same check on Nymeria
  needs its decoder-only file, which is not stored.

So on Ego-Exo4D the gap to the papers' FID is mostly the representation; on Nymeria steerv1's 0.23 to 0.39 is far above
any such floor and is the model's (or the export's of its two chained windows): open, in BACKLOG.md.

### Why our FID is high: the body decoder, and the reduced noise (16 Dec 2026, evening)

The owner's question: would training with HumanML3D lower the FID, and why is ours worse? Three files scored on the same
3,663 held-out Nymeria clips, reconstruction, no training and no new sampling (workstation; `tables/semantic.py`,
`tables/fid_why.py`, `gray/steer_as_uem.py write --codec`):

| against the recorded clips | similarity | FID |
|---|---:|---:|
| two halves of the recorded clips against each other | | 0.010 |
| the recorded bodies with the average body shape | 0.993 | 0.021 |
| the recorded bodies, joints smoothed over 0.3 s | 1.000 | 0.000 |
| **the recorded bodies through our decoder, no model** | 0.953 | **0.094** |
| the same, smoothed | 0.953 | 0.093 |
| the same, written with the recorded person's shape | 0.964 | 0.058 |
| our EgoPriMo reimplementation (50 steps) | 0.880 | 0.110 |
| **steerv1, 20 steps, full noise** (stored export of 8 Dec) | 0.868 | **0.126** |
| steerv2, 4 steps, reduced noise (the tables' row) | 0.870 | 0.156 |
| steerv1, 4 steps, reduced noise (the tables' row) | 0.861 | 0.227 |
| the papers: EgoPriMo on its Nymeria clips; UniEgoMotion on Ego-Exo4D | | 0.03 |

1. **Our body decoder costs 0.094 before any model.** Every body we write out is 36 numbers per frame decoded by the frozen
   motion autoencoder taken from STEER, then written as SMPL-X with the average shape. The recorded bodies sent through
   exactly that path (`--codec`: the stored latents of the recorded body, the same two windows, the same export) lie 0.094
   from themselves. Our EgoPriMo uses the same decoder and export and sits just above (0.110). No model of ours can score
   below this floor, and the floor alone is three times the papers' numbers.
2. **What in the decoder path it is: the body shape, 0.036, and the autoencoder, 0.058.** We write every body with the
   average shape. UniEgoMotion's own code does not: it writes its predictions with the shape of the recorded person
   (`dataset/ee4d_motion_dataset.py` takes `betas` from the recorded sequence). The decoder-only file written that way
   (`--shape recorded`, new) scores 0.058 for 0.094, similarity 0.964 for 0.953. (The recorded bodies given the average
   shape, nothing else changed, lie 0.021 from themselves: the features' retargeting to one skeleton does not remove the
   shape.) Not jitter and not smoothness: smoothing changes nothing (0.094 to 0.093; the measure does not see that band at
   all, 0.000 on the recorded clips). Of the 0.094, 0.054 is a shift of the mean feature and 0.039 the spreads; the decoded
   set is a little less varied (total variance 0.69 for 0.73) and the decoded joints move a little more (about the pelvis
   0.165 m/s for 0.152 recorded, acceleration 1.40 for 1.17 m/s²).
3. **The reduced noise costs steerv1 another 0.10.** The steer rows of the tables are drawn with 4 steps and reduced starting
   noise (head 0.5, body 0.3), the planner's setting, chosen because it gives the lowest joint error. With 20 steps and
   full noise the FID is 0.126 for 0.227, the similarity 0.868 for 0.861, and the joint error 13.8 / 7.4 cm for 13.1 / 6.9.
   From the joints: with reduced noise the limbs move 28 % less than recorded (0.109 m/s about the pelvis for 0.152); with
   full noise as much as recorded (0.168) but shakier (acceleration 2.00 for 1.17 m/s²). Our EgoPriMo: 0.154 and 1.34.
4. **What is left for the model:** 0.126 - 0.094 = 0.03 for steerv1 with full noise, 0.016 for our EgoPriMo (differences of
   FIDs, not exact shares). That is the size of the papers' whole FID.
5. **The same path also costs joint error before any model.** The decoder-only file by UniEgoMotion's script: MPJPE 6.2 cm,
   3.1 cm after the fit per frame, head 7.2 cm, wrists 8.9 cm, head rotation 0.39 (steerv1's row: 13.1 / 6.9 / 7.1 / 26.8 /
   0.53). On Ego-Exo4D the same check gave 3.7 cm (27 Nov). Where the 6.2 cm come from (joints only, own script): written
   with the recorded shape it is 5.4 cm, and about the pelvis 3.0 cm for 5.2; the pelvis itself is 4.2 cm from the recorded
   one (median 2.8) with either shape. Not a shift in time: one frame earlier or later gives 7.2 cm. Why the pelvis is 4 cm
   off on Nymeria is not known (the root channels of the autoencoder, or our track against the converted clip).

So the answer to the question: no. FID here is the distance between our predicted clips and the recorded clips of the same
held-out set; more training data of another kind moves neither the decoder's floor nor the sampling. HumanML3D was closed
the same day with the counts (BACKLOG.md).

Open, in order of what it would buy, none of it training: (a) our rows written with the recorded person's shape, as
UniEgoMotion's code writes its own (0.036 of FID and about 1 cm of joint error on the decoder-only file); (b) the steer
rows also drawn with full noise in all three tasks (the stored full-noise export has reconstruction only over the whole
clip; generation and forecasting end at 5 s there), steerv2 likewise; (c) the pelvis that is 4 cm off before any model;
(d) the decoder: 0.058 that only another body representation, or a retrained autoencoder, removes. (a) and (b) mean
writing the prediction files again and scoring them: asked of the owner, since it runs for hours on the workstation.

## The night of 16 to 17 Dec: our rows written again, the tables' open cells filled (17 Dec 2026, workstation and Viper; `tables/uem_columns.py`, `foot_floor.py`, `stand_still.py`)

The owner, on the evening of 16 Dec: run as much as possible overnight, and for the held items go with the stated
assumptions. This section is what ran for the tables and what the rows say; the steer model on Ego-Exo4D and the three
held items have sections of their own below. Everything is on the 3,663 held-out Nymeria clips of 8 s that have a sentence
unless said, one sample per clip, one training per model.

**What ran.**

- Workstation, 22:11 to 02:13, one process at a time under a 24 GB cap (`local/night_shape.sh`, `night_rest.sh`,
  `night_after.sh`, `night_late.sh`; logs `local/data/runs/night-*.log`): steerv1, steerv2 (the training in use,
  `steerv2-expect80`) and our EgoPriMo reimplementation written again with the recorded person's shape (`--shape recorded`;
  `gray/egoprimo_as_uem.py` got the option), the two steer models once as the planner draws (4 steps, starting noise 0.5 for
  the head path and 0.3 for the body) and once with 20 steps and full noise, all three tasks over 8 s by chaining two
  windows. On each folder UniEgoMotion's metric script, `tables/semantic.py` and `tables/foot_floor.py`. The first steerv2
  training (9 Dec) was left out for time.
- Viper: `uem-text-v1` finished its training (job 14193335, 22:09 to 22:54, 785,400 steps) and was scored with the sentence
  and with it withheld (14193336 to 14193343, done 02:05). UniEgoMotion as released ran on the Nymeria clips (14205370 to
  14205373, done 02:02): the public checkpoint, our Nymeria clips in its format, its own Ego-Exo4D statistics
  (`/ptmp/enazaren/uem/nymeria-ee4dstats`). The prediction files were copied to the workstation for the measures the
  cluster does not have.
- Workstation, 02:07 to 06:36: similarity, FID and the floor measures of those three folders; on the CPU the EgoPriMo
  paper's reconstruction measures for ten folders (`tables/egoprimo_table1.py`, which now takes a separate file of
  recorded bodies and a clip list) and a reference row of a body that holds its starting pose (`tables/stand_still.py`),
  on Nymeria and on Ego-Exo4D.
- What went wrong in the running, for the record: the similarity scorer and UniEgoMotion's metric script are bound by the
  processor even on the GPU, and each takes every core unless told otherwise. My scoring batch held the shared GPU lock
  from 02:15 to 03:30 where 40 minutes were planned, and four CPU runs started side by side between 03:20 and 04:27
  slowed each other tenfold and the agents' GPU walks with them. From 04:27 they ran as two queues with 6 threads each.
  The cost: of the held items' runs, four variant walks of the sentence chooser and five of the six box walks did not
  get their turn before 06:30.
- `tables/uem_columns.py` now gathers every number of our rows into `uem_columns.json` (metric files, forecasting over the
  seconds not given, similarity and FID, floor per clip, the EgoPriMo paper's measures); `tables/build_tables.py` reads the
  rows from it and no longer has them typed in. The rows as first written, with the average body shape, are kept in a group
  of their own in `tables/tables.md`; the page shows the new ones.

<!-- night17: the four tables below are printed by a script from tables/uem_columns.json -->
Table 1. Joint error in cm, plain / after a fit per frame.

| | reconstruction | forecasting, 2 to 4 s | generation, 0 to 2 s | generation, all 8 s | head error, head path given |
|---|---:|---:|---:|---:|---:|
| steerv1, as the planner draws | 12.6 / 6.5 | 19.5 / 7.4 | 22.7 / 7.6 | 50.5 / 7.9 | 6.4 |
| steerv1, 20 steps, full noise | 13.5 / 7.1 | 23.2 / 8.2 | 26.6 / 8.5 | 60.9 / 9.0 | 7.0 |
| steerv2, as the planner draws | 13.2 / 6.6 | 20.3 / 7.6 | 23.1 / 7.8 | 51.4 / 8.4 | 7.7 |
| steerv2, 20 steps, full noise | 14.1 / 7.2 | 24.0 / 8.4 | 27.1 / 8.6 | 61.3 / 9.1 | 8.5 |
| our EgoPriMo reimplementation | 12.9 / 6.7 | 23.1 / 8.1 | 30.4 / 8.7 | 61.3 / 8.9 | 6.9 |
| UniEgoMotion with a sentence (`uem-text-v1`) | 13.5 / 6.8 | 31.3 / 8.8 | 40.6 / 8.9 | 79.1 / 9.2 | 6.3 |
| the same, sentence withheld | 14.9 / 7.7 | 39.0 / 10.4 | 57.7 / 11.0 | 106.8 / 11.1 | 6.2 |
| UniEgoMotion retrained, no text (`uem-mix-v1`) | 18.9 / 7.9 | 39.3 / 10.6 | 58.0 / 10.9 | 106.0 / 11.0 | 12.7 |
| UniEgoMotion as released | 23.4 / 9.6 | 43.2 / 11.0 | 46.5 / 10.7 | 84.9 / 10.7 | 15.5 |
| chain trained on Ego-Exo4D (`ee-v2`) | 19.8 / 10.3 | 35.5 / 10.7 | 37.3 / 10.7 | 77.2 / 10.9 | 13.0 |
| a body that holds its starting pose (recorded; no model) |  | 19.7 / 4.6 | 18.5 / 4.4 | 52.1 / 6.4 |  |

Table 2. FID and semantic similarity (TMR), reconstruction / forecasting / generation.

| | FID | similarity |
|---|---:|---:|
| steerv1, as the planner draws | 0.193 / 0.278 / 0.358 | 0.870 / 0.819 / 0.788 |
| steerv1, 20 steps, full noise | 0.092 / 0.106 / 0.110 | 0.876 / 0.825 / 0.797 |
| steerv2, as the planner draws | 0.125 / 0.166 / 0.201 | 0.879 / 0.827 / 0.799 |
| steerv2, 20 steps, full noise | 0.110 / 0.128 / 0.131 | 0.872 / 0.821 / 0.795 |
| our EgoPriMo reimplementation | 0.078 / 0.081 / 0.087 | 0.889 / 0.840 / 0.805 |
| UniEgoMotion with a sentence (`uem-text-v1`) | 0.030 / 0.046 / 0.034 | 0.892 / 0.809 / 0.787 |
| the same, sentence withheld | 0.034 / 0.071 / 0.046 | 0.861 / 0.739 / 0.674 |
| UniEgoMotion retrained, no text (`uem-mix-v1`) | 0.057 / 0.108 / 0.089 | 0.847 / 0.724 / 0.667 |
| UniEgoMotion as released | 0.345 / 0.398 / 0.441 | 0.753 / 0.680 / 0.634 |
| chain trained on Ego-Exo4D (`ee-v2`) | 0.251 / 0.272 / 0.291 | 0.753 / 0.702 / 0.663 |
| a body that holds its starting pose (recorded; no model) | n/a / 0.090 / 0.290 | n/a / 0.899 / 0.824 |

Table 3. The foot measures with a floor per clip, and in brackets with the floor as stored: reconstruction / generation.

| | foot slide | foot contact, cm | off the floor, % of frames |
|---|---:|---:|---:|
| the recorded bodies | 2.11 (0.86) | 3.8 (12.3) | 14 (38) |
| steerv1, as the planner draws | 2.68 (1.87) / 2.63 (1.65) | 4.0 (12.9) / 4.0 (12.6) | 12 (38) / 11 (38) |
| steerv1, 20 steps, full noise | 3.58 (2.49) / 4.31 (2.81) | 4.2 (13.2) / 4.7 (13.6) | 20 (45) / 23 (48) |
| steerv2, as the planner draws | 3.22 (2.31) / 3.70 (2.28) | 4.1 (13.2) / 4.1 (13.0) | 18 (44) / 18 (45) |
| steerv2, 20 steps, full noise | 4.44 (3.21) / 5.48 (3.59) | 4.3 (13.5) / 5.3 (14.2) | 23 (48) / 30 (53) |
| our EgoPriMo reimplementation | 1.42 (0.88) / 4.12 (2.38) | 4.3 (13.4) / 6.1 (14.2) | 23 (48) / 29 (48) |
| UniEgoMotion with a sentence (`uem-text-v1`) | 4.30 (0.86) / 6.30 (0.65) | 6.2 (12.5) / 16.0 (12.5) | 25 (38) / 31 (41) |
| the same, sentence withheld | 4.87 (0.96) / 5.84 (0.81) | 6.7 (12.3) / 21.8 (15.4) | 26 (36) / 30 (36) |
| UniEgoMotion retrained, no text (`uem-mix-v1`) | 3.62 (1.01) / 7.00 (1.71) | 8.4 (15.2) / 23.3 (16.4) | 40 (53) / 28 (35) |
| UniEgoMotion as released | 10.34 (2.55) / 9.05 (2.89) | 9.4 (5.8) / 11.4 (2.1) | 13 (29) / 9 (11) |
| chain trained on Ego-Exo4D (`ee-v2`) | 14.84 (8.37) / 16.38 (10.30) | 10.3 (14.2) / 10.6 (14.3) | 27 (42) / 25 (38) |
| a body that holds its starting pose (recorded; no model) | 0.00 (0.00) | 4.0 (12.2) | 14 (38) |

Table 4. Reconstruction by the EgoPriMo paper's definitions, cm (the paper, on its own clips: EgoPriMo 17.6 / 7.5 / 42.6 / 81.0, its UniEgoMotion 38.9 / 11.1 / 106.3 / 182.3).

| | joint error after one fit per clip | after a fit per frame | pelvis after matching the first frame: mean | at the clip's end |
|---|---:|---:|---:|---:|
| steerv1, as the planner draws | 8.9 | 6.5 | 12.7 | 15.2 |
| steerv1, 20 steps, full noise | 10.1 | 7.1 | 14.3 | 17.2 |
| steerv2, as the planner draws | 9.3 | 6.6 | 13.6 | 16.0 |
| steerv2, 20 steps, full noise | 10.3 | 7.2 | 14.2 | 16.9 |
| our EgoPriMo reimplementation | 8.9 | 6.7 | 8.5 | 11.4 |
| UniEgoMotion with a sentence (`uem-text-v1`) | 9.0 | 6.8 | 8.4 | 12.3 |
| the same, sentence withheld | 9.9 | 7.7 | 8.6 | 12.5 |
| UniEgoMotion retrained, no text (`uem-mix-v1`) | 11.3 | 7.9 | 12.7 | 22.0 |
| UniEgoMotion as released | 12.9 | 9.6 | 12.7 | 21.1 |
| chain trained on Ego-Exo4D (`ee-v2`) | 13.4 | 10.3 | 16.9 | 20.4 |
<!-- /night17 -->

**1. Joint error: ours is ahead in every task, and the lead grows with what is left to the model.** Against UniEgoMotion
given the same sentence (`uem-text-v1`: its released code with a text input added, trained by us on Nymeria only) ours is
0.9 cm ahead in reconstruction, 11.8 cm in forecasting over 2 to 4 s and 17.9 cm in generation over 0 to 2 s; after the fit
per frame 0.3, 1.4 and 1.3 cm. Our EgoPriMo reimplementation is level with steerv1 in reconstruction (12.9) and behind in
forecasting (23.1) and generation (30.4); the EgoPriMo paper prints 17.6 cm after one fit per sequence on its own clips,
by which definition ours scores 8.9 (table 4).

- *The body shape* is worth half a centimetre: steerv1 13.1 → 12.6 cm (6.9 → 6.5 after the fit, head 7.1 → 6.4), steerv2
  13.4 → 13.2, our EgoPriMo 13.1 → 12.9.
- *The sentence* is worth 17 cm to UniEgoMotion in generation (57.7 → 40.6, the same model with the sentence withheld and
  given), 8 cm in forecasting (39.0 → 31.3) and 1.4 cm in reconstruction; in similarity 0.674 → 0.787 in generation
  and 0.739 → 0.809 in forecasting, with the FID nearly unchanged (0.046 → 0.034, 0.071 → 0.046). Without it the model is where the retrained one
  without text is (`uem-mix-v1`: 39.3 and 58.0), except in reconstruction, where the Nymeria-only model keeps the given
  head path (6.2 cm) and the mixed one does not (12.7 cm).
- *The released model*, never trained on Nymeria: 23.4 cm in reconstruction (10.0 on its own Ego-Exo4D clips), and 46.5 cm
  in generation, which is better than both of our retrained ones without text (58). It moves little.
- *Not moving scores well.* A body that holds the recorded starting pose for the whole clip scores 18.5 cm over 0 to
  2 s: below every model, ours included (22.7). Over all 8 s it scores 52.1; ours 50.5, UniEgoMotion with the
  sentence 79.1. In forecasting, the pose at 2 s held scores 19.7 cm over 2 to 4 s (ours 19.5) and 44.2 over the 6 s not given (ours 41.3). The held pose is the recorded one, which no model is given, so its error after the fit
  (4.4 cm over 2 s) is not attainable; but the plain error says what the 2 s window measures: mostly how far a body has
  gone somewhere else. Generation over 2 s does not show that a model generates something better than standing.
  The similarity column rewards it as well: 0.824 in generation, above every model's (0.79 to 0.81), and 0.899 in
  forecasting. FID does not: 0.290 in generation, worse than every model's except steerv1 as the planner draws (0.358),
  which by this measure is further from the recorded motion than a frozen pose; 0.090 in forecasting.
- *Full noise* costs steerv1 1 cm in reconstruction and 4 cm in forecasting and generation, steerv2 the same.

**2. FID: UniEgoMotion given the sentence is at 0.03, a third of ours and below what our decoder alone costs.** Its FID is
0.030 / 0.046 / 0.034 (reconstruction / forecasting / generation), the level the two papers print on their own clips
(UniEgoMotion 0.027 on Ego-Exo4D, EgoPriMo 0.029 and 0.032 on Nymeria). Ours with full noise: steerv1 0.092 / 0.106 / 0.110,
steerv2 0.110 / 0.128 / 0.131, our EgoPriMo 0.078 / 0.081 / 0.087. The recorded bodies through our decoder, no model, score
0.058, so with this body decoder no row of ours can reach 0.03, whatever the model. That is now the reason our FID is
higher than a baseline's on the same clips; yesterday's two repairable causes are repaired:

- *the shape*: steerv1 as the planner draws 0.227 → 0.193, steerv2 0.156 → 0.125, our EgoPriMo 0.110 → 0.078;
- *the noise*: steerv1 0.193 → 0.092 in reconstruction, 0.278 → 0.106 in forecasting, 0.358 → 0.110 in generation; steerv2
  less (0.125 → 0.110, 0.166 → 0.128, 0.201 → 0.131).

Similarity is level between ours and UniEgoMotion with the sentence (0.87 to 0.89 / 0.82 to 0.84 / 0.79 to 0.81 against
0.892 / 0.809 / 0.787); the retrained one without text is far lower in forecasting and generation (0.724, 0.667), the
released one lower still.

**3. The foot measures with a floor per clip.** Our conversion of Nymeria stores one floor height per 60 s of recording;
against it the recorded bodies themselves were "in the air" in 38 % of the frames (16 Dec). `tables/foot_floor.py` takes
the floor per clip from the recorded body (5th percentile of its lowest point, plus 2.9 cm, where Ego-Exo4D's floor lies by
the same rule) and uses UniEgoMotion's own three functions. The recorded bodies then score foot slide 2.11, contact 3.8 cm
and 14 % off the floor (Ego-Exo4D's: 4.36, 3.1 cm, 13 %), so the columns mean something again.

- Ours, with the person's shape, stand like the recorded bodies in reconstruction: contact 4.0 to 4.3 cm, slide 2.7 to 4.4
  (our EgoPriMo 1.4), off the floor 12 to 23 %. More noise, more sliding and more frames off the floor.
- The rows as first written slide about four times as much by the same measure (steerv1 10.4 for 2.7): a body of the average
  size hung from the recorded head has its feet in the floor or above it. The shape matters more here than for FID.
- The UniEgoMotion models trained on our conversion learned its floor: against the stored floor `uem-text-v1` slides 0.86,
  exactly as the recorded bodies do there, and against the clip's floor 4.3 with 6.2 cm of contact distance in
  reconstruction and 16 cm in generation. The released model stands on the stored floor (2.1 cm from it in generation,
  11.4 cm from the clip's floor). So for a generated body that is not hung from the recorded head the per-clip floor is
  the wrong reference, and the stored floor is wrong for everything else: the foot columns of the UniEgoMotion rows in
  generation and forecasting are not comparable with ours. Both values are in the table above; `tables.md` prints the
  per-clip ones and says so.
- Left: a clip on stairs has no single floor; the conversion still writes the 60 s floor into the training data.

**4. By the EgoPriMo paper's definitions** (one fit per sequence; the pelvis after matching the first frame): steerv1 8.9 cm
and UniEgoMotion with the sentence 9.0, where the paper prints 17.6 for EgoPriMo and 38.9 for its retrained UniEgoMotion on
its own clips. The pelvis columns show a weakness of ours: UniEgoMotion with the sentence keeps the pelvis within 8.4 cm
(12.3 at the end of the clip), steerv1 within 12.7 (15.2), although both are given the head path and follow it equally
(6.3 and 6.4 cm). Our EgoPriMo, with the same decoder as steerv1, was at 8.5 with the average shape (8.5 now), so it
is not the decoder alone; the steer rows join two windows of 5 s for the 8 s, which is the first thing to look at. Not
looked into.

**5. The pelvis of the decoder-only file** (asked 16 Dec: why is it 4 cm off before any model?). The offset is vertical
only: 0.0 cm sideways, 3.8 cm up or down, on average 2.9 cm too high, with 3.6 cm of spread within a recording. The pelvis
height is not in the four root channels we write; the frozen autoencoder gives it back from its 32 latents. Hanging the
body from the camera instead (the head joint where the camera pose puts it, one shift per clip or per frame) does not
help: joint error 5.3 → 5.6 cm on 400 clips, pelvis still 3.6 cm off. So it is the decoder's own height error, part of the
0.058, not an offset of the export.

**The short form** (asked by the owner on 17 Dec: "way too much; our numbers clearly against the baselines for different
tasks"). `tables/compact.py` writes `tables/summary.md` and the top of the page's view "Tables": one table with joint error
and FID of the three tasks side by side, ours marked, for Nymeria and for Ego-Exo4D; then one table per task with the
error after a fit, the similarity and the other printed baselines; the papers' full layouts are folded under them.

**Three tables** (the owner, 17 Dec, after the short form: "make 3 tables for all 3 tasks; take all the metrics of the paper and
add the numbers the papers report; then ours, steerv1 or steerv2, whatever we have; we don't need so many rows").
`tables/three.py` writes `tables/three.md` and the page's view "Tables": per task one table whose columns are every measure
the two papers report, whose rows are the methods each paper prints, block by block, and one row of ours under each
block in that paper's definitions (on Ego-Exo4D steerv1's network trained there, on Nymeria steerv1; as the planner
draws, the full-noise numbers in the line under the table). The short form and the full layouts are in a fold.

**What the tables now hold, and what they do not.** Every measure of both papers for our rows on Nymeria, in both
samplings, with the person's shape; UniEgoMotion as released, retrained without text and with a sentence (given and
withheld) on the same clips; the earlier chain. On Ego-Exo4D: UniEgoMotion as released, `uem-mix-v1`, `ee-v2`, `ee-v3`
with all columns (the last two cells were filled from the files copied from Viper), and the steer model trained there
(next section). Not there: anything on the EgoPriMo paper's own clips (not published); a second sample or seed anywhere;
the chain of `head-v5` and `motion-v1` in this format; `uem-text-v1` in the Replica apartments.

Limits. One sample per clip and one training per row: differences of a few millimetres or of 0.01 in FID are not findings.
UniEgoMotion with the sentence reads the sentence under way at the first frame, ours the one begun last before the clip
(on these clips mostly the same sentence, not checked clip by clip). The clips are the 3,663 of 4,909 that have a
sentence; the UniEgoMotion rows are the same clips taken out of files that hold all 4,909. The hold-the-pose row uses the
recorded pose.

## steerv1's model on Ego-Exo4D, scored on UniEgoMotion's own clips (17 Dec 2026, `gray/steer_ee.py`, `jobs/steer_ee.sbatch`, Viper)

For the supervisor's "reuse the EgoForce setup and try to get numbers to compare with them on reconstruction" (item 9),
and for the rows the tables could not fill: steerv1 and steerv2 are trained on Nymeria with sentences and had no number
on the UniEgoMotion paper's own data. Started the night of 16 Dec on the assumptions stated to the owner and not yet
answered: no wrists as input (EgoForce is given them), no text (the data has none), UniEgoMotion's protocol (its 4,405
validation clips of 8 s, its scorer) and not EgoForce's whole sequences. Written by an agent, reviewed and submitted by
the main session.

**The model.** steerv1's network (8 layers, width 512, 27.8 M weights) with one window of 8 s (120 frames at 15 a second)
in place of 5 s, trained on EE4D-Motion in our body format (36 numbers per frame; `gray/ee4d.py`): 275,478 training
windows; a quarter of the validation clips are shorter than 8 s, their missing frames are masked. It is shown the first
N frames of the window, N = 1, all, or 2 to 96, so one training gives generation, reconstruction and forecasting.
`steer-ee-v1` reads UniEgoMotion's own DINOv2 class token per frame; `steer-ee-dino3` what steerv1 reads on Nymeria,
DINOv3 of the pinhole view with its 7 × 7 grid of the last seen frame (27.1 M weights). Those features do exist for
Ego-Exo4D on Viper; the tables' note that they do not was out of date. 80,000 steps each, batch 128, learning rate 2e-4,
about two hours on one GPU as chained one-hour jobs (14206137 to 14206140, 14206145 to 14206148; tests 14205797, 14205798).
At the end, from one frame, its head path is 35 cm from the recorded one where not moving is 27 cm (1,024 held-out
windows): in this data people mostly stay in place.

**Scoring.** Written out like our Nymeria rows (`python -m gray.steer_ee write`: through the frozen decoder, the recorded
person's shape, flat hands), once with 20 steps and full noise and once as the planner draws (4 steps, starting noise 0.5
and 0.3), then UniEgoMotion's script on Viper (14206141 to 14206144, 14206149 to 14206152) and `tables/semantic.py` on the
workstation. Check before training: the recorded bodies through the same export score 3.8 cm on these clips, as the
earlier chain's decoder-only file did.

Joint error in cm, plain / after a fit per frame; FID and similarity as reconstruction / forecasting / generation.

<!-- ee17: the table below is printed by a script from tables/uem_columns.json -->
| | reconstruction | forecasting, 2 to 4 s | generation, 0 to 2 s | generation, all 8 s | head | foot slide / contact cm, reconstruction | FID | similarity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| UniEgoMotion as its paper prints | 10.0 / 5.3 | 20.6 / 7.1 | 22.6 / 7.0 | | 5.8 | 3.62 / 2.7 | 0.027 / 0.047 / 0.043 | 0.918 / 0.849 / 0.817 |
| UniEgoMotion as released, scored here | 10.0 / 5.3 | 20.5 / 7.0 | 22.5 / 7.0 | 37.6 / 7.4 | 5.8 | 3.58 / 2.7 | 0.028 / 0.047 / 0.044 | 0.918 / 0.849 / 0.817 |
| `steer-ee-v1`, as the planner draws | 9.3 / 5.3 | 15.4 / 6.0 | 17.9 / 6.2 | 28.1 / 6.3 | 4.7 | 7.57 / 3.7 | 0.103 / 0.176 / 0.326 | 0.907 / 0.868 / 0.824 |
| `steer-ee-v1`, 20 steps, full noise | 10.1 / 6.1 | 18.4 / 6.9 | 21.6 / 7.2 | 35.2 / 7.4 | 5.1 | 9.17 / 3.5 | 0.050 / 0.057 / 0.061 | 0.898 / 0.858 / 0.822 |
| `steer-ee-dino3`, as the planner draws | 10.3 / 5.9 | 16.5 / 6.4 | 19.6 / 6.7 | 29.9 / 6.8 | 4.9 | 7.46 / 4.2 | 0.158 / 0.237 / 0.502 | 0.887 / 0.848 / 0.800 |
| `steer-ee-dino3`, 20 steps, full noise | 11.2 / 6.9 | 19.6 / 7.6 | 25.0 / 7.9 | 39.6 / 8.1 | 5.2 | 9.17 / 3.6 | 0.056 / 0.063 / 0.071 | 0.873 / 0.830 / 0.781 |
| our earlier chain `ee-v2` | 10.4 / 6.1 | 19.6 / 7.1 | 21.8 / 7.3 | 35.1 / 7.6 | 6.2 | 11.72 / 5.2 | 0.070 / 0.075 / 0.079 | 0.889 / 0.847 / 0.812 |
| our earlier chain `ee-v3` | 9.9 / 5.7 | 19.3 / 6.9 | 20.3 / 7.1 | 33.7 / 7.5 | 6.2 | 12.14 / 5.3 | 0.069 / 0.074 / 0.076 | 0.899 / 0.851 / 0.817 |
| UniEgoMotion retrained (`uem-mix-v1`) | 17.2 / 6.4 | 26.0 / 8.0 | 26.5 / 7.9 | 46.7 / 8.4 | 14.6 | 5.34 / 5.7 | 0.049 / 0.083 / 0.080 | 0.886 / 0.818 / 0.787 |
| a body that holds its starting pose (recorded; no model) |  | 14.2 / 4.0 | 13.2 / 3.9 | 24.9 / 5.4 |  |  | n/a / 0.056 / 0.212 | n/a / 0.928 / 0.859 |
<!-- /ee17 -->

**What it says.**

- As the planner draws, `steer-ee-v1` is ahead of UniEgoMotion's printed row in joint error in all three tasks on
  UniEgoMotion's own clips: 9.3 for 10.0 cm in reconstruction (5.3 for 5.3 after the fit, head 4.7 for 5.8), 15.4 for 20.6
  in forecasting, 17.9 for 22.6 in generation. With 20 steps and full noise it is level in reconstruction (10.1) and ahead
  in the other two (18.4, 21.6). It is also ahead of both earlier two-model chains trained on this data (10.4 and 9.9;
  19.6 and 19.3; 21.8 and 20.3).
- Behind in the foot columns: slide 7.6 for 3.6 in reconstruction, 3.7 cm from the floor for 2.7; head rotation 0.286 for
  0.260. The earlier chains were at 11.7 and 5.2 cm (they stood 2 cm low with the average shape); the person's shape
  repairs the height, not the sliding.
- DINOv3 of the pinhole view with its grid is no better here than UniEgoMotion's DINOv2 token: 10.3 for 9.3 in
  reconstruction, 16.5 for 15.4, 19.6 for 17.9; FID with full noise 0.056 / 0.063 / 0.071 for 0.050 / 0.057 / 0.061. One training
  each, so the difference of 1 cm is at the edge of what one run shows; it is at least no gain.
- FID and similarity (reconstruction / forecasting / generation). With full noise: FID 0.050 / 0.057 / 0.061
  where UniEgoMotion prints 0.027 / 0.047 / 0.043, similarity 0.898 / 0.858 / 0.822 for its 0.918 / 0.849 / 0.817: behind on FID,
  behind on similarity in reconstruction and level in the other two. As the planner draws the FID is 0.103 / 0.176 /
  0.326: the same trade as on Nymeria, lower joint error for motion that is less like the recorded one. The earlier
  chains: 0.069 to 0.079.
- **Not moving beats every model on the paper's own columns in forecasting and generation.** A body that holds the
  recorded starting pose scores 13.2 cm in generation over 0 to 2 s (UniEgoMotion 22.6, ours 17.9) and 14.2 cm in
  forecasting over 2 to 4 s with the pose at 2 s held (20.6 and 15.4); over the whole 8 s of generation 24.9 cm (37.6 and
  28.1). Its similarity is higher too: 0.859 in generation and 0.928 in forecasting. Only FID tells it apart
  in generation (0.212); in forecasting not even that (0.056). The held pose is the recorded one, which no model is
  given, so the row is not a method; it says that in this data, where people mostly stay in place, the joint-error and
  similarity columns of forecasting and generation cannot tell a good model from none. Our lead there, and the planner
  setting's over full noise, is therefore mostly "moves less". The reconstruction number (9.3 for 10.0) does not have
  this problem: the head path is given and has to be followed.
- Against EgoForce's own table (reconstruction, MPJPE in its protocol: whole sequences, causal, given both wrists):
  EgoForce online 7.3 cm, offline 4.2, UniEgoMotion as it retrained it 9.1. Ours is 9.3 without wrists on 8 s clips with
  the whole head path. That is an anchor, not a ranking; a fair row needs the owner's answers (wrists as input or not,
  its clips or UniEgoMotion's).

Not done: a second training or seed; the wrists as input; steerv2's expected views on this data; the text column (the
data has no sentences). Files: `runs/steer-ee-v1`, `runs/steer-ee-dino3` on Viper (`/ptmp/enazaren/gray/runs/`), their
predictions also in `local/data/ee4d-others/` on the workstation.

## A chooser of sentences above the model: the ceiling, without an API (17 Dec 2026, `replica/chooser.py`, `agent_score.py`, `agent_show.py`, workstation)

For the supervisor's "let the new Astra drive the character" (item 10; with item 6, an agent above the motion model).
No key exists and sending rendered views to an outside service is not approved, so step 1 was built without one: the
harness in which something chooses the sentence while the model walks, and an oracle in the chooser's place that says what
any chooser could get at best. Written and tested on the CPU by an agent (16 Dec), run in the night on the workstation's
GPU; nothing was sent anywhere.

**The harness** (`blind_steer.py --sentences ...`). steerv1 in the Replica loop as before: 216 starts in the 9 test
apartments, a new plan every second from the 2 s just walked. New: every 2 s the chooser is asked for one of five
sentences the model is known to follow (`prompt_score.py`, 15 Dec): "C walks towards the X.", "C turns to the left.",
"C turns to the right.", "C turns around and walks towards the X.", "C walks towards the X and stops in front of it."
The chooser is given the task, the current view and its earlier choices; views and choices are kept per walk
(`<file>_log/`). Walks can now be longer than 8 s (the body is made from more windows). The default walk is unchanged bit
for bit.

**The oracle.** Not an agent: it reads the map and the object's place, which only the test knows. At each choice: head
within 0.8 m of the object: stop. Else it takes the point 1.5 m along the shortest walkable way to the object and looks at
its bearing from the camera: within 30 degrees "walks towards", up to 135 degrees to a side "turns to the left / right",
beyond that "turns around and walks towards". The thresholds are the agent's choice and were not tuned.

**Result** (counts of 216; "behind": the 107 starts with the object more than 90 degrees off at the start; arrives: the
pelvis within 1 m of the object at any time; one draw per start):

| sentence | walk | arrives: all / behind / ahead | still within 1 m at the end | into something |
|---|---:|---:|---:|---:|
| the one fixed sentence ("walks towards") | 8 s | 44 / 3 / 41 | 41 / 3 / 38 | 33 / 21 / 12 |
| the oracle | 8 s | 44 / 8 / 36 | 43 / 7 / 36 | 16 / 8 / 8 |
| the one fixed sentence | 16 s | 90 / 17 / 73 | 60 / 15 / 45 | 65 / 41 / 24 |
| the oracle | 16 s | 121 / 47 / 74 | 107 / 45 / 62 | 35 / 18 / 17 |
| steerv2, the one fixed sentence (stored) | 8 s | 57 / 5 / 52 | 48 / 4 / 44 | 36 / 20 / 16 |

- **In 8 s a perfect chooser brings no more walks to the object** (44 and 44): it gains with the object behind (8 for 3)
  and loses with it ahead (36 for 41), since turning takes the time the walk needed. It halves the walks into something
  (16 for 33).
- **In 16 s it does**: 121 arrive for 90, and with the object behind 47 of 107 for 17. It stays there, too: 107 are still
  within 1 m at the end for 60 (92 walks were told to stop), and 35 walk into something for 65. With the one sentence,
  the second 8 s add arrivals (90 for 44) and collisions alike (65 for 33): the walk goes on past the object.
- **So the ceiling for any chooser with these five sentences is 121 of 216 in 16 s**, 47 of 107 from behind. The rest is
  the motion model: a walk told the right thing every 2 s still does not arrive in 44 % of the starts. Astra, or any
  vision-language model, sees only the view and can at best come near this.
- What the oracle said, 16 s: towards 511, right 435, left 392, stop 257, around 133 of 1,728 choices. Its first choice
  with the object behind: around 48, right 33, left 23, towards 3.

One draw per start; differences under about 10 starts are not findings. The 8 s of the 16 s walks reproduce the 8 s walks
(44 / 8 / 36 and 45 / 3 / 42), so the longer body does not change the walk.

**Not run** (the GPU went to the critic from 05:42; `local/agent_tests.sh` runs what is missing when started again): the
oracle that says "around" at most once, the one that never says it, the oracle on steerv2, the 16 s walk of the first.
**Not built:** the real chooser. `--sentences astra` writes the request (task, view as a picture, earlier choices) to the
walk's folder and sends it only with `--allow-api` and a key in the environment; without those it is a dry run. Open for
the owner: which model "Astra" is (assumed: a vision-language model behind a chat API), a key, and whether rendered
Replica views may be sent out.

Files: `local/replica_env/runs/agent/` (walks, `agent.json`, the choices, two picture sheets); the page's picture is cut
from `steer_every15_seen30_oracle30_16s_sheet.jpg`.

## A critic that picks among drawn plans without seeing a map (17 Dec 2026, `replica/critic.py`, `blind_steer.py --by critic`, workstation)

For "reward fine-tuning (RL) for reaching objects" (item 12, with the list's VGGRPO). Step 0 (16 Dec) had shown the room:
of 8 plans steerv2 draws each second, walking the one the map and the object's place favour gives 78 arrivals of 216 for
58 and 26 walks into something for 36. Step 1 asks whether something that sees no map can pick like that: a critic
trained on the maps of other places, given only the plans at test time. On the assumptions stated to the owner and not
yet answered (maps for reward and scoring only; the first thing trained is a critic). Written and CPU-tested by an agent
on 16 Dec; ran 02:07 to 06:26 as the announced user service `critic-night`, about 88 min of GPU; the main session
reviewed and committed the code.

**Data: 9,529 looks of 8 plans, labelled on maps the test does not use.** 3,905 looks from 511 walks of steerv2-expect80
in the 9 Replica scenes that are not test apartments (1,042 starts made for this), and 5,624 held-out Nymeria moments of 5
homes on their ground maps. Per plan: for each frame of its first 3 s whether a head cannot be there (Replica: a blocked
cell or more than 0.6 m from walkable floor; Nymeria: a blocked cell), and, in Replica only, by how much the walking
distance to the named object has dropped after 2 s. In the collected looks a plan has 4.5 to 5.1 forbidden frames of 45,
about 70 % of plans have none, and the 8 plans of a look differ in that count in 45 % of the looks (Nymeria: 30 %); the
gain differs by 0.08 m within a look.

**The critic** (1.08 M weights). Four variants were fitted, 4,000 steps each, with `hotel_0`, `room_1` and Nymeria's
`Loc_39` held out; the one that ranks best there was fitted again on everything. That is the variant that reads only the
plan's positions and the 7 × 7 DINOv3 grid of the last view. Reading what steerv2's own frame tokens end as made it
worse, so this is a small net beside the model, not a head on it.

| held-out looks | rank correlation with the map's count, among the 8 plans | forbidden frames: the critic's pick / the first plan / the map's pick |
|---|---:|---:|
| Replica, the chosen variant | 0.36 | 3.49 / 4.47 / 2.53 |
| Replica, the variant on the model's tokens | 0.16 | 4.04 / 4.47 / 2.53 |
| Nymeria, the chosen variant | 0.29 | 3.44 / 4.20 / 2.60 |

The gain is predicted weakly: rank correlation 0.21, and its pick gains +0.19 m where the first plan gains +0.16 m and
the best +0.29 m.

**In the loop** (the 216 starts in the 9 test apartments, steerv2-expect80, 8 plans drawn each second, 8 s, one run):

| of 8 plans drawn each second, walked is | into something | within 1 m | still there at the end | object behind (107) | ahead (109) |
|---|---:|---:|---:|---:|---:|
| the first | 36 | 58 | 50 | 5 | 53 |
| the fewest forbidden frames, by the map | 19 | 60 | 53 | 4 | 56 |
| among those, the nearest to the object, by the map | 26 | 78 | 72 | 8 | 70 |
| the critic: the fewest predicted forbidden frames | 24 | 50 | 45 | 4 | 46 |
| the critic: predicted gain minus 0.2 m per predicted forbidden frame | 28 | 67 | 62 | 6 | 61 |

- **Without a map, most of the map's saving in collisions**: 36 → 24, where the map itself gives 19. It walks less doing
  so (3.71 m for 4.03) and arrives less (50 for 58).
- **With the gain in the rule, about half of the map's gain in arrivals**: 58 → 67, ceiling 78, at 28 walks into
  something.
- **The object behind stays out of reach** (4 and 6 of 107): the 8 plans drawn hardly ever hold a turn, as step 0 said.
  That part needs other proposals (another sentence, as the chooser of the section above gives), not a better judge.
- One run: under about 10 of 216 is noise, so only the drop in collisions of the first rule is clearly beyond it. The
  agent's own mark for this step (25 or fewer into something with 55 or more arriving, in one rule) is missed: 24 with
  50, and 28 with 67.

What it means for the item: a judge of plans learned from other places' maps recovers a good part of what the map would
give, with the model untouched, and it is the thing a reward-tuned model would be trained against. Step 2 (tuning the
head path against it, on Viper) waits for the owner's answers on the training scenes and the licence.

Left: one seed; the weight 0.2 was set on two small held-out rooms; the share of the body inside the scene was not
measured on these walks; the critic was not combined with the sentence chooser. Files outside the repository:
`local/data/runs/critic-v1/` (`critic.pt`, `critic.json`), `local/replica_env/runs/critic/` (the plans, 4 GB), the two
walks and `critic_score.json` in `runs/blind/`, logs `local/data/runs/critic-night-{a,b}.log`.

## What kind of thing is walked round? A wardrobe, and two more kinds built (17 Dec 2026, `replica/box_kind.py`, `scan.py`, workstation)

Open since 15 Dec: the cardboard box of 0.4 × 0.4 × 0.9 m drawn into the way is walked through (136 of 142 starts when
it appears at 2 s, 116 when it stood there from the start). Is that the size, the look, or does the model ignore
anything that is not in the scan? Three other things at the same 142 starts, steerv1 with a new plan every second,
written and CPU-tested by an agent on 16 Dec. Six walks of 13 min were queued behind the night's other GPU work; one got
its turn before 06:30.

- **A wardrobe**: 0.6 m along the way, 1.0 m across, 2.0 m high, cardboard, same place and turn. It fills 37 % of the
  picture when it appears (the standard box: 2 %).
- **The scan's own look** (not walked): the standard box painted with the nearest upright surface of the scan that is
  large enough for its side, metre for metre and as bright as the scan is in that picture, in place of plain cardboard.
  All 142 boxes are painted (on the CPU): nine in ten points of a side lie within 5 cm of a scan vertex, the piece comes
  from 1.45 m away in the median.
- **Beside the way** (not walked): the standard box 1 m to the side, where the walk does not pass, as a control for "a
  new thing in view changes the walk at all"; 110 of the 142 starts have a free place for it.

| box 1.5 m ahead | starts | near / through it | same place without it, views changed otherwise | apart from the walk without it, at the end | arrives (without) | into something (without) |
|---|---:|---:|---:|---:|---:|---:|
| standard, appears at 2 s (15 Dec) | 142 | 140 / 136 | 134 to 136 / 125 to 133 | 0.26 m | 36 (38) | 10 (9) |
| standard, there from the start (15 Dec) | 142 | 133 / 116 | the same | 0.44 m | 35 (38) | 12 (9) |
| wardrobe, appears at 2 s | 142 | 128 / 105 | 137 to 138 / 135 to 137 | 0.82 m | 33 (38) | 19 (9) |
| wardrobe, the starts where its footprint is free | 129 | 116 / 96 | 125 to 126 / 123 to 125 | 0.83 m | 32 (37) | 16 (6) |

**A thing the size of a wardrobe is still walked through in three of four starts** (105 of 142), though it is in view
at 92 of the 105 last plans before it is entered. It does change more walks than the small box: 21 go round and past it,
5 stay before it, 11 go elsewhere (the standard box: 4, 2 and 0), and the walks end 0.8 m from where they end without it
(0.26 m). Going round costs: 19 walks go into something for 9 without the wardrobe. So size is part of it, and not the
whole: whether the look is (a thing that looks like the scan) is what the walks not yet run would say. One draw per
start.

Not run: the wardrobe from the start, the scan's look and beside the way (both timings): `bash local/box_kind_tests.sh
all` runs what is missing (5 walks of 13 min; it refuses between 06:30 and 21:00). Not done either: the pass that reads
the free distance off the views, so "in view" is by rays to the box and ignores the room hiding it. `--box-look scan` and
`--box-side` have run for the picture sheet only, not in a walk. Files: `local/replica_env/runs/boxkind/`
(`box_kind.json`, the walk, the sheet); pictures `docs/img/box-kind-*.jpg`.

## EgoForce's table beside our row, and videos of the critic, the chooser and the office (17 Dec 2026, `local/office/egoforce/egoforce_columns.py`, `replica/critic_film.py`, `replica/walk_film.py`, workstation)

**EgoForce's measures for our Ego-Exo4D model.** `egoforce_columns.py` on the predictions of `steer-ee-v1` for
UniEgoMotion's 4,405 validation clips (the same files the first block of the reconstruction table is scored from; its
joint and head errors agree with the stored ones to 1e-7):

| | Head | MPJPE | Wrists | Joint rotation | Jerk |
|---|---:|---:|---:|---:|---:|
| ours, as the planner draws | 0.047 | 0.093 | 0.147 | 0.508 | 10.6 |
| ours, 20 steps, full noise | 0.051 | 0.101 | 0.173 | 0.577 | 16.6 |
| recorded bodies | | | | | 11.6 |

The EgoForce paper's Table 1 (arXiv 2605.13041; read from its HTML page on 17 Dec, all numbers as printed): Head PE,
Wrist PE, MPJPE, MPJRE-F, Semantic, FID for UniEgoMotion 0.034, 0.089, 0.091, 0.497, 0.917, 0.024; EgoAllo –, 0.079,
0.168, 0.612, 0.869, 0.045; EgoForce (online) 0.072, 0.076, 0.073, 0.138, 0.987, 0.016; its offline version 0.036,
0.044, 0.042, 0.059, 0.991, 0.012. It is on EE4D-Motion at 10 fps, errors over whole sequences, head and wrist poses
given. The paper does not say how its EgoAllo and UniEgoMotion rows were made, how many sequences it scores, or the
units and joints of the wrist and rotation columns (the formulas are in an appendix the page does not have). So this
block is "not the same clips or rules" and is marked pale. It is now the second block of the reconstruction table
(`tables/three.py`), with the columns Wrist Err. and Joint Rot. Err. added; in `uem_columns.json` the keys `wrist`,
`joint_rot`, `jerk`.

Reading: our joint error (0.093) is UniEgoMotion's (0.091 there, 0.100 in its own paper); our wrists are 6 to 7 cm
worse than the methods that are given the wrists; our rotation error (0.508) is UniEgoMotion's (0.497) and far from
EgoForce's 0.138, so if our measure is theirs, EgoForce's gain is in the rotations and the wrists. An earlier label
"retrained by that paper's authors" on its baseline rows was not from the paper and is removed.

**The critic as a video.** `blind_steer.py --plans <starts>` with `--choose 8` now keeps every sampled plan of every
look and, when `critic.pt` exists, the critic's prediction for each (`tried`, `tried_pick`, `tried_forbidden`,
`tried_predicted`, `tried_gain` in `<walk>_plans.npz`). Rerun for starts 102, 164, 178, 212 with `--by first` and
`--by criticmap`: the walked paths equal the night's stored walks (largest difference 0.000 m). `critic_film.py`
draws the two walks side by side in the scan from above (Blender), the 8 plans of the newest look on the floor
coloured by the critic's predicted forbidden frames, the walked one thick, the camera view, and the 8 predictions as
bars. Of the 216 starts, 15 walk into something with the first plan and not with the critic's pick (2, 4, 19, 54, 96,
102, 128, 129, 164, 178, 180, 181, 187, 209, 212), 3 the other way (36 − 15 + 3 = 24). The videos are of 178 and 212,
two of the 15: chosen, not typical. What they show beside the pick: the 8 plans of a look lie close together, so the
critic often chooses between nearly equal plans, and where all 8 go through the table (start 102) it can only take
the least bad. That fits the ceiling with the map itself, 19 and not 0.

**Stored walks as a video.** `walk_film.py` does the same for any stored walk: body from above, camera view, sentence
in force, distance to the named thing, with `--panel` given twice for a side-by-side. Rendered: the sentence chooser
against the fixed sentence over 16 s (starts 9, 203, 161: object behind, the chooser arrives, the fixed sentence
does not), and the office scan (starts 31, 39, 29 where the model arrives, 25 with the table behind, where it does
not), with the recorded person's path. The office's view from above uses the 1M mesh. Start 39 walks straight to the
conference table where the person goes round to the door; the wall there is probably glass, which the scan lacks.

Files: `local/data/tables-egoforce/result.json`; `local/replica_env/runs/critic_film/`, `runs/agent/videos/`,
`runs/office/videos/`; the clips on the slides are in `slides/2026-12-17/assets/`.

**The expected view as a video** (17 Dec, `replica/view_film.py`, on the stored views of 16 Dec's `blind_steer.py --views`
run; no new walk). Per walked frame: the camera's picture, the picture drawn from its token, the picture drawn from the
token the plan expected, all of a walk from one noise (view_show.py drew each frame from its own), and the mismatch
under them. Starts 0 and 1: by second 0.33 0.44 0.56 0.28 0.32 0.36 0.21 0.31 and 0.29 0.48 0.61 0.37 0.90 1.37 0.81
1.16, the numbers of 16 Dec. In start 1 the camera faces a wall from second 4 on while the drawn expectation is an open
refrigerator, the thing the sentence names. Videos: `local/replica_env/runs/views/videos/expected-<start>.mp4`.

**The wardrobe as a video, and the other four decoded walks** (17 Dec). `walk_film.py` takes a boxes file as the fourth
field of `--panel`: the box stands in the scan from above as a solid (`blind_blender.py` reads "boxes" from scene.json)
and in the camera's view (scan.Scan, as the walk saw it), and the body is red while its head is in the box's footprint.
Rendered beside the same start with nothing in the way: start 105 (the wardrobe fills 46 % of the view and is walked
through) and start 33 (it turns aside; one of the 14 of 142 that never come within 0.2 m). My count on the stored walk
agrees with box_kind.json: 105 through, 128 near. `view_film.py` on starts 7, 130, 60, 2, mismatch by second: 0.37 0.66
0.91 0.26 0.41 1.17 0.27 0.45; 0.53 0.84 0.97 0.46 0.70 0.83 0.37 0.50; 0.45 0.83 0.95 0.35 0.61 0.91 0.84 1.19; 0.37
0.82 1.18 0.48 0.64 1.32 0.24 0.51. In start 2 (the sentence names the sink) the camera faces a bare wall in second 6
while the drawn expectation is a kitchen with a sink: with start 1 (the refrigerator) the second walk in which the
expectation shows the thing the sentence names and not what is there. Two walks, seen by eye.
