# Backlog

What is being worked on and what waits. Newest decisions first. Results go to `DESIGN.md`; this
file only says what is open.

## Focus (set by the user, 24 Nov 2026; updated 25 Nov)

Before the comparator is taken further: (1) good motion quality, by also training on HumanML3D,
and (2) a comparison with EgoPriMo and UniEgoMotion trained on the same data. Of the two
comparisons, UniEgoMotion matters most (a released model); EgoPriMo is not taken further.

## Now

- [ ] **The full table against the baselines, for the project meeting of 17 Dec** (supervisor, 16 Dec): the tables of the
      UniEgoMotion paper and of the EgoPriMo paper with our rows (`tables/tables.md`, page view "Tables"): assembled 16 Dec.
      Semantic similarity and FID added 16 Dec (TMR). Open cells: `uem-text-v1` (tonight's jobs);
      columns of `uem-mix-v1` and `ee-v3` (their files copied from Viper 16 Dec, scored the same night); UniEgoMotion as
      released on Nymeria (submitted 16 Dec 22:28 with the owner's go-ahead: sampling 14205370 to 14205372, scoring 14205373;
      checkpoint in `/ptmp/enazaren/uem/exp/uem-released/`, data folder `nymeria-ee4dstats` = the Nymeria clips with the
      released model's statistics); steerv1 on Ego-Exo4D (a steer model trained on that set: prepared the same night).
      The owner, 16 Dec 22:25: for the held items, go with the assumptions and start (EgoForce, Astra without an API,
      the plan critic, the box variants: one agent each, the night of 16 Dec).
- [x] **Why is our FID high?** (16 Dec, with the tables; answered the same evening, DESIGN.md): our body decoder path alone
      costs 0.094 on Nymeria (recorded bodies through it, no model): 0.036 because we write the average body shape where
      UniEgoMotion's code writes the recorded person's (0.058 written that way), the rest the frozen autoencoder; not
      jitter. The reduced noise of the steer rows costs another 0.10 (steerv1 with 20 steps and full noise: 0.126 for
      0.227; joint error 13.8 for 13.1 cm). Not the sample size (two halves of the recorded clips: 0.01).
- [ ] **Our rows written again: the recorded person's shape, and full noise as a second setting** (asked 16 Dec; the owner's yes the
      same evening, started 22:11 on the workstation, `local/night_shape.sh`): steerv1, steerv2 and our EgoPriMo on the 3,663 Nymeria clips with `--shape recorded`; the steer
      models also with 20 steps and full noise in all three tasks (two chained windows); then both scorers. No training;
      one process at a time, memory capped. Also steerv2-expect80, and semantic similarity and FID of `uem-mix-v1` on
      Nymeria (its prediction files copied from Viper). Results: `local/data/tables-semantic/nymeria-shape/` and the
      folders `as_uem_nymeria_shape_{full,planner}` of each run; log `local/data/runs/night-shape.log`.
- [x] **The pelvis is 4 cm off before any model** (found 16 Dec; looked into the same night): the offset is vertical only
      (0.0 cm sideways; |z| 3.8 cm, on average 2.9 cm too high, 3.6 cm of spread within a recording). The pelvis height is
      not in our four root channels: the frozen autoencoder gives it back from the 32 latents. Hanging the body from the
      camera (the head joint where the camera pose puts it, one shift per clip or per frame) does not help: joint error
      5.3 to 5.6 cm on 400 decoder-only clips, pelvis |z| still 3.6 cm. So it is part of the decoder's error (next item),
      not an offset of the export.
- [ ] **The decoder's floor** (FID 0.058 with the right shape): another body representation or a retrained autoencoder. Not
      started.
- [ ] **The floor of the Nymeria conversion is off** (found 16 Dec with the tables; cause found the same night): the
      conversion takes one floor per 60 s of recording (5th percentile of the lower toe joint), and the ground under the
      recorded body changes within that minute: 30 % of the 8 s clips stand more than 4 cm off it (16 cm of spread from
      clip to clip within a recording, some a storey above). `tables/foot_floor.py` scores foot slide, foot contact and
      "in the air" with UniEgoMotion's own functions and a floor per clip (the recorded body's lowest vertex, 5th
      percentile, plus 2.9 cm: where Ego-Exo4D's floor lies by the same rule). Recorded Nymeria bodies then: in the air
      7 % of frames for 19 %, contact 2.4 cm for 5.5 cm (first 400 clips). Running for every Nymeria row the night of
      16 Dec (`local/night_after.sh`). Left: clips on stairs have no single floor; the conversion itself still writes the
      60 s floor into the training data of `uem-mix-v1` and `uem-text-v1`.
- [ ] **EgoForce as a comparison on reconstruction** (supervisor, chat of 15 Dec; https://inwoohwang.me/EgoForce/): "reuse
      the EgoForce setup and try to get numbers to compare with them on reconstruction". Thought to be a streaming method
      on UniEgoMotion's subset of Ego-Exo4D, motion reconstruction only. Research started 16 Dec: its task, data, measures
      and numbers, and which of ours exist on those clips.
      A steer model on that set, started the night of 16 Dec on the assumptions (no wrists, no text): `gray/steer_ee.py`,
      `jobs/steer_ee.sbatch`; steerv1's model, one window of 8 s (120 frames; a quarter of the 4,405 validation clips are
      shorter, their missing frames are masked). Two trainings of 80,000 steps on Viper, four one-hour jobs each:
      `steer-ee-v1` reads UniEgoMotion's own DINOv2 class token (14206137 to 14206140), `steer-ee-dino3` what steerv1
      reads, DINOv3 of the pinhole view with its grid (14206145 to 14206148); after each the export with the recorded
      person's shape (20 steps and full noise; 4 steps and reduced noise) and UniEgoMotion's scorer (14206141 to
      14206144, 14206149 to 14206152). Tests 14205797, 14205798: 300 steps in 33 s, loss 2.5 to 1.0.
      Semantic similarity and FID follow on the workstation (the predictions copied down).
- [ ] **Let "the new Astra" drive the character** (supervisor, chat of 15 Dec): the navigation task, "given the room and walk
      to kitchen counter". Which Astra is meant is not settled. Belongs with "agentic usage (for data generation?)" of the
      list of 14 Dec: an agent above the motion model. Research started 16 Dec.
- [ ] **EgoAllo and Aria Digital Twin** (supervisor, chat of 15 Dec; http://egoallo.github.io/): another line of work on
      glasses data with the scene reconstructed; ADT seems to be used for evaluation only. "Could we also run our method on
      this dataset and compare?" Research started 16 Dec: what the data holds, how to get it, which comparison is possible.
- [ ] **Reward fine-tuning (RL) for reaching objects** (the list's "RL for image generation", VGGRPO, and the owner's wish for
      ObjectNav): which scenes, what is trained, the reward. Designed 16 Dec (DESIGN.md); nothing is trained before the owner
      has answered the assumptions. A check without training: of 8 plans drawn each second, the one the map and the
      object's place favour arrives in 78 of 216 (the first drawn: 58), but in 8 of 107 with the object behind (5).
- [x] **HumanML3D for turning around** (the list of 14 Dec): closed 16 Dec by the owner with the counts ("lets say HML3D is
      done just with the statistics"): the motion is already in Nymeria (4,462 training windows turn round and then walk on;
      HumanML3D would add 2,810 without a picture), the wording is rare (4 % of sentences); first test: "turns around" is
      followed in 37 of 107 walks, 7 arrive. No training with HumanML3D; it would not lower the FID either (that gap is our
      body decoder and the sampling, DESIGN.md). Not run and not asked for: the tests without training (sentence switched once
      turned, walks of 10 s), and Nymeria's turn sentences shown more often.
- [ ] **UniEgoMotion with a sentence** (supervisor's list, 14 Dec; `gray/uem_text.py`, `jobs/uem_text.patch`): Nymeria only, the
      sentence under way at the window's first frame, one training for the rows with and without text. Written and checked on
      the workstation. On Viper: data and test done; training `uem-text-v1` ran 14 to 16 Dec (jobs 14151233 to 14151262) and stopped at
      about 743,000 of 785,400 steps when the 30 jobs were used up. Submitted 16 Dec: two more one-hour jobs (14193334,
      14193335) and the scoring after them (14193336 to 14193343; it starts only if 14193335 ends with the training
      complete; if that job runs out of time, one more training job and the scoring have to be submitted again). The scoring is: `UEM_CODE=/ptmp/enazaren/uem/code-text jobs/uem_score.sh uem-text-v1 nymeria nymeria-notext`, then Replica.
      State 16 Dec 18:50: 14193334 ran its hour (16:33 to 17:33). 14193335 failed at its start on the cluster's side ("user env
      retrieval failed"), was put back in the queue and is held there; nothing runs until it is released (`scontrol release
      14193335`). Released 16 Dec 22:08 with the owner's yes; it ran 22:09 to 22:54 and ended with the training complete
      (epoch 123). The scoring jobs 14193336 to 14193343 wait in the queue.
- [x] **Cheaper scans and a box that is suddenly there** (supervisor's list, 14 Dec; `replica/scan.py`, `scan_score.py`,
      `scan_after.py`): the 20 full runs done 15 Dec. Blur: more collisions (46 to 60 for 33). Holes: walks less, arrives less
      (19 to 25 for 44). Colours per vertex: little. The box: walked through, appearing or not (136 and 116 of 142; a changed
      view alone 125 to 133), though it is in view and the features carry it. DESIGN.md.
- [ ] **What kind of thing is walked round?** Open after the box (15 Dec): a larger box (wardrobe size), a box in the scan's
      own look, one beside the way as a control. One run is 13 min on the workstation; not started, to be agreed.
- [x] **Other sentences than "walks towards"** (15 Dec, the list's item 4, `replica/prompt_score.py`): five sentences on the
      216 starts. Left, right and stop are followed, "turns around" in a third, "walks past" is read as "walks towards".
      DESIGN.md.
- [x] **Penetration as the HSI papers measure it** (the list's item 4, 15 Dec, `replica/penetration.py`): steerv1 5.6 % of the
      body inside, our EgoPriMo 23.9 %; 56 walks go into something by the body for 33 by the pelvis rule. DESIGN.md.
- [ ] **LINGO as a second test bed** (the list's item 4): it has sentences ("walk to the sofa", "turn left"), synthetic
      scenes as voxels and SMPL-X bodies; camera views would have to be rendered. Parked; none of the three has "walk past".
- [x] **A decoder for views** (15 to 16 Dec, the supervisor's "DINO decoding"; `gray/view_decoder.py`, `replica/view_show.py`):
      draws the picture a DINOv3 class token stands for. Trained (`view-decoder-v1`, 300,000 steps); on apartments it never
      saw it gives the kind of room and the big things (59 % found with guidance 4, 15 dB). steerv2's expected views of six
      walks are drawn: in four the camera's kind of room; where the camera ends up at a wall the expectation walks on;
      nothing about where on the walk from the plan's third second.
      Open if wanted: all 216 starts with the question whether the expectation error marks the walks that end at a wall
      (the one case seen says yes), Nymeria with guidance (a 15-minute job on Viper), a library of real views as the
      sharper way to show a token.
- [x] **Our office as a scene** (supervisor's list, item 8; iReplica TUB_2OG, `office/`): scan and three recordings on the
      workstation; map, named things (the dataset's 16 objects and the conference table) and 181 starts on the recorded
      walks; steerv1 run with "walks towards the <thing>" (102 starts: 7 into something, 10 arrive, 0 of 49 with the thing
      behind) and with "walks forward" (181: 12 into something). Open: the person's own goal as the sentence (needs their
      moments labelled), the recording's real frames as first views, videos of the body in the scan, glass.
- [x] **Text as one CLIP vector** (`head-v10`, 7 Dec): worse on the named object (46 against 61 %); the word pieces stay.
- [x] **T5 word pieces** (`head-v11`, 7 Dec; features of all 169,561 sentences in Viper `t5/`): level with CLIP's, no gain.
- [x] **steerv1 trained** (`gray/steer.py`, 8 Dec): head path from one frame level with head-v5 from one frame. DESIGN.md.
- [x] **steerv1's body against motion-v1**, from 30 seen frames, the three tasks, Replica open loop (8 Dec). DESIGN.md.
- [x] **steerv1 with the frames just walked** (8 Dec): every 1 s with 2 s / 4 s seen 33 / 30 of 216 into something (old chain 31).
- [ ] **steerv1 at every frame runs away** when given the frames just walked (6.7 to 18 m in 8 s). Check on recorded data
      whether the first generated frame is a longer step than the seen ones.
- [x] **steerv1 over 8 s by chaining** (8 Dec): generation 50.6 / 8.3, forecasting 2 to 8 s 41.5 / 8.2 (paper 47.7 / 11.3, 45.6 / 11.1).
- [ ] **steerv1-vjepa** (9 Dec): no DINOv3; one V-JEPA 2 grid (8 x 8) of the clip of the N seen frames, full frame rate,
      per moment (`gray/vjepa_seen.py`). Timing test first, then the extraction (needs the owner's go), then training.
      The ablations around it are in ABLATIONS.md.
- [ ] How far steerv1 and the retrained UniEgoMotion travel on the 3,663 clips, and a standing-still row.
- [x] **Earlier runs archived** on Viper in `/ptmp/enazaren/gray/archive/runs/` (8 Dec). Workstation runs and baselines not moved.

- [x] **HumanML3D in our format** (`gray/hml.py`, 24 Nov). 26,682 motions (half of them mirrored copies), 54.9 h,
      encoded with the motion autoencoder; a camera pose per frame from the head joint and the average
      camera-on-head transform of Nymeria (12.3 cm; single frames differ by 4.4 cm and 18 degrees, median).
      On the workstation in `gray/local/data/hml3d/`; the archives are also on Viper in `/ptmp/enazaren/hml3d`.
- [x] **A HumanML3D subset**: 5.1 s or longer, pelvis 1 m or further from its start, training split (see Decided).
- [x] Text features of the HumanML3D captions: 57,052 captions of 19,848 motions (`hml3d/text_tokens.npy`, 1.5 GB).
- [x] HumanML3D samples in the loader (`gray/hml.py: HmlMoments`): 27,192 samples of 7,498 motions of the training
      split; the body model takes a "no image" token for them and, by choice, a "no head path" token.
- [x] Two foot measures that need no recorded motion (`gray/chain.py: feet`): sliding while a toe is down, and how
      high the lower toe is above the clip's lowest point.

## Next

- [x] **Mixed training of the body model** (`motion-v2` masked, `motion-v3` given; 25 Nov). No gain on held-out homes by
      our measures: pelvis 5.2 and 4.7 cm against 4.7 cm, feet slide as before (30.6 against 30.2 cm/s; recorded 25.5).
- [x] **Look at the motion** of `motion-v1` and `motion-v3` on the same moments: four videos (`gray/versus.py`, workstation
      `gray/motion/versus/`), sent to the user on 25 Nov; no comment yet.
- [ ] Tighten the foot-slide measure, which counts a toe pushing off as down.
- [ ] If HumanML3D is to be pursued: a larger share, the head path roughened, or pretraining on it and then Nymeria.
- [x] **Rejection sampling into real scenes** (`gray/place.py`, 25 Nov): 6.6 % of draws fit (path on walked floor, whole
      body clear of walls and of what stands there, camera height within 10 cm); 36,766 pairs.
- [x] **Training on the pairs**: `head-v7` and `motion-v4` trained (40,000 steps each, 25 Nov). Training logs: body unchanged,
      head path 4 to 5 cm further from the recorded path per draw.
- [x] **Scored** like head-v5 and motion-v1: no gain (collisions 17.8 against 17.5 %, named object 54 against 61 %, body
      unchanged). HumanML3D tried three ways without a gain; head-v5 and motion-v1 stay the models.
- [ ] **Decide with the user** whether to stop on HumanML3D, or try what has not been tried: placed motions with their
      own history instead of single-frame starts, a measure of motion variety, or pretraining on HumanML3D.
- [x] Videos of accepted placements in Loc_08 (`gray/place.py show`, workstation `gray/motion/placed/`, and a map picture).
- [x] UniEgoMotion against ours as video on a plain floor (six clips, workstation `gray/motion/versus-uem/`).
- [ ] UniEgoMotion in its rooms: needs Ego-Exo4D access (requested by the user, pending).
- [ ] Several samples of UniEgoMotion (its environment on Viper, or a night on the workstation), so that its spread is known.
- [x] **EgoPriMo as a baseline** (`gray/versus_egoprimo.py`, 25 Nov): on 1,500 held-out moments, at the same amount of
      movement, our chain is a third nearer to the recorded body (52.3 against 76.5 cm) and goes through something half as
      often (12.6 against 27.1 %). It is our reimplementation, used outside how it was trained.
- [ ] **UniEgoMotion as a baseline** (user, 24 Nov: take it as released, and train a version of ours on the data it
      uses). Its code, the released weights and its processed data are on the workstation (`gray/local/uniegomotion`,
      `gray/local/data/ee4d`; first fetched from the MPI cluster, which is no longer used); its saved predictions and
      validation truth also on Viper (`uem/`). Clips are 8 s at 10 frames per second; no captions, so this comparison
      is without text. Steps:
  - [x] its data in our form (`gray/ee4d.py`; on Viper in `ee4d/`, on the workstation in `gray/local/data/ee4d`)
  - [x] our head-path and body models trained on it (`ee-head-v1`, `ee-motion-v1`, Viper)
  - [x] its released model and its evaluation on its validation set, on the workstation: generation from the first image
        MPJPE 0.415 m over 8 s (0.249 m in the first 2 s), forecasting 0.271 m, reconstruction 0.109 m. To do: check against
        the paper's table; its semantic measures need a model we do not have.
  - [x] our chain against UniEgoMotion on its validation clips (`gray/versus_uem.py`, Viper): level with it or slightly ahead when
        sampled in full (joints 32.3 against 33.9 cm, travel 0.72 against 0.59 m; recorded 0.76 m). Standing still beats both
        on joint distance, so that measure alone is not used any more.
  - [x] three seeds: ours 32.3 to 32.6 cm against 33.9 cm
  - [x] its forecasting and reconstruction tasks: 28.4 against 30.7 cm, and 8.7 against 9.6 cm
  - [ ] measures that do not reward caution, as distributions over clips
  - note: its repository has a two-stage configuration (a trajectory model, then motion), the same order as our chain
- [ ] **Motion quality measures** that do not need a recorded motion to compare with: foot sliding,
      and whether the feet are on the floor.

- [x] **V-JEPA 2 in place of DINOv3** (`gray/vjepa.py`, `head-v8`, 26 Nov): level on obstacles (17.0 against 17.5 %),
  free distance on unseen homes slightly better (0.52 against 0.57 m), named object worse (52 against 61 %, 58 moments).
- [ ] V-JEPA as the comparator's target space (features meant to be predictable; fewer false alarms from texture?).

- [x] **How many moments need memory** (`gray/recall.py`, 27 Nov): in 46 % of held-out going moments the place gone to was
  last in view before the 2 s given (about 1,900 moments); 54 with a named object.
- [x] **Scores split by when the destination was last in view** (`gray/score.py --recall`, 30 Nov): both head-v5 and
  head-v8 end within 1 m in about 45 % when the place is not in view at now, against 64 % when it is; having seen it within
  the 2 s given does not help; head-v8 is not better than head-v5 there.
- [ ] A memory to test on those moments: grids of earlier keyframes with their poses, or longer V-JEPA clips.
- [x] **V-JEPA on the rendered Loc_08 scene** (`gray/rendered.py`, 27 Nov, 60 clips): the render is as near to the real
  clip as the real clip 1 s later (grid 0.82 against 0.80; elsewhere 0.65); 93 % of clips find their own render.
- [x] **head-v8 on rendered clips against real ones** (`gray/rendered.py plan`, 30 Nov, 200 Loc_08 moments): it keeps
  working (through something 10.9 against 10.1 %, goes 78 against 81 %), 7.6 cm further from the recorded path; the swap
  moves the path 27 cm, two draws differ by 15 cm.
- [ ] The same with a DINOv3 model (head-v5) and on a held-out home, to compare the two encoders on renders.
- [x] **`head-v9`: both encoders** (1 Dec): no gain over head-v5 (through something 17.6 against 17.5 %, named object
  58 against 61 %, same free distance). The encoder is not the limit; head-v5 stays the planner.

- [x] **A closed-loop test bed in unseen homes** (`replica/`, 30 Nov, user's proposal): Replica's 9 apartments with their own
      renderer, on the workstation. head-v5 gets to the named object in 31 % of 216 episodes (another object's sentence 23 %,
      none 7 %), 14 % of the steps would go into something. Reads Replica's pictures worse than held-out Nymeria (0.76 against 0.62 m).
- [x] Replica: baselines (`replica/baselines.py`, 30 Nov): straight 6 %, random wanderer 10 %, shortest way 96 %; head-v5 31 %.
- [x] Replica: sliding along an obstacle (no change, 31 %); a stop rule cannot be read off the plan (1.6 m at the object, 1.9 m elsewhere).
- [ ] Replica: the gap check with views that look where a person would go, to separate rendering from view direction.
- [ ] Replica: the body along the walked head path (motion-v1), and its collisions.
- [x] Replica: the comparator in the loop, as what it is for (user, 30 Nov): the plan says what the camera should show, the camera
      shows something else, and another plan is taken. Not mainly a detector of moved furniture. Result (compare-v2): the surprise
      does not mark the seconds held at an obstacle (AUC 0.53 to 0.59), and another plan does not help even on a bumper's trigger.
- [ ] Replica: an "other plan" worth taking (turn round, go round, look elsewhere); until then no trigger can help.
- [ ] Replica: an expectation that tells getting on from not getting on: the grid comparator (compare-v3), or more than 1 s ahead.
- [ ] Knowing it has arrived: a stop signal (training target or an own head), since the plan does not shorten at the object.
- [ ] What the closed loop shows is missing in training: turning to look for something not in view, getting out of a dead end.

- [x] **UniEgoMotion retrained on the mix, scored** (`uem-mix-v1`, 4 Dec): generation over 8 s near the EgoPriMo paper's UniEgoMotion
      rows (46.7 against 48.8 on Ego-Exo4D, 104.9 against 116.8 cm on Nymeria); reconstruction and forecasting on Nymeria not (18.6
      against 38.9, 57.1 against 88.8).
- [x] Forecasting of `uem-mix-v1` over 2 to 8 s only (71.3 cm), and our Ego-Exo4D chain (v2) on the same 4,909 held-out Nymeria
      clips (5 Dec): generation 75.9 against 104.9 cm, forecasting 52.0 against 57.1, reconstruction 19.6 against 18.6.
- [ ] On those clips: travelled distance of both models and a standing-still row. Our chain trained on the mix: not for now (user, 4 Dec).
- [ ] Why `uem-mix-v1` is worse on Ego-Exo4D than the released model (17.2 against 10.0 cm in reconstruction).
- [ ] `uem-mix-v1` ran its last 108,000 steps at the full learning rate (the code resets it on every resume; found 8 Dec). Repair:
      continue from step 602,159 with `TRAIN.USE_CKPT_LR True`, 5.5 h, and score again. Waits for the user.

## Decided

- EgoPriMo: not taken further (no sampling with our settings, no retraining); user, 25 Nov.
- Clusters: Viper and Raven only, kept in sync; MPI is not used (user, 25 Nov).
- Collision check for placed motions: every body part, not only head and pelvis (user, 25 Nov).

- The comparison is our chain (head path, then body) against models that generate the body directly.
- Clip length: everyone is scored on the first 5 s.
- UniEgoMotion is used as released; ours is trained on its data.
- HumanML3D subset: 5.1 s or longer and the pelvis gets 1 m or further (33,824 samples), unless the user says otherwise.

## Running

Nothing.

## Infrastructure

- [x] `jobs/submit.sh`: submit a training to a named cluster or to the one that starts it soonest (Viper set up).
- [ ] Set up Raven like Viper when it is back up (`jobs/clusters/README.md`): repository, Python, and the data. Low priority.

## Parked

- [ ] Comparator: `compare-v4` (trained with revisits as targets) stopped at 2,500 of 20,000 steps when the comparator was
      parked (24 Nov; state in `runs/compare-v4`, resumes with `jobs/chain_train.sh`). At 2,500 steps an hour it needs 8 h.
- [ ] Comparator: the moved-furniture test in Loc_08; connecting it to the chain; what to do after a surprise.
- [ ] A scene that really changes (edited real frames, a renderer, or a robot).
- [ ] Choosing among several drawn head paths.
- [x] The comparator as the chooser, as in Navigation World Models (`gray/choose.py`, 30 Nov): no gain (17.3 and 16.7 against
      17.5 %; free distances at now 14.3 %, the shortest draw 12.7 %, best of 8 4.9 %). Its uncertainty does not tell the draws of one moment apart.
- [x] How far the planner's paths go at each noise setting (`gray/travel.py`): less noise shortens the path by a fifth but moves
      its end by 9 %; generated paths are a quarter shorter than recorded ones at the planner's setting.
- [ ] How much of the "goes through something" rate is staircases, which the flat maps mark as blocked.
- [ ] More homes for reading unseen rooms: repeat the Ropedia test when the dataset is complete.
- [ ] The camera of the target robot.
