# Ours against the baselines, one table per task

Joint error and joint error after a fit per frame in cm, FID and semantic similarity (TMR); the windows are the UniEgoMotion paper's. Built by `compact.py` from `uem_columns.json`; printed rows are typed in from the papers. Every other column and row: `tables.md`.

## At a glance

Joint error in cm and FID per task.

| Method | Reconstruction: error, cm | FID | Forecasting: error, cm | FID | Generation: error, cm | FID |
|---|---:|---:|---:|---:|---:|---:|
| **Held-out Nymeria · 3,663 clips with a sentence, homes never seen** | | | | | | |
| `steerv1` (ours) | **12.6** | 0.193 | **19.5** | 0.278 | **22.7** | 0.358 |
| `steerv1`, full noise (ours) | 13.5 | 0.092 | 23.2 | 0.106 | 26.6 | 0.110 |
| EgoPriMo, our reimplementation | 12.9 | 0.078 | 23.1 | 0.081 | 30.4 | 0.087 |
| EgoPriMo, as its paper prints (printed elsewhere or a reference) | 17.6 a |  | 45.6 b | 0.029 | 47.7 b | 0.032 |
| UniEgoMotion given the same sentence | 13.5 | **0.030** | 31.3 | **0.046** | 40.6 | **0.034** |
| UniEgoMotion, no text | 18.9 | 0.057 | 39.3 | 0.108 | 58.0 | 0.089 |
| UniEgoMotion as released | 23.4 | 0.345 | 43.2 | 0.398 | 46.5 | 0.441 |
| A body that holds its starting pose (printed elsewhere or a reference) |  |  | 19.7 | 0.090 | 18.5 | 0.290 |
| **Ego-Exo4D · the UniEgoMotion paper's own 4,405 validation clips, no text** | | | | | | |
| `steerv1`'s network trained on Ego-Exo4D (ours) | **9.3** | 0.103 | **15.4** | 0.176 | **17.9** | 0.326 |
| the same, full noise (ours) | 10.1 | 0.050 | 18.4 | 0.057 | 21.6 | 0.061 |
| UniEgoMotion, as its paper prints | 10.0 | **0.027** | 20.6 | **0.047** | 22.6 | **0.043** |
| EgoForce, as its paper prints (printed elsewhere or a reference) | 7.3 |  |  |  |  |  |
| A body that holds its starting pose (printed elsewhere or a reference) |  |  | 14.2 | 0.056 | 13.2 | 0.212 |

- Error: mean joint error without any fit, over the whole clip (reconstruction), over 2 to 4 s (forecasting, the first 2 s given) and over 0 to 2 s (generation, the first frame given). Bold: the best of the rows scored on these clips. Grey rows are not to be ranked: printed for other clips or under other rules, or a reference. a: after one fit over the whole sequence. b: over that paper's own, longer stretch. EgoForce is given the wrists as well. Open a task below for the error after a fit, the similarity and the other baselines.

## Reconstruction: every image and the whole head path are given

joint error over the whole clip · lower is better, except similarity

Ours is ahead on joint error on both datasets. UniEgoMotion trained on the same data has the lower FID.

| Method | Joint error, cm | After a fit, cm | FID | Similarity ↑ |
|---|---:|---:|---:|---:|
| **Held-out Nymeria · 3,663 clips with a sentence, homes never seen** | | | | |
| `steerv1` (ours): as the planner draws: 4 steps, reduced noise | **12.6** | **6.5** | 0.193 | 0.870 |
| `steerv1`, full noise (ours): 20 steps | 13.5 | 7.1 | 0.092 | 0.876 |
| EgoPriMo, our reimplementation: no code is released; the paper's own numbers are the next row | 12.9 | 6.7 | 0.078 | 0.889 |
| EgoPriMo, as its paper prints (printed elsewhere or a reference): its own Nymeria clips, which are not published | 17.6 a | 7.5 |  |  |
| UniEgoMotion given the same sentence: its code with a text input, trained by us on Nymeria | 13.5 | 6.8 | **0.030** | **0.892** |
| UniEgoMotion, no text: retrained by us on Nymeria and Ego-Exo4D | 18.9 | 7.9 | 0.057 | 0.847 |
| UniEgoMotion as released: never trained on Nymeria | 23.4 | 9.6 | 0.345 | 0.753 |
| EgoAllo, as the EgoPriMo paper prints (printed elsewhere or a reference): that paper's clips; head path only | 18.9 a | 12.3 |  |  |
| **Ego-Exo4D · the UniEgoMotion paper's own 4,405 validation clips, no text** | | | | |
| `steerv1`'s network trained on Ego-Exo4D (ours): as the planner draws; trained 17 Dec, no text | **9.3** | **5.3** | 0.103 | 0.907 |
| the same, full noise (ours): 20 steps | 10.1 | 6.1 | 0.050 | 0.898 |
| UniEgoMotion, as its paper prints: the released model scored here gives the same within 0.2 cm | 10.0 | **5.3** | **0.027** | **0.918** |
| EgoAllo: as the UniEgoMotion paper prints | 16.3 | 7.1 | 0.043 | 0.885 |
| EgoEgo: as the UniEgoMotion paper prints | 13.0 | 7.5 | 0.068 | 0.858 |
| AvatarPoser: as the UniEgoMotion paper prints | 11.6 | 6.8 | 0.082 | 0.872 |
| EgoForce, as its paper prints (printed elsewhere or a reference): online; given both wrists as well; scored over whole sequences. Offline: 4.2 | 7.3 |  |  |  |

- Bold: the best of the rows scored on these clips. Grey rows are printed for other clips or under other rules, or are a reference: not to be ranked. One sample per clip.
- a: after one fit over the whole sequence, which is how that paper defines the error. By that definition `steerv1` scores 8.9 cm on our clips.

## Forecasting: the first 2 s are given

joint error over the next 2 s (2 to 4 s) · lower is better, except similarity

Ours is ahead of every baseline on joint error. A body that does not move scores as well, so read the FID with it: UniEgoMotion's is lower.

| Method | Joint error, cm | After a fit, cm | FID | Similarity ↑ |
|---|---:|---:|---:|---:|
| **Held-out Nymeria · 3,663 clips with a sentence, homes never seen** | | | | |
| `steerv1` (ours): as the planner draws: 4 steps, reduced noise | **19.5** | **7.4** | 0.278 | 0.819 |
| `steerv1`, full noise (ours): 20 steps | 23.2 | 8.2 | 0.106 | 0.825 |
| EgoPriMo, our reimplementation: no code is released; the paper's own numbers are the next row | 23.1 | 8.1 | 0.081 | **0.840** |
| EgoPriMo, as its paper prints (printed elsewhere or a reference): its own Nymeria clips, which are not published | 45.6 b | 11.1 | 0.029 | 0.860 |
| UniEgoMotion given the same sentence: its code with a text input, trained by us on Nymeria | 31.3 | 8.8 | **0.046** | 0.809 |
| UniEgoMotion, no text: retrained by us on Nymeria and Ego-Exo4D | 39.3 | 10.6 | 0.108 | 0.724 |
| UniEgoMotion as released: never trained on Nymeria | 43.2 | 11.0 | 0.398 | 0.680 |
| A body that holds its starting pose (printed elsewhere or a reference): the recorded pose, which no model is given: a reference, not a method | 19.7 | 4.6 | 0.090 | 0.899 |
| **Ego-Exo4D · the UniEgoMotion paper's own 4,405 validation clips, no text** | | | | |
| `steerv1`'s network trained on Ego-Exo4D (ours): as the planner draws; trained 17 Dec, no text | **15.4** | **6.0** | 0.176 | **0.868** |
| the same, full noise (ours): 20 steps | 18.4 | 6.9 | 0.057 | 0.858 |
| UniEgoMotion, as its paper prints: the released model scored here gives the same within 0.2 cm | 20.6 | 7.1 | 0.047 | 0.849 |
| Two-stage baseline: as the UniEgoMotion paper prints | 25.3 | 7.2 | **0.038** | 0.850 |
| LSTM: as the UniEgoMotion paper prints | 23.8 | 6.6 | 0.058 | 0.849 |
| A body that holds its starting pose (printed elsewhere or a reference): the recorded pose, which no model is given: a reference, not a method | 14.2 | 4.0 | 0.056 | 0.928 |

- Bold: the best of the rows scored on these clips. Grey rows are printed for other clips or under other rules, or are a reference: not to be ranked. One sample per clip.
- b: over the paper's own, longer stretch, which it does not state. Over the 6 s not given `steerv1` scores 41.3 cm.

## Generation: only the first frame is given

joint error over the first 2 s · lower is better, except similarity

Ours is ahead of every baseline on joint error. A body that does not move scores lower still, so read the FID with it: UniEgoMotion's is lower.

| Method | Joint error, cm | After a fit, cm | FID | Similarity ↑ |
|---|---:|---:|---:|---:|
| **Held-out Nymeria · 3,663 clips with a sentence, homes never seen** | | | | |
| `steerv1` (ours): as the planner draws: 4 steps, reduced noise | **22.7** | **7.6** | 0.358 | 0.788 |
| `steerv1`, full noise (ours): 20 steps | 26.6 | 8.5 | 0.110 | 0.797 |
| EgoPriMo, our reimplementation: no code is released; the paper's own numbers are the next row | 30.4 | 8.7 | 0.087 | **0.805** |
| EgoPriMo, as its paper prints (printed elsewhere or a reference): its own Nymeria clips, which are not published | 47.7 b | 11.3 | 0.032 | 0.855 |
| UniEgoMotion given the same sentence: its code with a text input, trained by us on Nymeria | 40.6 | 8.9 | **0.034** | 0.787 |
| UniEgoMotion, no text: retrained by us on Nymeria and Ego-Exo4D | 58.0 | 10.9 | 0.089 | 0.667 |
| UniEgoMotion as released: never trained on Nymeria | 46.5 | 10.7 | 0.441 | 0.634 |
| A body that holds its starting pose (printed elsewhere or a reference): the recorded pose, which no model is given: a reference, not a method | 18.5 | 4.4 | 0.290 | 0.824 |
| **Ego-Exo4D · the UniEgoMotion paper's own 4,405 validation clips, no text** | | | | |
| `steerv1`'s network trained on Ego-Exo4D (ours): as the planner draws; trained 17 Dec, no text | **17.9** | **6.2** | 0.326 | **0.824** |
| the same, full noise (ours): 20 steps | 21.6 | 7.2 | 0.061 | 0.822 |
| UniEgoMotion, as its paper prints: the released model scored here gives the same within 0.2 cm | 22.6 | 7.0 | 0.043 | 0.817 |
| Two-stage baseline: as the UniEgoMotion paper prints | 22.2 | 7.2 | **0.037** | 0.822 |
| LSTM: as the UniEgoMotion paper prints | 21.6 | 6.7 | 0.090 | 0.809 |
| EgoPriMo, as its paper prints (printed elsewhere or a reference) | 45.2 b | 10.6 | 0.035 | 0.852 |
| A body that holds its starting pose (printed elsewhere or a reference): the recorded pose, which no model is given: a reference, not a method | 13.2 | 3.9 | 0.212 | 0.859 |

- Bold: the best of the rows scored on these clips. Grey rows are printed for other clips or under other rules, or are a reference: not to be ranked. One sample per clip.
- b: over the whole clip. Over the whole 8 s `steerv1` scores 50.5 cm on Nymeria and the network trained on Ego-Exo4D 28.1 cm there.
