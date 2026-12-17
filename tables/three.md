# Three tables: the papers' measures, the papers' rows, and ours

One table per task. Columns: every measure the UniEgoMotion paper (arXiv 2508.01126) and the EgoPriMo paper (arXiv 2606.08495) report, in their units. Rows: what each paper prints for its methods, then ours in that paper's definitions. Bold: the best of its block (in the EgoPriMo paper's blocks the rows are on different clips). Built by `three.py`; ours from `uem_columns.json`. More rows of ours and the baselines we scored ourselves: `summary.md`, `tables.md`.

## Reconstruction

every image and the whole head path are given · metres · lower is better, except Sem. Sim.

**Ego-Exo4D, UniEgoMotion paper, same clips:** ours is best in 3 of 9 measures (Head Trans. Err., MPJPE, MPJPE-PA); UniEgoMotion in 7.  
**Ego-Exo4D, EgoForce paper, not the same clips or rules:** ours is best in 0 of 6 measures; UniEgoMotion in 1; EgoForce, offline in 5.  
**Nymeria, EgoPriMo paper, not the same clips or rules:** ours is best in 4 of 4 measures (MPJPE, MPJPE-PA, Root Mean, Root Final).  

| Method | Head Rot. Err. ↓ | Head Trans. Err. ↓ | MPJPE ↓ | MPJPE-PA ↓ | MPJPE-H ↓ | Wrist Err. ↓ | Joint Rot. Err. ↓ | Root Mean ↓ | Root Final ↓ | Foot Slide ↓ | Foot Contact ↓ | Sem. Sim. ↑ | FID ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Ego-Exo4D · UniEgoMotion paper, Table 1 · its 4,405 validation clips; ours on the same clips, by the paper's script** | | | | | | | | | | | | | |
| AvatarPoser | – | – | 0.116 | 0.068 | 0.240 |  |  |  |  | 7.85 | 0.042 | 0.872 | 0.082 |
| EgoEgo | – | – | 0.130 | 0.075 | 0.272 |  |  |  |  | 3.90 | 0.033 | 0.858 | 0.068 |
| EgoAllo | – | – | 0.163 | 0.071 | 0.273 |  |  |  |  | 4.10 | 0.056 | 0.885 | 0.043 |
| UniEgoMotion | **0.260** | 0.058 | 0.100 | **0.053** | **0.180** |  |  |  |  | **3.62** | **0.027** | **0.918** | **0.027** |
| `steerv1`, trained on Ego-Exo4D (ours) | 0.286 | **0.047** | **0.093** | **0.053** | 0.175 ‡ | 0.147 | 0.508 | 0.087 | 0.096 | 7.57 | 0.037 | 0.907 | 0.103 |
| **Ego-Exo4D · EgoForce paper, Table 1 · EE4D-Motion at 10 fps, whole sequences, head and wrist poses given; ours as in the first block: 8 s clips, no wrists** | | | | | | | | | | | | | |
| EgoAllo |  | – | 0.168 |  |  | 0.079 | 0.612 |  |  |  |  | 0.869 | 0.045 |
| UniEgoMotion |  | **0.034** | 0.091 |  |  | 0.089 | 0.497 |  |  |  |  | 0.917 | 0.024 |
| EgoForce, online |  | 0.072 | 0.073 |  |  | 0.076 | 0.138 |  |  |  |  | 0.987 | 0.016 |
| EgoForce, offline |  | 0.036 | **0.042** |  |  | **0.044** | **0.059** |  |  |  |  | **0.991** | **0.012** |
| `steerv1`, trained on Ego-Exo4D (ours) |  | 0.047 | 0.093 |  |  | 0.147 | 0.508 |  |  |  |  | 0.907 | 0.103 |
| **Nymeria · EgoPriMo paper, Table I · its clips are not published; ours on our 3,663 held-out clips · MPJPE after one fit over the sequence** | | | | | | | | | | | | | |
| EgoAllo (retrained by that paper's authors) |  |  | 0.189 | 0.123 |  |  |  | 0.535 | 0.944 |  |  |  |  |
| EgoEgo (retrained by that paper's authors) |  |  | 0.192 | 0.133 |  |  |  | 0.504 | 0.886 |  |  |  |  |
| UniEgoMotion (retrained by that paper's authors) |  |  | 0.389 | 0.111 |  |  |  | 1.063 | 1.823 |  |  |  |  |
| EgoPriMo |  |  | 0.176 | 0.075 |  |  |  | 0.426 | 0.810 |  |  |  |  |
| `steerv1` (ours) | 0.527 | 0.064 | **0.089** | **0.065** | 0.269 ‡ |  |  | **0.127** | **0.152** | 2.68 † | 0.040 † | 0.870 | 0.193 |

- Empty: the paper does not report that measure. The flat hands are never marked as best.
- MPJPE: mean joint error; in the Nymeria block after one fit over the whole sequence, as that paper defines it (ours without a fit: 0.126). MPJPE-PA: after a fit per frame. Root: the pelvis after matching the first frame, mean and at the end; the paper's 0.4 to 1.8 m point to longer sequences than our 8 s, so those two columns do not compare in size. Foot Slide in mm per frame.
- EgoForce reconstructs only, so it is in this table alone. Wrist Err.: distance of the two wrists; Joint Rot. Err.: difference of the joints' rotations (Frobenius norm), over 22 joints. Its protocol is not UniEgoMotion's: EE4D-Motion at 10 fps, errors over whole sequences, head and wrist poses given; its online version sees no future, the offline one does. The paper does not say how its EgoAllo and UniEgoMotion rows were made (UniEgoMotion: 0.091 there, 0.100 in its own paper). The released UniEgoMotion scored by us in UniEgoMotion's protocol gives MPJPE 0.100, wrists 0.153, rotation 0.499. The paper's numbers were checked against its arXiv page on 17 Dec.
- ‡ ours has no fingers; flat hands are written out. † with a floor per clip: our Nymeria conversion has no scanned floor.
- Ours is drawn as the planner draws, 4 steps and reduced noise. With 20 steps and full noise: MPJPE 0.101 and FID 0.050 on Ego-Exo4D, FID 0.092 on Nymeria.

## Forecasting

the first 2 s are given · metres · lower is better, except Sem. Sim.

**Ego-Exo4D, UniEgoMotion paper, same clips:** ours is best in 3 of 7 measures (MPJPE, MPJPE-PA, Sem. Sim.); UniEgoMotion in 3; Two-stage in 2.  
**Nymeria, EgoPriMo paper, not the same clips or rules:** ours is best in 2 of 6 measures (MPJPE, MPJPE-PA); EgoPriMo in 4.  

| Method | MPJPE ↓ | MPJPE-PA ↓ | MPJPE-H ↓ | Foot Slide ↓ | Foot Contact ↓ | Air ↓ | Sem. Sim. ↑ | FID ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Ego-Exo4D · UniEgoMotion paper, Table 2 · its 4,405 validation clips; ours on the same clips, by the paper's script · errors over 2 to 4 s** | | | | | | | | |
| LSTM | 0.238 | 0.066 | 0.330 | 7.23 | 0.031 |  | 0.849 | 0.058 |
| Two-stage | 0.253 | 0.072 | 0.361 | 3.55 | **0.026** |  | 0.850 | **0.038** |
| UniEgoMotion | 0.206 | 0.071 | **0.308** | **2.60** | **0.026** |  | 0.849 | 0.047 |
| `steerv1`, trained on Ego-Exo4D (ours) | **0.154** | **0.060** | 0.242 ‡ | 5.25 | 0.040 | 0.033 | **0.868** | 0.176 |
| **Nymeria · EgoPriMo paper, Table IV · its clips are not published; ours on our 3,663 held-out clips · ours: errors over the 6 s not given** | | | | | | | | |
| UniEgoMotion (retrained by that paper's authors) | 0.888 | 0.124 |  | 2.72 |  | 0.079 | 0.801 | 0.066 |
| EgoPriMo | 0.456 | 0.111 |  | **1.24** |  | **0.026** | **0.860** | **0.029** |
| `steerv1` (ours) | **0.413** | **0.078** | 0.569 ‡ | 2.46 † | 0.038 † | 0.109 † | 0.819 | 0.278 |

- Empty: the paper does not report that measure. The flat hands are never marked as best. Foot Slide in mm per frame; Air: share of frames with the body off the floor.
- ‡ ours has no fingers; flat hands are written out. † with a floor per clip: our Nymeria conversion has no scanned floor.
- The EgoPriMo paper does not say how much it gives or which seconds it scores. Ours is drawn as the planner draws; with 20 steps and full noise its FID is 0.057 on Ego-Exo4D and 0.106 on Nymeria, its MPJPE 0.184 and 0.502.
- For scale: a body that holds the pose it has at 2 s scores MPJPE 0.142 on Ego-Exo4D and 0.442 on Nymeria.

## Generation

only the first frame is given · metres · lower is better, except Sem. Sim.

**Ego-Exo4D, UniEgoMotion paper, same clips:** ours is best in 3 of 7 measures (MPJPE, MPJPE-PA, Sem. Sim.); LSTM in 1; UniEgoMotion in 2; Two-stage in 1.  
**Ego-Exo4D, EgoPriMo paper, not the same clips or rules:** ours is best in 3 of 6 measures (MPJPE, MPJPE-PA, Air); EgoPriMo in 3.  
**Nymeria, EgoPriMo paper, not the same clips or rules:** ours is best in 1 of 6 measures (MPJPE-PA); EgoPriMo in 5.  

| Method | MPJPE ↓ | MPJPE-PA ↓ | MPJPE-H ↓ | Foot Slide ↓ | Foot Contact ↓ | Air ↓ | Sem. Sim. ↑ | FID ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Ego-Exo4D · UniEgoMotion paper, Table 2 · its 4,405 validation clips; ours on the same clips, by the paper's script · errors over 0 to 2 s** | | | | | | | | |
| LSTM | 0.216 | 0.067 | **0.308** | 6.83 | 0.028 |  | 0.809 | 0.090 |
| Two-stage | 0.222 | 0.072 | 0.323 | 4.35 | 0.026 |  | 0.822 | **0.037** |
| UniEgoMotion | 0.226 | 0.070 | 0.321 | **2.89** | **0.025** |  | 0.817 | 0.043 |
| `steerv1`, trained on Ego-Exo4D (ours) | **0.179** | **0.062** | 0.268 ‡ | 3.39 | 0.042 | 0.029 | **0.824** | 0.326 |
| **Ego-Exo4D · EgoPriMo paper, Table II · errors over the whole clip** | | | | | | | | |
| UniEgoMotion (retrained by that paper's authors) | 0.488 | 0.116 |  | 1.84 |  | 0.055 | 0.836 | 0.041 |
| EgoPriMo | 0.452 | 0.106 |  | **1.42** |  | 0.041 | **0.852** | **0.035** |
| `steerv1`, trained on Ego-Exo4D (ours) | **0.281** | **0.063** | 0.372 ‡ | 3.39 | 0.042 | **0.029** | 0.824 | 0.326 |
| **Nymeria · EgoPriMo paper, Table II · its clips are not published; ours on our 3,663 held-out clips · errors over the whole clip** | | | | | | | | |
| UniEgoMotion (retrained by that paper's authors) | 1.168 | 0.127 |  | 4.37 |  | 0.091 | 0.689 | 0.086 |
| EgoPriMo | **0.477** | 0.113 |  | **1.26** |  | **0.024** | **0.855** | **0.032** |
| `steerv1` (ours) | 0.505 | **0.079** | 0.654 ‡ | 2.63 † | 0.040 † | 0.111 † | 0.788 | 0.358 |

- Empty: the paper does not report that measure. The flat hands are never marked as best. Foot Slide in mm per frame; Air: share of frames with the body off the floor.
- ‡ ours has no fingers; flat hands are written out. † with a floor per clip: our Nymeria conversion has no scanned floor.
- Ours is drawn as the planner draws; with 20 steps and full noise its FID is 0.061 on Ego-Exo4D and 0.110 on Nymeria, its MPJPE over 0 to 2 s 0.216 on Ego-Exo4D and over the whole clip 0.609 on Nymeria.
- For scale: a body that holds its starting pose scores MPJPE 0.132 over 0 to 2 s on Ego-Exo4D and 0.521 over the whole clip on Nymeria.
