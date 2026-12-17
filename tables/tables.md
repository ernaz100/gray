# Comparison tables in the layout of the two papers

Built 16 and 17 Dec 2026. Our Nymeria rows were written again in the night of 16 Dec with the recorded person's body shape, each steer model with both samplings, and scored with the paper's script, `semantic.py` (similarity and FID, TMR) and `foot_floor.py` (the foot measures with a floor per clip). `uem_columns.py` gathers the numbers of our rows into `uem_columns.json`, which this file is built from; the printed rows are typed in from the papers.

## Reconstruction, in the layout of the UniEgoMotion paper (its Table 1)

given every image and the whole head path · metres · lower is better, except Semantic Sim.

The paper's columns, its printed rows, and our rows beneath. Cells without a number say what they need.

| Method | Head Rot. Err. | Head Trans. Err. | MPJPE | MPJPE-PA | MPJPE-H | Foot Slide | Foot Contact | Semantic Sim. (↑) | FID | Source |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Printed in the paper: Ego-Exo4D validation, 4,400 clips** | | | | | | | | | | |
| AvatarPoser | - | - | 0.116 | 0.068 | 0.240 | 7.85 | 0.042 | 0.872 | 0.082 | paper (read 16 Dec) |
| EgoEgo | - | - | 0.130 | 0.075 | 0.272 | 3.90 | 0.033 | 0.858 | 0.068 | paper (read 16 Dec) |
| EgoAllo | - | - | 0.163 | 0.071 | 0.273 | 4.10 | 0.056 | 0.885 | 0.043 | paper (read 16 Dec) |
| UniEgoMotion | 0.260 | 0.058 | 0.100 | 0.053 | 0.180 | 3.62 | 0.027 | 0.918 | 0.027 | paper (read 16 Dec) |
| Transformer Encoder | 0.280 | 0.076 | 0.115 | 0.056 | 0.189 | 4.48 | 0.029 | 0.912 | 0.017 | paper (read 16 Dec) |
| 1D U-Net | 0.338 | 0.109 | 0.145 | 0.061 | 0.224 | 5.86 | 0.032 | 0.900 | 0.019 | paper (read 16 Dec) |
| Global Motion Repre. | 0.275 | 0.051 | 0.101 | 0.057 | 0.192 | 3.73 | 0.025 | 0.912 | 0.024 | paper (read 16 Dec) |
| Pelvis-centric Repre. | 0.398 | 0.138 | 0.166 | 0.054 | 0.241 | 3.66 | 0.028 | 0.909 | 0.030 | paper (read 16 Dec) |
| CLIP encoder | 0.269 | 0.062 | 0.107 | 0.056 | 0.191 | 4.03 | 0.032 | 0.911 | 0.021 | paper (read 16 Dec) |
| EgoVideo encoder | 0.332 | 0.101 | 0.132 | 0.060 | 0.211 | 4.73 | 0.032 | 0.897 | 0.041 | paper (read 16 Dec) |
| **Ours, on the paper's clips (4,405), scored with the paper's script** | | | | | | | | | | |
| UniEgoMotion as released, scored here | 0.259 | 0.058 | 0.100 | 0.053 | 0.180 | 3.58 | 0.027 | 0.918 | 0.028 | stored metric file (read 16 Dec); notes of 27 Nov |
| Earlier two-model chain, trained on these data (`ee-v2`) | 0.356 | 0.062 | 0.104 | 0.061 | 0.207 ‡ | 11.72 § | 0.052 § | 0.889 | 0.070 | stored metric file (read 16 Dec); notes of 27 Nov |
| UniEgoMotion retrained by us on Nymeria and Ego-Exo4D (`uem-mix-v1`) | 0.344 | 0.146 | 0.172 | 0.064 | 0.261 | 5.34 | 0.057 | 0.886 | 0.049 | metric files, read 17 Dec (`uem_columns.py`) |
| The same with V-JEPA 2 image features (`ee-v3`) | 0.354 | 0.062 | 0.099 | 0.057 | 0.179 ‡ | 12.14 § | 0.053 § | 0.899 | 0.069 | metric files, read 17 Dec (`uem_columns.py`) |
| `steerv1`'s model trained on these data, no text (`steer-ee-v1`), 20 steps and full noise | 0.348 | 0.051 | 0.101 | 0.061 | 0.208 ‡ | 9.17 | 0.035 | being computed | being computed | metric files, read 17 Dec (`uem_columns.py`) |
| `steer-ee-v1`, drawn as the planner draws | 0.286 | 0.047 | 0.093 | 0.053 | 0.175 ‡ | 7.57 | 0.037 | being computed | being computed | metric files, read 17 Dec (`uem_columns.py`) |
| The same model with DINOv3 image features (`steer-ee-dino3`), 20 steps and full noise | 0.347 | 0.052 | 0.112 | 0.069 | 0.246 ‡ | 9.17 | 0.036 | being computed | being computed | metric files, read 17 Dec (`uem_columns.py`) |
| `steer-ee-dino3`, drawn as the planner draws | 0.283 | 0.049 | 0.103 | 0.059 | 0.204 ‡ | 7.46 | 0.042 | being computed | being computed | metric files, read 17 Dec (`uem_columns.py`) |
| `steerv1`, `steerv2`, our EgoPriMo, as trained on Nymeria | not run on these clips: trained with sentences, which these clips do not have (the paper has no EgoPriMo reconstruction number on Ego-Exo4D either) |  |  |  |  |  |  |  |  |  |
| **Ours, on other clips: 3,663 held-out Nymeria clips, same script (not the paper's data); our bodies written with the recorded person's shape** | | | | | | | | | | |
| `steerv1`, drawn as the planner draws | 0.527 | 0.064 | 0.126 | 0.065 | 0.269 ‡ | 2.68 † | 0.040 † | 0.870 | 0.193 | metric files, read 17 Dec (`uem_columns.py`) |
| `steerv1`, drawn with 20 steps and full noise | 0.586 | 0.070 | 0.135 | 0.071 | 0.303 ‡ | 3.58 † | 0.042 † | 0.876 | 0.092 | metric files, read 17 Dec (`uem_columns.py`) |
| `steerv2`, drawn as the planner draws | 0.556 | 0.077 | 0.132 | 0.066 | 0.283 ‡ | 3.22 † | 0.041 † | 0.879 | 0.125 | metric files, read 17 Dec (`uem_columns.py`) |
| `steerv2`, drawn with 20 steps and full noise | 0.597 | 0.085 | 0.141 | 0.072 | 0.309 ‡ | 4.44 † | 0.043 † | 0.872 | 0.110 | metric files, read 17 Dec (`uem_columns.py`) |
| EgoPriMo, our reimplementation | 0.601 | 0.069 | 0.129 | 0.067 | 0.290 ‡ | 1.42 † | 0.043 † | 0.889 | 0.078 | metric files, read 17 Dec (`uem_columns.py`) |
| EgoPriMo as printed in its paper (its own clips; MPJPE there is after one fit per sequence) | not reported | not reported | 0.176 | 0.075 | not reported | not reported | not reported | not reported | not reported | paper (read 16 Dec) |
| UniEgoMotion with a sentence, trained by us on Nymeria (`uem-text-v1`) | 0.491 | 0.063 | 0.135 | 0.068 | 0.294 | 4.30 † | 0.062 † | 0.892 | 0.030 | metric files, read 17 Dec (`uem_columns.py`) |
| The same model, the sentence withheld | 0.524 | 0.062 | 0.149 | 0.077 | 0.329 | 4.87 † | 0.067 † | 0.861 | 0.034 | metric files, read 17 Dec (`uem_columns.py`) |
| UniEgoMotion retrained by us (`uem-mix-v1`) | 0.543 | 0.127 | 0.189 | 0.079 | 0.360 | 3.62 † | 0.084 † | 0.847 | 0.057 | metric files, read 17 Dec (`uem_columns.py`) |
| UniEgoMotion as released (never trained on Nymeria) | 0.663 | 0.155 | 0.234 | 0.096 | 0.420 | 10.34 † | 0.094 † | 0.753 | 0.345 | metric files, read 17 Dec (`uem_columns.py`) |
| Earlier two-model chain trained on Ego-Exo4D only (`ee-v2`) | 0.738 | 0.130 | 0.198 | 0.103 | 0.406 ‡ | 14.84 † | 0.103 † | 0.753 | 0.251 | metric files, read 17 Dec (`uem_columns.py`) |
| The recorded bodies themselves |  |  |  |  |  | 2.11 † | 0.038 † |  |  | `foot_floor.py`, 17 Dec |
| The recorded bodies through our decoder, no model | being computed |  |  |  |  |  |  |  |  | metric files, read 17 Dec (`uem_columns.py`) |
| Earlier two-model chain trained on Nymeria (`head-v5`, `motion-v1`) | never written out in this format |  |  |  |  |  |  |  |  |  |
| **The same Nymeria clips, our rows as first written: average body shape (the rows of these tables until 16 Dec)** | | | | | | | | | | |
| `steerv1`, drawn as the planner draws | 0.527 | 0.071 | 0.131 | 0.069 | 0.268 ‡ | 10.35 † | 0.073 † | 0.861 | 0.227 | metric files, read 17 Dec (`uem_columns.py`) |
| `steerv1`, drawn with 20 steps and full noise | 0.586 | 0.077 | 0.138 | 0.074 | 0.298 ‡ | 12.58 † | 0.068 † | 0.868 | 0.126 | metric files, read 17 Dec (`uem_columns.py`) |
| `steerv2`, drawn as the planner draws | 0.556 | 0.082 | 0.134 | 0.069 | 0.276 ‡ | 11.75 † | 0.066 † | 0.870 | 0.156 | metric files, read 17 Dec (`uem_columns.py`) |
| `steerv2`, first training (9 Dec) | 0.517 | 0.074 | 0.132 | 0.069 | 0.271 ‡ | 11.83 † | 0.070 † | 0.863 | 0.212 | metric files, read 17 Dec (`uem_columns.py`) |
| EgoPriMo, our reimplementation | 0.601 | 0.075 | 0.131 | 0.070 | 0.280 ‡ | 7.98 † | 0.069 † | 0.880 | 0.110 | metric files, read 17 Dec (`uem_columns.py`) |
| The recorded bodies through our decoder, no model | 0.390 | 0.072 | 0.062 | 0.031 | 0.089 ‡ | 8.95 † | 0.070 † | 0.953 | 0.094 | metric files, read 17 Dec (`uem_columns.py`) |

- **Where the printed rows come from:** arXiv 2508.01126v2 (ICCV 2025), Tables 1 and 2, read in the paper's text on 16 Dec and checked against the page on arxiv.org. Its data: Ego-Exo4D as the authors prepared it (EE4D-Motion), validation clips of 8 s at 10 frames a second, one every 20 s, "4400 validation samples". The baselines in its tables were retrained by its authors on that data.
- **The measures:** All from the paper's own script (`eval/metrics.py`, `eval/compute_3d_metrics.py`, on this machine). MPJPE: mean distance of the 22 body joints, in metres, in the world, no fit. MPJPE-PA: the same after fitting each frame to the recorded pose with rotation, shift and scale. MPJPE-H: the same distance for the 30 hand joints. Head Rot. Err.: size (Frobenius norm) of the difference between predicted and recorded rotation of the head joint, no unit. Head Trans. Err.: distance of the left-eye point, metres. Foot Slide: how far ankles and toes move sideways per frame while within 8 cm (ankle) or 4 cm (toe) of the floor, weighted more the lower they are, in mm per frame at 10 frames a second. Foot Contact: mean distance of the body's lowest point from the floor, metres (floating and sinking both count). Semantic Sim.: similarity of generated and recorded motion in the feature space of a text-and-motion model (TMR), (1 + cosine) / 2. FID: distance between the two sets of such features. Both computed 16 Dec with `tables/semantic.py`, which follows the paper's script and the published TMR model; for the released model it gives 0.918 / 0.028, 0.849 / 0.047 and 0.817 / 0.044 (reconstruction, forecasting, generation), where the paper prints 0.918 / 0.027, 0.849 / 0.047 and 0.817 / 0.043.
- **Check of the scoring:** The released model scored here gives the paper's printed row to within 0.002 m and 0.04 of Foot Slide in all three tasks, so the columns are matched to the script's outputs correctly.
- **The steer model on the paper's clips:** `steer-ee-v1` is `steerv1`'s network with one window of 8 s, trained by us on the paper's training data (EE4D-Motion) for 80,000 steps, no text; it reads the paper's own DINOv2 token per frame (`steer-ee-dino3`: DINOv3 of the pinhole view with its grid, as `steerv1` on Nymeria). Written out through our decoder with the recorded person's shape and flat hands, in both samplings.
- **Clips:** The printed rows and our rows under "on the paper's clips" are on the same 4,405 clips. The rows under "held-out Nymeria" are on other data: 3,663 clips of 8 s from 109 Nymeria recordings in homes held out from training, the ones that have a narration sentence (of 4,909; 7 % of them end before 8 s). Nymeria is mostly walking; every model's error is larger there. Not to be read against the printed rows.
- **What each method is given:** UniEgoMotion as released, `uem-mix-v1` and the chains trained on Ego-Exo4D: images and head path, no text. `uem-text-v1`: also the sentence under way at the clip's first frame (all 3,663 clips have one). `steerv1`, `steerv2`: also one sentence, the one begun last before the clip. Our EgoPriMo: also every sentence that overlaps the 8 s. `steerv2` is the training in use since 10 Dec (`steerv2-expect80`). `steerv1` and `steerv2` make 5 s per window: reconstruction joins two windows; generation and forecasting use two chained windows for the 8 s.
- **Number of samples:** One sample per clip in every row of ours. The paper does not say how many it draws; its released script draws one (seed 62). No best-of-several anywhere. Sampling: UniEgoMotion 1,000 steps; our EgoPriMo 50 steps; the Ego-Exo4D chains 20 steps. `steerv1` and `steerv2` have two rows each: as the planner draws them in the closed loop (4 steps, starting noise 0.5 for the head path and 0.3 for the body), and with 20 steps and full noise.
- **Body shape and noise decide our FID:** Until 16 Dec every body of ours was written out with the average body shape; the paper's code writes its predictions with the recorded person's shape. Our Nymeria rows were written again that way in the night of 16 Dec (the earlier rows are kept in a group of their own). One frozen decoder writes every body of ours: the recorded bodies through it, no model, score FID 0.058 and MPJPE 0.054 with the person's shape (0.094 and 0.062 with the average one), and no row of ours can be below that. Reduced starting noise gives the lowest joint error and too little motion: `steerv1` scores FID 0.193 / 0.278 / 0.358 (reconstruction / forecasting / generation) as the planner draws and 0.092 / 0.106 / 0.110 with 20 steps and full noise, at a joint error 1 to 4 cm higher.
- **Our EgoPriMo is a reimplementation:** No code was released. The paper has no numbers in this paper's windows; its own 8 s numbers are in the second table and repeated beside the row.
- **‡ Hands:** `steerv1`, `steerv2`, the chains and our EgoPriMo have no hands; flat hands are written out. Their MPJPE-H says where the wrists are, nothing about fingers.
- **† Floor on Nymeria:** Our conversion of Nymeria has no scanned floor: it took one height per 60 s of recording, and the ground under the person changes within that (steps, stairs, drift). Against that stored floor the recorded bodies themselves score Foot Slide 0.86, Foot Contact 0.123 m and are off the floor in 38 % of the frames (Ego-Exo4D: 4.36, 0.031 m, 13 %). The Nymeria rows therefore use a floor per clip: the 5th percentile over the clip of the recorded body's lowest point, plus 2.9 cm, where Ego-Exo4D's floor lies by the same rule (`tables/foot_floor.py`; the measures themselves are the paper's functions). The recorded bodies then score 2.11, 0.038 m and 14 %. Two cautions: a clip on stairs has no single floor, and the floor comes from the recorded body, so a generated body that stands on the stored floor instead counts as floating or sunk. Against the stored floor, in generation (Foot Slide / Foot Contact / off the floor): as released 2.89 / 0.021 m / 11 %, `uem-mix-v1` 1.71 / 0.164 m / 35 %, `uem-text-v1` 0.65 / 0.125 m / 41 %.
- **§ The Ego-Exo4D chain stands low:** Its exported body is about 2 cm too low (average body shape, and the motion autoencoder), which the two foot measures punish. With the height set from its ankles: Foot Slide 3.57 / 3.58 / 3.55 and Foot Contact 0.015 (reconstruction / forecasting / generation), at MPJPE 0.116 / 0.204 / 0.228.
- **One training each:** No row of ours has a second training run or seed. `uem-mix-v1` ran its last 108,000 steps at the full learning rate, unlike the original. `uem-text-v1` is UniEgoMotion's code with a text input added by us, trained on Nymeria only (785,400 steps, finished 16 Dec).

## Forecasting, in the layout of the UniEgoMotion paper (its Table 2, left half)

given the images and the head path of the first 2 s · metres · J: MPJPE, J-PA: MPJPE-PA, J-H: MPJPE-H over 2 to 4 s; FS: Foot Slide, FC: Foot Contact, SS: Semantic Similarity, FID over the clip

The paper scores the joint errors over the first 2 s that are predicted (2 to 4 s) and the other measures over the whole clip.

| Method | J (2-4s) | J-PA (2-4s) | J-H (2-4s) | FS | FC | SS (↑) | FID | Source |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Printed in the paper: Ego-Exo4D validation, 4,400 clips** | | | | | | | | |
| LSTM | 0.238 | 0.066 | 0.330 | 7.23 | 0.031 | 0.849 | 0.058 | paper (read 16 Dec) |
| Two-stage∗ | 0.253 | 0.072 | 0.361 | 3.55 | 0.026 | 0.850 | 0.038 | paper (read 16 Dec) |
| UniEgoMotion | 0.206 | 0.071 | 0.308 | 2.60 | 0.026 | 0.849 | 0.047 | paper (read 16 Dec) |
| Transformer Encoder | 0.213 | 0.073 | 0.315 | 3.13 | 0.027 | 0.846 | 0.041 | paper (read 16 Dec) |
| 1D U-Net | 0.239 | 0.075 | 0.346 | 4.11 | 0.027 | 0.840 | 0.056 | paper (read 16 Dec) |
| Global Motion Repre. | 0.293 | 0.076 | 0.405 | 3.16 | 0.027 | 0.841 | 0.046 | paper (read 16 Dec) |
| Pelvis-centric Repre. | 0.245 | 0.074 | 0.354 | 3.56 | 0.030 | 0.838 | 0.042 | paper (read 16 Dec) |
| CLIP encoder | 0.214 | 0.073 | 0.315 | 3.75 | 0.030 | 0.844 | 0.043 | paper (read 16 Dec) |
| EgoVideo encoder | 0.228 | 0.077 | 0.331 | 3.65 | 0.030 | 0.835 | 0.060 | paper (read 16 Dec) |
| **Ours, on the paper's clips (4,405), scored with the paper's script** | | | | | | | | |
| UniEgoMotion as released, scored here | 0.205 | 0.070 | 0.310 | 2.61 | 0.026 | 0.849 | 0.047 | stored metric file (read 16 Dec); notes of 27 Nov |
| Earlier two-model chain, trained on these data (`ee-v2`) | 0.196 | 0.071 | 0.309 ‡ | 11.39 § | 0.052 § | 0.847 | 0.075 | stored metric file (read 16 Dec); notes of 27 Nov |
| UniEgoMotion retrained by us on Nymeria and Ego-Exo4D (`uem-mix-v1`) | 0.260 | 0.080 | 0.366 | 6.89 | 0.062 | 0.818 | 0.083 | metric files, read 17 Dec (`uem_columns.py`) |
| The same with V-JEPA 2 image features (`ee-v3`) | 0.193 | 0.069 | 0.294 ‡ | 11.48 § | 0.052 § | 0.851 | 0.074 | metric files, read 17 Dec (`uem_columns.py`) |
| `steerv1`'s model trained on these data, no text (`steer-ee-v1`), 20 steps and full noise | 0.184 | 0.069 | 0.297 ‡ | 9.01 | 0.035 | being computed | being computed | metric files, read 17 Dec (`uem_columns.py`) |
| `steer-ee-v1`, drawn as the planner draws | 0.154 | 0.060 | 0.242 ‡ | 5.25 | 0.040 | being computed | being computed | metric files, read 17 Dec (`uem_columns.py`) |
| The same model with DINOv3 image features (`steer-ee-dino3`), 20 steps and full noise | 0.196 | 0.076 | 0.323 ‡ | 9.13 | 0.038 | being computed | being computed | metric files, read 17 Dec (`uem_columns.py`) |
| `steer-ee-dino3`, drawn as the planner draws | 0.165 | 0.064 | 0.264 ‡ | 5.05 | 0.046 | being computed | being computed | metric files, read 17 Dec (`uem_columns.py`) |
| A body that holds the pose it starts from (the recorded one) | being computed |  |  |  |  |  |  |  |
| `steerv1`, `steerv2`, our EgoPriMo, as trained on Nymeria | not run on these clips: trained with sentences, which these clips do not have |  |  |  |  |  |  |  |
| **Ours, on other clips: 3,663 held-out Nymeria clips, same script (not the paper's data); our bodies written with the recorded person's shape** | | | | | | | | |
| `steerv1`, drawn as the planner draws | 0.195 | 0.074 | 0.340 ‡ | 2.46 † | 0.038 † | 0.819 | 0.278 | metric files, read 17 Dec (`uem_columns.py`) |
| `steerv1`, drawn with 20 steps and full noise | 0.232 | 0.082 | 0.399 ‡ | 3.91 † | 0.041 † | 0.825 | 0.106 | metric files, read 17 Dec (`uem_columns.py`) |
| `steerv2`, drawn as the planner draws | 0.203 | 0.076 | 0.358 ‡ | 3.11 † | 0.040 † | 0.827 | 0.166 | metric files, read 17 Dec (`uem_columns.py`) |
| `steerv2`, drawn with 20 steps and full noise | 0.240 | 0.084 | 0.409 ‡ | 4.92 † | 0.047 † | 0.821 | 0.128 | metric files, read 17 Dec (`uem_columns.py`) |
| EgoPriMo, our reimplementation | 0.231 | 0.081 | 0.401 ‡ | 1.66 † | 0.044 † | 0.840 | 0.081 | metric files, read 17 Dec (`uem_columns.py`) |
| EgoPriMo as printed in its paper | not reported in this window; over its own 8 s clips: MPJPE 0.456, PA-MPJPE 0.111 (second table) |  |  |  |  |  |  | paper (read 16 Dec) |
| UniEgoMotion with a sentence, trained by us on Nymeria (`uem-text-v1`) | 0.313 | 0.088 | 0.461 | 5.41 † | 0.098 † | 0.809 | 0.046 | metric files, read 17 Dec (`uem_columns.py`) |
| The same model, the sentence withheld | 0.390 | 0.104 | 0.545 | 5.97 † | 0.116 † | 0.739 | 0.071 | metric files, read 17 Dec (`uem_columns.py`) |
| UniEgoMotion retrained by us (`uem-mix-v1`) | 0.393 | 0.106 | 0.545 | 6.68 † | 0.113 † | 0.724 | 0.108 | metric files, read 17 Dec (`uem_columns.py`) |
| UniEgoMotion as released (never trained on Nymeria) | 0.432 | 0.110 | 0.577 | 9.08 † | 0.104 † | 0.680 | 0.398 | metric files, read 17 Dec (`uem_columns.py`) |
| Earlier two-model chain trained on Ego-Exo4D only (`ee-v2`) | 0.355 | 0.107 | 0.528 ‡ | 15.39 † | 0.104 † | 0.702 | 0.272 | metric files, read 17 Dec (`uem_columns.py`) |
| The recorded bodies themselves |  |  |  | 2.11 † | 0.038 † |  |  | `foot_floor.py`, 17 Dec |
| A body that holds the pose it starts from (the recorded one) | 0.197 | 0.046 | 0.283 | being computed | being computed | being computed | being computed | metric files, read 17 Dec (`uem_columns.py`) |
| Earlier two-model chain trained on Nymeria (`head-v5`, `motion-v1`) | never written out in this format |  |  |  |  |  |  |  |
| **The same Nymeria clips, our rows as first written: average body shape (the rows of these tables until 16 Dec)** | | | | | | | | |
| `steerv1`, drawn as the planner draws | 0.198 | 0.078 | 0.341 ‡ | 8.04 † | 0.068 † | 0.810 | 0.310 | metric files, read 17 Dec (`uem_columns.py`) |
| `steerv2`, drawn as the planner draws | 0.204 | 0.080 | 0.350 ‡ | 10.47 † | 0.064 † | 0.819 | 0.196 | metric files, read 17 Dec (`uem_columns.py`) |
| `steerv2`, first training (9 Dec) | 0.208 | 0.080 | 0.356 ‡ | 9.86 † | 0.072 † | 0.813 | 0.271 | metric files, read 17 Dec (`uem_columns.py`) |
| EgoPriMo, our reimplementation | 0.232 | 0.084 | 0.393 ‡ | 7.15 † | 0.066 † | 0.832 | 0.114 | metric files, read 17 Dec (`uem_columns.py`) |

- **As for reconstruction:** The lines under the reconstruction table hold here too: the measures, the clips, what each method is given, one sample, hands (‡), the floor on Nymeria (†), the low-standing chain (§).
- **Windows of ours:** `steerv1` and `steerv2` are given the first 2 s and a sentence and make 3 s more per window; the 8 s are two chained windows (the second is given the generated 3 to 5 s).
- **∗:** The paper's two-stage baseline: a trajectory model first, then the body.

## Generation, in the layout of the UniEgoMotion paper (its Table 2, right half)

given the first image only · metres · J, J-PA, J-H over 0 to 2 s; FS, FC, SS, FID over the clip

The paper scores the joint errors over the first 2 s and the other measures over the whole clip.

| Method | J (0-2s) | J-PA (0-2s) | J-H (0-2s) | FS | FC | SS (↑) | FID | Source |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Printed in the paper: Ego-Exo4D validation, 4,400 clips** | | | | | | | | |
| LSTM | 0.216 | 0.067 | 0.308 | 6.83 | 0.028 | 0.809 | 0.090 | paper (read 16 Dec) |
| Two-stage∗ | 0.222 | 0.072 | 0.323 | 4.35 | 0.026 | 0.822 | 0.037 | paper (read 16 Dec) |
| UniEgoMotion | 0.226 | 0.070 | 0.321 | 2.89 | 0.025 | 0.817 | 0.043 | paper (read 16 Dec) |
| Transformer Encoder | 0.231 | 0.072 | 0.330 | 3.40 | 0.026 | 0.814 | 0.034 | paper (read 16 Dec) |
| 1D U-Net | 0.259 | 0.079 | 0.360 | 4.06 | 0.029 | 0.802 | 0.035 | paper (read 16 Dec) |
| Global Motion Repre. | 0.228 | 0.072 | 0.328 | 3.65 | 0.025 | 0.821 | 0.035 | paper (read 16 Dec) |
| Pelvis-centric Repre. | 0.232 | 0.071 | 0.327 | 3.94 | 0.029 | 0.814 | 0.039 | paper (read 16 Dec) |
| CLIP encoder | 0.238 | 0.073 | 0.333 | 3.57 | 0.028 | 0.816 | 0.037 | paper (read 16 Dec) |
| EgoVideo encoder | 0.236 | 0.074 | 0.322 | 3.50 | 0.030 | 0.812 | 0.059 | paper (read 16 Dec) |
| **Ours, on the paper's clips (4,405), scored with the paper's script** | | | | | | | | |
| UniEgoMotion as released, scored here | 0.225 | 0.070 | 0.319 | 2.87 | 0.025 | 0.817 | 0.044 | stored metric file (read 16 Dec); notes of 27 Nov |
| Earlier two-model chain, trained on these data (`ee-v2`) | 0.218 | 0.073 | 0.332 ‡ | 11.28 § | 0.053 § | 0.812 | 0.079 | stored metric file (read 16 Dec); notes of 27 Nov |
| UniEgoMotion retrained by us on Nymeria and Ego-Exo4D (`uem-mix-v1`) | 0.265 | 0.079 | 0.373 | 8.62 | 0.067 | 0.787 | 0.080 | metric files, read 17 Dec (`uem_columns.py`) |
| The same with V-JEPA 2 image features (`ee-v3`) | 0.203 | 0.071 | 0.305 ‡ | 11.45 § | 0.053 § | 0.817 | 0.076 | metric files, read 17 Dec (`uem_columns.py`) |
| `steerv1`'s model trained on these data, no text (`steer-ee-v1`), 20 steps and full noise | 0.216 | 0.072 | 0.328 ‡ | 9.03 | 0.037 | being computed | being computed | metric files, read 17 Dec (`uem_columns.py`) |
| `steer-ee-v1`, drawn as the planner draws | 0.179 | 0.062 | 0.268 ‡ | 3.39 | 0.042 | being computed | being computed | metric files, read 17 Dec (`uem_columns.py`) |
| The same model with DINOv3 image features (`steer-ee-dino3`), 20 steps and full noise | 0.250 | 0.079 | 0.368 ‡ | 8.91 | 0.041 | being computed | being computed | metric files, read 17 Dec (`uem_columns.py`) |
| `steer-ee-dino3`, drawn as the planner draws | 0.196 | 0.067 | 0.290 ‡ | 2.37 | 0.051 | being computed | being computed | metric files, read 17 Dec (`uem_columns.py`) |
| A body that holds the pose it starts from (the recorded one) | being computed |  |  |  |  |  |  |  |
| `steerv1`, `steerv2`, our EgoPriMo, as trained on Nymeria | not run on these clips: trained with sentences, which these clips do not have |  |  |  |  |  |  |  |
| **Ours, on other clips: 3,663 held-out Nymeria clips, same script (not the paper's data); our bodies written with the recorded person's shape** | | | | | | | | |
| `steerv1`, drawn as the planner draws | 0.227 | 0.076 | 0.365 ‡ | 2.63 † | 0.040 † | 0.788 | 0.358 | metric files, read 17 Dec (`uem_columns.py`) |
| `steerv1`, drawn with 20 steps and full noise | 0.266 | 0.085 | 0.431 ‡ | 4.31 † | 0.047 † | 0.797 | 0.110 | metric files, read 17 Dec (`uem_columns.py`) |
| `steerv2`, drawn as the planner draws | 0.231 | 0.078 | 0.376 ‡ | 3.70 † | 0.041 † | 0.799 | 0.201 | metric files, read 17 Dec (`uem_columns.py`) |
| `steerv2`, drawn with 20 steps and full noise | 0.271 | 0.086 | 0.435 ‡ | 5.48 † | 0.053 † | 0.795 | 0.131 | metric files, read 17 Dec (`uem_columns.py`) |
| EgoPriMo, our reimplementation | 0.304 | 0.087 | 0.452 ‡ | 4.12 † | 0.061 † | 0.805 | 0.087 | metric files, read 17 Dec (`uem_columns.py`) |
| EgoPriMo as printed in its paper | not reported in this window; over its own 8 s clips: MPJPE 0.477, PA-MPJPE 0.113 (second table) |  |  |  |  |  |  | paper (read 16 Dec) |
| UniEgoMotion with a sentence, trained by us on Nymeria (`uem-text-v1`) | 0.406 | 0.089 | 0.542 | 6.30 † | 0.160 † | 0.787 | 0.034 | metric files, read 17 Dec (`uem_columns.py`) |
| The same model, the sentence withheld | 0.577 | 0.110 | 0.697 | 5.84 † | 0.218 † | being computed | being computed | metric files, read 17 Dec (`uem_columns.py`) |
| UniEgoMotion retrained by us (`uem-mix-v1`) | 0.580 | 0.109 | 0.704 | 7.00 † | 0.233 † | 0.667 | 0.089 | metric files, read 17 Dec (`uem_columns.py`) |
| UniEgoMotion as released (never trained on Nymeria) | 0.465 | 0.107 | 0.602 | 9.05 † | 0.114 † | 0.634 | 0.441 | metric files, read 17 Dec (`uem_columns.py`) |
| Earlier two-model chain trained on Ego-Exo4D only (`ee-v2`) | 0.373 | 0.107 | 0.536 ‡ | 16.38 † | 0.106 † | 0.663 | 0.291 | metric files, read 17 Dec (`uem_columns.py`) |
| The recorded bodies themselves |  |  |  | 2.11 † | 0.038 † |  |  | `foot_floor.py`, 17 Dec |
| A body that holds the pose it starts from (the recorded one) | 0.185 | 0.044 | 0.267 | being computed | being computed | being computed | being computed | metric files, read 17 Dec (`uem_columns.py`) |
| Earlier two-model chain trained on Nymeria (`head-v5`, `motion-v1`) | never written out in this format |  |  |  |  |  |  |  |
| **The same Nymeria clips, our rows as first written: average body shape (the rows of these tables until 16 Dec)** | | | | | | | | |
| `steerv1`, drawn as the planner draws | 0.229 | 0.080 | 0.364 ‡ | 7.25 † | 0.068 † | 0.779 | 0.391 | metric files, read 17 Dec (`uem_columns.py`) |
| `steerv2`, drawn as the planner draws | 0.231 | 0.082 | 0.368 ‡ | 10.44 † | 0.065 † | 0.791 | 0.233 | metric files, read 17 Dec (`uem_columns.py`) |
| `steerv2`, first training (9 Dec) | 0.233 | 0.082 | 0.374 ‡ | 9.31 † | 0.075 † | 0.784 | 0.320 | metric files, read 17 Dec (`uem_columns.py`) |
| EgoPriMo, our reimplementation | 0.305 | 0.090 | 0.445 ‡ | 6.95 † | 0.062 † | 0.797 | 0.120 | metric files, read 17 Dec (`uem_columns.py`) |

- **As for reconstruction:** The lines under the reconstruction table hold here too.
- **Windows of ours:** `steerv1` and `steerv2` are given the first frame and a sentence; the 8 s are two chained windows.
- **Joint error rewards standing still:** On Ego-Exo4D, a body that keeps its first pose scored better than UniEgoMotion and than our chain in an earlier 5 s comparison (notes of 25 Nov). The Nymeria group has that row: the recorded first pose held for the whole clip (forecasting: the pose at 2 s held). No model is given that pose; it shows what not moving scores.
- **∗:** The paper's two-stage baseline: a trajectory model first, then the body.

## Reconstruction on Nymeria, in the layout of the EgoPriMo paper (its Table I)

metres · MPJPE after one fit per sequence · PA-MPJPE after a fit per frame · Root: the pelvis after matching the first frame

Our rows are computed by the paper's definitions on our own held-out clips; the paper's clips are not available.

| Method | MPJPE↓ | PA-MPJPE↓ | Root Mean↓ | Root Final↓ | Source |
|---|---:|---:|---:|---:|---|
| **Printed in the paper: 3,000 Nymeria sequences, 15 frames a second, 21 joints** | | | | | |
| EgoAllo | 0.1885 | 0.1232 | 0.5348 | 0.9444 | paper (read 16 Dec) |
| EgoEgo | 0.1923 | 0.1332 | 0.5042 | 0.8857 | paper (read 16 Dec) |
| UniEgoMotion | 0.3890 | 0.1114 | 1.0626 | 1.8229 | paper (read 16 Dec) |
| EgoPriMo | 0.1760 | 0.0754 | 0.4260 | 0.8104 | paper (read 16 Dec) |
| **Ours: 3,663 held-out Nymeria clips of 8 s, 10 frames a second, 22 joints; our bodies written with the recorded person's shape** | | | | | |
| `steerv1`, drawn as the planner draws | 0.0886 | 0.0649 | 0.1267 | 0.1517 | computed 17 Dec from the stored predictions |
| `steerv1`, drawn with 20 steps and full noise | 0.1007 | 0.0709 | 0.1430 | 0.1716 | computed 17 Dec from the stored predictions |
| `steerv2`, drawn as the planner draws | 0.0929 | 0.0658 | 0.1356 | 0.1600 | computed 17 Dec from the stored predictions |
| `steerv2`, drawn with 20 steps and full noise | 0.1030 | 0.0719 | 0.1422 | 0.1688 | computed 17 Dec from the stored predictions |
| EgoPriMo, our reimplementation | 0.0891 | 0.0666 | 0.0849 | 0.1136 | computed 17 Dec from the stored predictions |
| EgoPriMo as printed (the row above; its own 3,000 sequences) | 0.1760 | 0.0754 | 0.4260 | 0.8104 | paper (read 16 Dec) |
| UniEgoMotion with a sentence, trained by us on Nymeria (`uem-text-v1`) | 0.0901 | 0.0677 | 0.0845 | 0.1230 | computed 17 Dec from the stored predictions |
| The same model, the sentence withheld | 0.0995 | 0.0772 | 0.0865 | 0.1249 | computed 17 Dec from the stored predictions |
| UniEgoMotion retrained by us (`uem-mix-v1`) | 0.1133 | 0.0794 | 0.1271 | 0.2203 | computed 17 Dec from the stored predictions |
| UniEgoMotion as released (never trained on Nymeria) | 0.1287 | 0.0964 | 0.1272 | 0.2109 | computed 17 Dec from the stored predictions |
| Earlier two-model chain trained on Ego-Exo4D only (`ee-v2`) | 0.1340 | 0.1026 | 0.1692 | 0.2038 | computed 17 Dec from the stored predictions |
| Earlier two-model chain trained on Nymeria (`head-v5`, `motion-v1`) | never written out in this format |  |  |  |  |
| **The same clips, our rows as first written: average body shape (until 16 Dec)** | | | | | |
| `steerv1`, drawn as the planner draws | 0.0932 | 0.0691 | 0.1267 | 0.1517 | computed 16 Dec from the stored predictions |
| `steerv2`, drawn as the planner draws | 0.0969 | 0.0694 | 0.1354 | 0.1599 | computed 16 Dec from the stored predictions |
| `steerv2`, first training (9 Dec) | 0.0960 | 0.0692 | 0.1318 | 0.1558 | computed 16 Dec from the stored predictions |
| EgoPriMo, our reimplementation (the paper's own row: 0.1760 / 0.0754 / 0.4260 / 0.8104) | 0.0930 | 0.0700 | 0.0849 | 0.1136 | computed 16 Dec from the stored predictions |

- **Without any fit:** The joint error our notes and the page show beside the paper's 0.1760 is without a fit: `steerv1` 0.126, `steerv2` 0.132, our EgoPriMo 0.129, `uem-text-v1` 0.135, `uem-mix-v1` 0.189, UniEgoMotion as released 0.234, the Ego-Exo4D chain 0.198 m. The paper's MPJPE has one fit per sequence; the first column above is ours by that definition. With the average body shape the unfitted errors were 0.1308, 0.1342 and 0.1308.
- **The root columns:** Every row of ours is given the recorded head path, which nearly fixes where the body is; the paper's root errors of 0.43 to 1.8 m are of another order, so its methods were either not given the path in this comparison or scored over much longer sequences. The root columns are not comparable. Of our 3,663 clips, 250 end before 8 s (4 to 6 s).
- **Where the printed rows come from:** arXiv 2606.08495v2 (29 Sep 2026), Tables I, II and IV, read in the paper's text on 16 Dec and checked against the page on arxiv.org. No code, weights, clip list or scoring script are released.
- **The measures, as far as the paper defines them:** Metres. Reconstruction: "MPJPE measures mean per-joint position error after a single similarity alignment over the entire sequence, while PA-MPJPE uses per-frame Procrustes alignment. Root Mean and Root Final measure the average and final root-position errors after matching the pelvis positions at the first valid frame with a single translation." Generation and forecasting: M-FID is the Fréchet distance between generated and recorded motions in the feature space of TMR, SemSim the similarity of paired features, (1 + cosine) / 2; "Air ratio and foot sliding quantify contact-related artifacts", with no formula. Whether MPJPE is fitted in generation and forecasting, which seconds are scored, how much is shown before a forecast and how many samples are drawn is not stated.
- **What we computed for our rows:** Reconstruction: the four measures by the paper's definitions, from our stored prediction files (`egoprimo_table1.py`, 16 Dec, CPU; the unfitted and the per-frame-fitted error of the same run reproduce the stored ones to 1e-7). Generation and forecasting: MPJPE without any fit over the whole 8 s clip (forecasting: over the 6 s not given, and in brackets over all 8 s), PA-MPJPE with a fit per frame, Air as UniEgoMotion's script defines it (share of frames with every point of the body more than 4 cm above the floor) and Slide as its Foot Slide at 10 frames a second. M-FID and SemSim as UniEgoMotion's script computes FID and Semantic Sim. with the published TMR model (`semantic.py`, 16 Dec); that these are the paper's, too, is our assumption. The M-FID of our rows has a floor that is not the models': the recorded bodies through our frozen decoder, no model, score 0.058 in reconstruction (written with the recorded person's shape, as all our rows now are; 0.094 with the average shape), and reduced starting noise raises it (the two rows of `steerv1` and `steerv2`). That Air and Slide are the paper's is our assumption: UniEgoMotion as released scores Air 0.129 and Slide 2.87 on Ego-Exo4D here where the paper prints 0.055 and 1.84 for its retrained UniEgoMotion.
- **Clips:** The paper: 3,000 Nymeria sequences at 15 frames a second with 21 joints for reconstruction; for generation and forecasting "the same evaluation clips" for both methods, not described; its split is not published. Ours on Nymeria: 3,663 clips of 8 s at 10 frames a second, 22 joints, from 109 recordings in homes held out from training (the clips with a narration sentence). Ours on Ego-Exo4D: UniEgoMotion's 4,405 validation clips. So no row of ours is on the paper's clips.
- **What each method is given:** The paper's EgoPriMo: images, text when there is any, and for reconstruction the head path of the whole sequence (its Table I adds that EgoPriMo and UniEgoMotion are evaluated "without external conditioning", which we cannot interpret). `steerv1`, `steerv2`: one sentence, the one begun last before the clip; 5 s per window, two windows for 8 s. Our EgoPriMo: every sentence that overlaps the 8 s. `uem-text-v1`: the sentence under way at the first frame. The other UniEgoMotion rows and the Ego-Exo4D chain: no text.
- **Number of samples:** One sample per clip in every row of ours; the paper does not say. `steerv1` and `steerv2` have two rows: as the planner draws them (4 steps, reduced starting noise) and with 20 steps and full noise.
- **Our EgoPriMo is a reimplementation:** It is not the authors' model. A second set of numbers exists for it, from its own evaluation on 3,000 windows of our split (joint error without a fit / with a fit per frame): reconstruction 0.104 / 0.061, generation 0.661 / 0.091, forecasting 0.289 / 0.076; the forecasting number there counts the frames that are given. That set is on the project page only; no file of it is on this machine.
- **The paper's UniEgoMotion row:** A UniEgoMotion retrained by the paper's authors on Nymeria and Ego-Exo4D without text. Ours (`uem-mix-v1`) is retrained the same way by us; it lands near the paper's generation rows and far from its reconstruction and forecasting rows. `uem-text-v1` is our own addition (a text input, Nymeria only); the released model was never trained on Nymeria.
- **† Floor on Nymeria:** Our conversion of Nymeria has no scanned floor; against the one it stores the recorded bodies themselves score Air 0.378 and Slide 0.86 (Ego-Exo4D: 0.131 and 4.36). Air and Slide of the Nymeria rows therefore use a floor per clip, taken from the recorded body (5th percentile of its lowest point over the clip, plus 2.9 cm; `tables/foot_floor.py`): the recorded bodies then score 0.138 and 2.11. A generated body that stands on the stored floor instead counts as floating or sunk; against the stored floor, in generation (Slide / contact distance / Air): as released 2.89 / 0.021 m / 11 %, `uem-mix-v1` 1.71 / 0.164 m / 35 %, `uem-text-v1` 0.65 / 0.125 m / 41 %. Not comparable with anything printed.
- **Slide and the frame rate:** Slide is a distance per frame, so it grows with the time between frames. Ours is at 10 frames a second; the paper does not state its rate for this measure (it names 15, 20 and 30 elsewhere).
- **§:** The Ego-Exo4D chain's exported body stands about 2 cm low; with its height set from the ankles its Slide is 3.55 and its Air 0.020.

## Generation on Nymeria and Ego-Exo4D, in the layout of the EgoPriMo paper (its Table II)

given the first image (and text, for the methods that read it) · metres · lower is better, except SemSim

Our MPJPE is without a fit over the whole clip of up to 8 s; the paper does not say what its MPJPE is here.

| Method | MPJPE↓ | PA-MPJPE↓ | Air↓ | M-FID↓ | SemSim↑ | Slide↓ | Source |
|---|---:|---:|---:|---:|---:|---:|---|
| **EgoExo4D, printed in the paper** | | | | | | | |
| UniEgoMotion | 0.488 | 0.116 | 0.055 | 0.041 | 0.836 | 1.84 | paper (read 16 Dec) |
| EgoPriMo | 0.452 | 0.106 | 0.041 | 0.035 | 0.852 | 1.42 | paper (read 16 Dec) |
| **EgoExo4D, ours: UniEgoMotion's 4,405 validation clips** | | | | | | | |
| UniEgoMotion as released, scored here | 0.376 | 0.074 | 0.129 | 0.044 | 0.817 | 2.87 | stored metric file (read 16 Dec); MPJPE, PA-MPJPE also notes of 2 and 4 Dec |
| Earlier two-model chain, trained on Ego-Exo4D (`ee-v2`) | 0.351 | 0.076 | 0.092 | 0.079 | 0.812 | 11.28 § | stored metric file (read 16 Dec); MPJPE also notes of 2 Dec |
| UniEgoMotion retrained by us on Nymeria and Ego-Exo4D (`uem-mix-v1`) | 0.467 | 0.084 | 0.142 | 0.080 | 0.787 | 8.62 | metric files, read 17 Dec (`uem_columns.py`) |
| The same with V-JEPA 2 image features (`ee-v3`) | 0.337 | 0.075 | 0.100 | 0.076 | 0.817 | 11.45 § | metric files, read 17 Dec (`uem_columns.py`) |
| `steerv1`'s model trained on these data, no text (`steer-ee-v1`), 20 steps and full noise | 0.352 | 0.074 | 0.073 | being computed | being computed | 9.03 | metric files, read 17 Dec (`uem_columns.py`) |
| `steer-ee-v1`, drawn as the planner draws | 0.281 | 0.063 | 0.029 | being computed | being computed | 3.39 | metric files, read 17 Dec (`uem_columns.py`) |
| The same model with DINOv3 image features (`steer-ee-dino3`), 20 steps and full noise | 0.396 | 0.081 | 0.079 | being computed | being computed | 8.91 | metric files, read 17 Dec (`uem_columns.py`) |
| `steer-ee-dino3`, drawn as the planner draws | 0.299 | 0.068 | 0.017 | being computed | being computed | 2.37 | metric files, read 17 Dec (`uem_columns.py`) |
| A body that holds the pose it starts from (the recorded one) | being computed |  |  |  |  |  |  |
| `steerv1`, `steerv2`, the chain trained on Nymeria | not run on these clips: trained with sentences, which these clips do not have |  |  |  |  |  |  |
| EgoPriMo, our reimplementation (the paper's row: 0.452 / 0.106 / 0.041 / 0.035 / 0.852 / 1.42) | not run on these clips: the reimplementation in use saw Nymeria only |  |  |  |  |  |  |
| **Nymeria, printed in the paper** | | | | | | | |
| UniEgoMotion | 1.168 | 0.127 | 0.091 | 0.086 | 0.689 | 4.37 | paper (read 16 Dec) |
| EgoPriMo | 0.477 | 0.113 | 0.024 | 0.032 | 0.855 | 1.26 | paper (read 16 Dec) |
| **Nymeria, ours: 3,663 held-out clips of 8 s; our bodies written with the recorded person's shape** | | | | | | | |
| `steerv1`, drawn as the planner draws | 0.505 | 0.079 | 0.111 † | 0.358 | 0.788 | 2.63 † | metric files, read 17 Dec (`uem_columns.py`) |
| `steerv1`, drawn with 20 steps and full noise | 0.609 | 0.090 | 0.232 † | 0.110 | 0.797 | 4.31 † | metric files, read 17 Dec (`uem_columns.py`) |
| `steerv2`, drawn as the planner draws | 0.514 | 0.084 | 0.177 † | 0.201 | 0.799 | 3.70 † | metric files, read 17 Dec (`uem_columns.py`) |
| `steerv2`, drawn with 20 steps and full noise | 0.613 | 0.091 | 0.302 † | 0.131 | 0.795 | 5.48 † | metric files, read 17 Dec (`uem_columns.py`) |
| EgoPriMo, our reimplementation | 0.613 | 0.089 | 0.287 † | 0.087 | 0.805 | 4.12 † | metric files, read 17 Dec (`uem_columns.py`) |
| EgoPriMo as printed (the row above; its own clips) | 0.477 | 0.113 | 0.024 | 0.032 | 0.855 | 1.26 | paper (read 16 Dec) |
| UniEgoMotion with a sentence, trained by us on Nymeria (`uem-text-v1`) | 0.791 | 0.092 | 0.310 † | 0.034 | 0.787 | 6.30 † | metric files, read 17 Dec (`uem_columns.py`) |
| The same model, the sentence withheld | 1.068 | 0.111 | 0.300 † | being computed | being computed | 5.84 † | metric files, read 17 Dec (`uem_columns.py`) |
| UniEgoMotion retrained by us (`uem-mix-v1`) | 1.060 | 0.110 | 0.278 † | 0.089 | 0.667 | 7.00 † | metric files, read 17 Dec (`uem_columns.py`) |
| UniEgoMotion as released (never trained on Nymeria) | 0.849 | 0.107 | 0.089 † | 0.441 | 0.634 | 9.05 † | metric files, read 17 Dec (`uem_columns.py`) |
| Earlier two-model chain trained on Ego-Exo4D only (`ee-v2`) | 0.772 | 0.109 | 0.253 † | 0.291 | 0.663 | 16.38 † | metric files, read 17 Dec (`uem_columns.py`) |
| The recorded bodies themselves |  |  | 0.138 † |  |  | 2.11 † | `foot_floor.py`, 17 Dec |
| A body that holds the pose it starts from (the recorded one) | 0.521 | 0.064 | being computed | being computed | being computed | being computed | metric files, read 17 Dec (`uem_columns.py`) |
| Earlier two-model chain trained on Nymeria (`head-v5`, `motion-v1`) | never written out in this format |  |  |  |  |  |  |
| **Nymeria, our rows as first written: average body shape (until 16 Dec)** | | | | | | | |
| `steerv1`, drawn as the planner draws | 0.506 | 0.083 | 0.113 † | 0.391 | 0.779 | 7.25 † | metric files, read 17 Dec (`uem_columns.py`) |
| `steerv2`, drawn as the planner draws | 0.514 | 0.087 | 0.165 † | 0.233 | 0.791 | 10.44 † | metric files, read 17 Dec (`uem_columns.py`) |
| `steerv2`, first training (9 Dec) | 0.519 | 0.086 | 0.184 † | 0.320 | 0.784 | 9.31 † | metric files, read 17 Dec (`uem_columns.py`) |
| EgoPriMo, our reimplementation | 0.614 | 0.092 | 0.154 † | 0.120 | 0.797 | 6.95 † | metric files, read 17 Dec (`uem_columns.py`) |

- **As for reconstruction:** The lines under the reconstruction table hold here too.
- **All 4,909 clips:** `uem-mix-v1` has no text, so it is also scored on all 4,909 held-out clips: 1.049 / 0.109. The chain trained on Ego-Exo4D: 0.759 / 0.108.
- **Holding the last pose:** `steerv1` with one window of 5 s and its last pose held to 8 s scores 0.496, lower than the 0.506 of two chained windows (average-shape rows). The second window does not beat standing still on this measure.

## Forecasting on Nymeria, in the layout of the EgoPriMo paper (its Table IV)

metres · lower is better, except SemSim

Ours: the first 2 s of images and head path are given; MPJPE and PA-MPJPE over the 6 s that are not given, in brackets over all 8 s. The paper states neither how much it gives nor which seconds it scores.

| Method | MPJPE↓ | PA-MPJPE↓ | Air↓ | M-FID↓ | SemSim↑ | Slide↓ | Source |
|---|---:|---:|---:|---:|---:|---:|---|
| **Printed in the paper** | | | | | | | |
| UniEgoMotion | 0.888 | 0.124 | 0.079 | 0.066 | 0.801 | 2.72 | paper (read 16 Dec) |
| EgoPriMo | 0.456 | 0.111 | 0.026 | 0.029 | 0.860 | 1.24 | paper (read 16 Dec) |
| **Ours: 3,663 held-out Nymeria clips of 8 s; our bodies written with the recorded person's shape** | | | | | | | |
| `steerv1`, drawn as the planner draws | 0.413 (0.335) | 0.078 (0.075) | 0.109 † | 0.278 | 0.819 | 2.46 † | metric files, read 17 Dec (`uem_columns.py`) |
| `steerv1`, drawn with 20 steps and full noise | 0.502 (0.402) | 0.088 (0.084) | 0.206 † | 0.106 | 0.825 | 3.91 † | metric files, read 17 Dec (`uem_columns.py`) |
| `steerv2`, drawn as the planner draws | 0.424 (0.344) | 0.083 (0.079) | 0.184 † | 0.166 | 0.827 | 3.11 † | metric files, read 17 Dec (`uem_columns.py`) |
| `steerv2`, drawn with 20 steps and full noise | 0.505 (0.406) | 0.090 (0.086) | 0.270 † | 0.128 | 0.821 | 4.92 † | metric files, read 17 Dec (`uem_columns.py`) |
| EgoPriMo, our reimplementation | 0.464 (0.372) | 0.087 (0.082) | 0.228 † | 0.081 | 0.840 | 1.66 † | metric files, read 17 Dec (`uem_columns.py`) |
| EgoPriMo as printed (the row above; its own clips) | 0.456 | 0.111 | 0.026 | 0.029 | 0.860 | 1.24 | paper (read 16 Dec) |
| UniEgoMotion with a sentence, trained by us on Nymeria (`uem-text-v1`) | 0.584 (0.466) | 0.092 (0.087) | 0.290 † | 0.046 | 0.809 | 5.41 † | metric files, read 17 Dec (`uem_columns.py`) |
| The same model, the sentence withheld | 0.711 (0.569) | 0.107 (0.102) | 0.306 † | 0.071 | 0.739 | 5.97 † | metric files, read 17 Dec (`uem_columns.py`) |
| UniEgoMotion retrained by us (`uem-mix-v1`) | 0.727 (0.583) | 0.108 (0.103) | 0.290 † | 0.108 | 0.724 | 6.68 † | metric files, read 17 Dec (`uem_columns.py`) |
| UniEgoMotion as released (never trained on Nymeria) | 0.695 (0.568) | 0.112 (0.109) | 0.106 † | 0.398 | 0.680 | 9.08 † | metric files, read 17 Dec (`uem_columns.py`) |
| Earlier two-model chain trained on Ego-Exo4D only (`ee-v2`) | 0.653 (0.531) | 0.109 (0.107) | 0.268 † | 0.272 | 0.702 | 15.39 † | metric files, read 17 Dec (`uem_columns.py`) |
| The recorded bodies themselves |  |  | 0.138 † |  |  | 2.11 † | `foot_floor.py`, 17 Dec |
| A body that holds the pose it starts from (the recorded one) | 0.442 (0.323) | 0.061 (0.045) | being computed | being computed | being computed | being computed | metric files, read 17 Dec (`uem_columns.py`) |
| Earlier two-model chain trained on Nymeria (`head-v5`, `motion-v1`) | never written out in this format |  |  |  |  |  |  |
| **Our rows as first written: average body shape (until 16 Dec)** | | | | | | | |
| `steerv1`, drawn as the planner draws | 0.415 (0.337) | 0.082 (0.079) | 0.130 † | 0.310 | 0.810 | 8.04 † | metric files, read 17 Dec (`uem_columns.py`) |
| `steerv2`, drawn as the planner draws | 0.424 (0.345) | 0.086 (0.082) | 0.180 † | 0.196 | 0.819 | 10.47 † | metric files, read 17 Dec (`uem_columns.py`) |
| `steerv2`, first training (9 Dec) | 0.426 (0.346) | 0.085 (0.081) | 0.189 † | 0.271 | 0.813 | 9.86 † | metric files, read 17 Dec (`uem_columns.py`) |
| EgoPriMo, our reimplementation | 0.464 (0.373) | 0.090 (0.085) | 0.219 † | 0.114 | 0.832 | 7.15 † | metric files, read 17 Dec (`uem_columns.py`) |

- **As for reconstruction:** The lines under the reconstruction table hold here too.
- **All 4,909 clips:** `uem-mix-v1` on all 4,909 held-out clips: 0.713 (0.571) / 0.107 (0.102). The chain trained on Ego-Exo4D: 0.640 (0.520) / 0.108 (0.106).
- **Holding the last pose:** `steerv1` with one window and its last pose held from 5 s on scores 0.397 (0.324), lower than the chained 0.415 (0.337) (average-shape rows).

## EgoAllo and others as printed elsewhere, beside ours (anchors, not rows)

body reconstruction from glasses · joint error and joint error after a fit, cm · Nymeria and Aria Digital Twin

The supervisor's question of 15 Dec. Nothing of ours has run on Aria Digital Twin: its licence has to be accepted by the owner first. The clips, joints and fits differ from row to row.

| Method | Clips | Given | Joint error | after a fit | Source |
|---|---:|---:|---:|---:|---|
| **Nymeria** | | | | | |
| EgoAllo, in the EgoPriMo paper's table | 3,000 sequences of that paper's split | head path | 18.9 | 12.3 (one fit per sequence) | arXiv 2606.08495, as read 16 Dec |
| EgoAllo, in a second paper | 828 clips of 8 s | the true head path | 14.9 | 10.8 | arXiv 2611.01627, as read 16 Dec |
| EgoPriMo as printed | 3,000 sequences | images, head path, sentences | 17.6 (one fit per sequence) | 7.5 | arXiv 2606.08495 |
| `steerv1` (ours) | 3,663 held-out clips of 8 s | images, head path, one sentence | 12.6 (no fit) | 6.5 (a fit per frame) | the tables above |
| UniEgoMotion as released, run by us | the same clips | images, head path | 23.4 (no fit) | 9.6 (a fit per frame) | the tables above |
| **Aria Digital Twin, models never trained on it** | | | | | |
| EgoAllo, its own table, windows of 32 frames | not stated | head path | 17.4 | 14.6 | arXiv 2410.03665, Table 2, as read 16 Dec |
| EgoAllo, its own table, windows of 128 frames | not stated | head path | 15.5 | 12.9 | the same |
| EgoAllo without its optimiser | 34 single-person recordings, 15 joints | head path | 15.9 | not reported | arXiv 2512.19283, Table 9, as read 16 Dec |
| UniEgoMotion as released | the same | images, head path | 14.2 | not reported | the same |
| EgoPoser | the same | head path and wrists | 12.8 | not reported | the same |
| OmniEgoCap | the same | head path and wrists | 12.7 | not reported | the same |
| `steerv1`, EgoAllo and UniEgoMotion on the same windows, run by us | not run: the dataset's licence and the SMPL-H registration have to be accepted by the owner |  |  |  |  |

- **How to read it:** No two rows share clips, joints and fit, so none ranks against another. On Nymeria EgoAllo, which is given the head path only, is printed at 14.9 to 18.9 cm; ours and EgoPriMo, which also see images and text, at 12.6 and 17.6 cm.
- **Where the printed numbers come from:** Read from the papers' pages by a research agent on 16 Dec 2026, not checked against the PDFs by a person; check before quoting. Millimetres in the papers are given in cm here.
- **What a comparison of our own needs:** The owner accepts the licence of Aria Digital Twin (it binds the employer) and registers for SMPL-H; then a 10 s sample, EgoAllo as released on our Nymeria clips, and the 34 single-person recordings (100 to 200 GB).

## Closed loop in apartments never seen (not part of either paper's tables)

9 Replica test apartments, 216 starts, "C walks towards the <object>." · counts of 216 · metres walked

Neither paper has such a test. Shown for completeness; one draw per start.

| Method | Told which object | One plan from the first view, first 5 s: walks into something | … comes within 1 m of the object | … metres walked | A new plan every second, 8 s: walks into something | … comes within 1 m of the object | … metres walked | Share of the body inside the scene | Source |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `steerv1` | yes | 42 | 11 | 2.29 | 33 | 44 | 3.46 | 5.6 % (one plan: 5.8 %) | notes of 8 and 15 Dec; stored result files |
| `steerv2` (the training in use since 10 Dec) | yes | 56 | 20 | 2.82 | 36 | 57 | 4.04 | 5.4 % | notes of 10 and 15 Dec; stored result files |
| `steerv2`, first training (9 Dec) | yes | 58 | 27 | 2.87 | 35 | 55 | 4.01 | not measured | notes of 9 Dec; stored result file |
| Earlier two-model chain trained on Nymeria (`head-v5`, `motion-v1`) | yes | 36 | 6 | 2.27 | 31 | 41 | 3.94 | not measured | notes of 2 and 8 Dec; stored result file |
| EgoPriMo, our reimplementation | yes | 95 | 12 | 2.59 | 120 | 27 | 4.50 | 23.9 % (one plan); 20.8 % forecasting every second | notes of 2, 10 and 15 Dec; stored result files |
| EgoPriMo as printed in its paper |  | no such test in the paper; its printed numbers are joint errors (second table): reconstruction 0.1760 / 0.0754, generation 0.477 / 0.113, forecasting 0.456 / 0.111 m |  |  |  |  |  |  | paper (read 16 Dec) |
| UniEgoMotion as released | no (it reads no text) | 6 | 0 | 0.79 | 16 | 0 | 1.82 | not measured (stored walks hold joints only) | notes of 2 and 10 Dec; stored result file |
| UniEgoMotion retrained by us (`uem-mix-v1`) | no | not run |  |  |  |  |  |  |  |
| UniEgoMotion with a sentence (`uem-text-v1`) | yes | trained and scored on Nymeria (17 Dec); not yet run in the apartments |  |  |  |  |  |  |  |

- **Walks into something:** The pelvis is 10 cm or deeper inside the scene, or outside the rooms, for 0.3 s while moving. No step is refused. Share of the body inside: share of the body's surface points inside the scene, averaged over the walk.
- **What each is given at a new plan:** `steerv1`, `steerv2`: the 2 s just walked with the views drawn along them, and the sentence. The earlier chain: its 2 s of history. EgoPriMo and UniEgoMotion: a forecast every second, shown the 2 s just walked; neither generates a camera path, so the camera rides on the head joint. EgoPriMo's body-inside share with forecasting is from the run shown up to 4 s (127 walks into something there).
- **One plan:** Ours end at 5 s. EgoPriMo and UniEgoMotion make 8 s in one clip: over 8 s they walk into something in 131 and 14 starts, come within 1 m in 27 and 0, and walk 4.00 and 1.18 m.
- **Not comparable:** UniEgoMotion is never told the object and hardly moves, so its low count is not safety. Views are renders, which every model reads worse than real frames. One draw per start: differences under about 5 to 10 starts are not findings.
