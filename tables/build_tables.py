#!/usr/bin/env python3
"""Writes tables.md and tables_full.html: the comparison tables in the layout of the UniEgoMotion paper and of the EgoPriMo paper,
and a short table of the closed loop in the Replica apartments. Numbers are typed in from the sources named in each row;
the reconstruction measures of the EgoPriMo paper for our rows are read from egoprimo_table1/*.json (computed 16 Dec)."""
import html
import json
from pathlib import Path

HERE = Path(__file__).parent
OUT = HERE

TMR = "needs TMR weights"
CL = "in a file on the cluster"
PV = "needs its prediction file (on the cluster)"
NR = "not reported"


def e1(name: str) -> list[str]:
    """MPJPE after one fit per sequence, PA-MPJPE, Root Mean, Root Final of one of our runs, 4 decimals."""
    file = HERE / "egoprimo_table1" / f"{name}.json"
    if not file.is_file():
        return ["(not computed)"] * 4
    m = json.loads(file.read_text())["mean over clips, m"]
    return [f"{m[k]:.4f}" for k in ("mpjpe_sequence_fit", "mpjpe_frame_fit", "root_mean", "root_final")]


def raw(name: str) -> str:
    file = HERE / "egoprimo_table1" / f"{name}.json"
    return f"{json.loads(file.read_text())['mean over clips, m']['mpjpe_raw']:.4f}" if file.is_file() else "?"


def span(n: int, text: str):
    return ("span", n, text)


PAPER_U = "paper (read 16 Dec)"
FILE = "stored metric file (read 16 Dec)"

# ---------------------------------------------------------------------------------------------------------------- UniEgoMotion
U_NOTES_COMMON = [
    ("Where the printed rows come from", "arXiv 2508.01126v2 (ICCV 2025), Tables 1 and 2, read in the paper's text on 16 Dec and checked against the page on arxiv.org. "
     "Its data: Ego-Exo4D as the authors prepared it (EE4D-Motion), validation clips of 8 s at 10 frames a second, one every 20 s, \"4400 validation samples\". "
     "The baselines in its tables were retrained by its authors on that data."),
    ("The measures", "All from the paper's own script (<code>eval/metrics.py</code>, <code>eval/compute_3d_metrics.py</code>, on this machine). "
     "MPJPE: mean distance of the 22 body joints, in metres, in the world, no fit. MPJPE-PA: the same after fitting each frame to the recorded pose with rotation, shift and scale. "
     "MPJPE-H: the same distance for the 30 hand joints. Head Rot. Err.: size (Frobenius norm) of the difference between predicted and recorded rotation of the head joint, no unit. "
     "Head Trans. Err.: distance of the left-eye point, metres. Foot Slide: how far ankles and toes move sideways per frame while within 8 cm (ankle) or 4 cm (toe) of the floor, "
     "weighted more the lower they are, in mm per frame at 10 frames a second. Foot Contact: mean distance of the body's lowest point from the floor, metres (floating and sinking both count). "
     "Semantic Sim.: similarity of generated and recorded motion in the feature space of a text-and-motion model (TMR), (1 + cosine) / 2. FID: distance between the two sets of such features. Both computed 16 Dec with <code>tables/semantic.py</code>, which follows the paper's script and the published TMR model; for the released model it gives 0.918 / 0.028, 0.849 / 0.047 and 0.817 / 0.044 (reconstruction, forecasting, generation), where the paper prints 0.918 / 0.027, 0.849 / 0.047 and 0.817 / 0.043."),
    ("Check of the scoring", "The released model scored here gives the paper's printed row to within 0.002 m and 0.04 of Foot Slide in all three tasks, so the columns are matched to the script's outputs correctly."),
    ("Clips", "The printed rows and our rows under \"on the paper's clips\" are on the same 4,405 clips. The rows under \"held-out Nymeria\" are on other data: 3,663 clips of 8 s from 109 Nymeria recordings "
     "in homes held out from training, the ones that have a narration sentence (of 4,909; 7 % of them end before 8 s). Nymeria is mostly walking; every model's error is larger there. Not to be read against the printed rows."),
    ("What each method is given", "UniEgoMotion (all versions) and the chains trained on Ego-Exo4D: images and head path, no text. <code>steerv1</code>, <code>steerv2</code>: also one sentence, the one begun last before the clip. "
     "Our EgoPriMo: also every sentence that overlaps the 8 s. <code>steerv1</code> and <code>steerv2</code> make 5 s per window: reconstruction joins two windows; generation and forecasting use two chained windows for the 8 s."),
    ("Number of samples", "One sample per clip in every row of ours. The paper does not say how many it draws; its released script draws one (seed 62). No best-of-several anywhere. "
     "Sampling: UniEgoMotion 1,000 steps; <code>steerv1</code>, <code>steerv2</code> 4 steps with reduced starting noise; our EgoPriMo 50 steps; the Ego-Exo4D chains 20 steps."),
    ("Why the FID of our rows is higher", "Measured 16 Dec on the held-out Nymeria clips, reconstruction. (1) Every body of ours is written out by one frozen decoder, with the average body shape: "
     "the recorded bodies through that decoder, no model, already score FID 0.094 and MPJPE 0.062 (their own row). No row of ours can be below that. "
     "The paper's code writes its predictions with the recorded person's shape; the same file written that way scores FID 0.058 and MPJPE 0.054. "
     "(2) <code>steerv1</code> and <code>steerv2</code> are drawn with reduced noise, which gives the lowest MPJPE and limbs that move 28 % less than recorded: "
     "with 20 steps and full noise <code>steerv1</code> scores FID 0.126 for 0.227 and MPJPE 0.138 for 0.131 (its own row). Generation and forecasting with full noise are not run yet."),
    ("Our EgoPriMo is a reimplementation", "No code was released. The paper has no numbers in this paper's windows; its own 8 s numbers are in the second table and repeated beside the row."),
    ("‡ Hands", "<code>steerv1</code>, <code>steerv2</code>, the chains and our EgoPriMo have no hands; flat hands are written out. Their MPJPE-H says where the wrists are, nothing about fingers."),
    ("† Floor on Nymeria", "On our conversion of Nymeria the recorded bodies themselves score Foot Slide 0.86 and Foot Contact 0.123 m (Ego-Exo4D: 4.36 and 0.031 m), and are counted as off the floor in 38 % of the frames (13 %). "
     "The floor of the converted clips is not where the script assumes it. Foot Slide and Foot Contact on Nymeria therefore do not mean what they mean in the paper; no row should be ranked by them until the conversion is repaired."),
    ("§ The Ego-Exo4D chain stands low", "Its exported body is about 2 cm too low (average body shape, and the motion autoencoder), which the two foot measures punish. With the height set from its ankles: Foot Slide 3.57 / 3.58 / 3.55 and Foot Contact 0.015 "
     "(reconstruction / forecasting / generation), at MPJPE 0.116 / 0.204 / 0.228."),
    ("One training each", "No row of ours has a second training run or seed. <code>uem-mix-v1</code> ran its last 108,000 steps at the full learning rate, unlike the original."),
]

U1 = {
    "id": "U1",
    "title": "Reconstruction, in the layout of the UniEgoMotion paper (its Table 1)",
    "sub": "given every image and the whole head path · metres · lower is better, except Semantic Sim.",
    "lead": "The paper's columns, its printed rows, and our rows beneath. Cells without a number say what they need.",
    "cols": ["Method", "Head Rot. Err.", "Head Trans. Err.", "MPJPE", "MPJPE-PA", "MPJPE-H", "Foot Slide", "Foot Contact", "Semantic Sim. (↑)", "FID", "Source"],
    "groups": [
        ("Printed in the paper: Ego-Exo4D validation, 4,400 clips", [
            ("AvatarPoser", ["-", "-", "0.116", "0.068", "0.240", "7.85", "0.042", "0.872", "0.082"], PAPER_U, "ref"),
            ("EgoEgo", ["-", "-", "0.130", "0.075", "0.272", "3.90", "0.033", "0.858", "0.068"], PAPER_U, "ref"),
            ("EgoAllo", ["-", "-", "0.163", "0.071", "0.273", "4.10", "0.056", "0.885", "0.043"], PAPER_U, "ref"),
            ("UniEgoMotion", ["0.260", "0.058", "0.100", "0.053", "0.180", "3.62", "0.027", "0.918", "0.027"], PAPER_U, "ref"),
            ("Transformer Encoder", ["0.280", "0.076", "0.115", "0.056", "0.189", "4.48", "0.029", "0.912", "0.017"], PAPER_U, "ref"),
            ("1D U-Net", ["0.338", "0.109", "0.145", "0.061", "0.224", "5.86", "0.032", "0.900", "0.019"], PAPER_U, "ref"),
            ("Global Motion Repre.", ["0.275", "0.051", "0.101", "0.057", "0.192", "3.73", "0.025", "0.912", "0.024"], PAPER_U, "ref"),
            ("Pelvis-centric Repre.", ["0.398", "0.138", "0.166", "0.054", "0.241", "3.66", "0.028", "0.909", "0.030"], PAPER_U, "ref"),
            ("CLIP encoder", ["0.269", "0.062", "0.107", "0.056", "0.191", "4.03", "0.032", "0.911", "0.021"], PAPER_U, "ref"),
            ("EgoVideo encoder", ["0.332", "0.101", "0.132", "0.060", "0.211", "4.73", "0.032", "0.897", "0.041"], PAPER_U, "ref"),
        ]),
        ("Ours, on the paper's clips (4,405), scored with the paper's script", [
            ("UniEgoMotion as released, scored here", ["0.259", "0.058", "0.100", "0.053", "0.180", "3.58", "0.027", "0.918", "0.028"], FILE + "; notes of 27 Nov", ""),
            ("UniEgoMotion retrained by us on Nymeria and Ego-Exo4D (<code>uem-mix-v1</code>)", [CL, "0.146", "0.172", "0.064", CL, CL, CL, PV, PV], "notes of 4 Dec", ""),
            ("Earlier two-model chain, trained on these data (<code>ee-v2</code>)", ["0.356", "0.062", "0.104", "0.061", "0.207 ‡", "11.72 §", "0.052 §", "0.889", "0.070"], FILE + "; notes of 27 Nov", ""),
            ("The same with V-JEPA 2 image features (<code>ee-v3</code>)", [CL, "0.062", "0.099", "0.057", CL, CL, CL, PV, PV], "notes of 2 Dec", ""),
            ("<code>steerv1</code>, <code>steerv2</code>", [span(9, "not run on these clips: trained on Nymeria with a sentence; the image features they read do not exist for Ego-Exo4D")], "", ""),
            ("Earlier two-model chain trained on Nymeria (<code>head-v5</code>, <code>motion-v1</code>)", [span(9, "not run on these clips, for the same reason")], "", ""),
            ("EgoPriMo, our reimplementation", [span(9, "not run on these clips (trained on Nymeria only; the paper has no reconstruction number on Ego-Exo4D either)")], "", ""),
        ]),
        ("Ours, on other clips: 3,663 held-out Nymeria clips, same script (not the paper's data)", [
            ("<code>steerv1</code>", ["0.528", "0.071", "0.131", "0.069", "0.268 ‡", "7.07 †", "0.144 †", "0.861", "0.227"], FILE + "; MPJPE, MPJPE-PA also notes of 8 Dec", ""),
            ("<code>steerv1</code>, drawn with 20 steps and full noise", ["0.586", "0.077", "0.138", "0.074", "0.298 ‡", "8.71 †", "0.143 †", "0.868", "0.126"], FILE + "; MPJPE, MPJPE-PA also notes of 8 Dec", ""),
            ("<code>steerv2</code> (the training in use since 10 Dec)", ["0.556", "0.082", "0.134", "0.069", "0.276 ‡", "8.09 †", "0.140 †", "0.870", "0.156"], FILE + "; MPJPE, MPJPE-PA also notes of 10 Dec", ""),
            ("<code>steerv2</code>, first training (9 Dec)", ["0.516", "0.074", "0.132", "0.069", "0.271 ‡", "8.15 †", "0.142 †", "0.863", "0.212"], FILE + "; MPJPE, MPJPE-PA also notes of 9 Dec", ""),
            ("EgoPriMo, our reimplementation", ["0.601", "0.075", "0.131", "0.070", "0.280 ‡", "5.15 †", "0.143 †", "0.880", "0.110"], FILE + "; MPJPE, MPJPE-PA also notes of 10 Dec", ""),
            ("EgoPriMo as printed in its paper (its own clips; MPJPE there is after one fit per sequence)", [NR, NR, "0.176", "0.075", NR, NR, NR, NR, NR], "paper (read 16 Dec)", "ref"),
            ("UniEgoMotion retrained by us (<code>uem-mix-v1</code>)", ["0.543", "0.127", "0.189", "0.079", "0.360", "1.01 †", "0.152 †", PV, PV], FILE + "; MPJPE, MPJPE-PA also notes of 8 Dec", ""),
            ("Earlier two-model chain trained on Ego-Exo4D only (<code>ee-v2</code>)", ["0.738", "0.130", "0.198", "0.103", "0.406 ‡", "8.37 †", "0.142 †", PV, PV], FILE + "; MPJPE, MPJPE-PA also notes of 8 Dec", ""),
            ("The recorded bodies themselves", ["", "", "", "", "", "0.86 †", "0.123 †", "", ""], FILE, "ref"),
            ("The recorded bodies through our decoder, no model", ["0.390", "0.072", "0.062", "0.031", "0.089 ‡", "6.12 †", "0.146 †", "0.953", "0.094"], "computed 16 Dec (<code>steer_as_uem.py --codec</code>)", "ref"),
            ("UniEgoMotion as released", [span(9, "not run on Nymeria")], "", ""),
            ("UniEgoMotion with a sentence (<code>uem-text-v1</code>)", [span(9, "still training; scored by queued jobs tonight")], "", ""),
            ("Earlier two-model chain trained on Nymeria (<code>head-v5</code>, <code>motion-v1</code>)", [span(9, "never written out in this format")], "", ""),
        ]),
    ],
    "notes": U_NOTES_COMMON,
}


def u2_rows(task):
    f = task == "fore"
    P = PAPER_U
    paper = [
        ("LSTM", ["0.238", "0.066", "0.330", "7.23", "0.031", "0.849", "0.058"] if f else ["0.216", "0.067", "0.308", "6.83", "0.028", "0.809", "0.090"], P, "ref"),
        ("Two-stage∗", ["0.253", "0.072", "0.361", "3.55", "0.026", "0.850", "0.038"] if f else ["0.222", "0.072", "0.323", "4.35", "0.026", "0.822", "0.037"], P, "ref"),
        ("UniEgoMotion", ["0.206", "0.071", "0.308", "2.60", "0.026", "0.849", "0.047"] if f else ["0.226", "0.070", "0.321", "2.89", "0.025", "0.817", "0.043"], P, "ref"),
        ("Transformer Encoder", ["0.213", "0.073", "0.315", "3.13", "0.027", "0.846", "0.041"] if f else ["0.231", "0.072", "0.330", "3.40", "0.026", "0.814", "0.034"], P, "ref"),
        ("1D U-Net", ["0.239", "0.075", "0.346", "4.11", "0.027", "0.840", "0.056"] if f else ["0.259", "0.079", "0.360", "4.06", "0.029", "0.802", "0.035"], P, "ref"),
        ("Global Motion Repre.", ["0.293", "0.076", "0.405", "3.16", "0.027", "0.841", "0.046"] if f else ["0.228", "0.072", "0.328", "3.65", "0.025", "0.821", "0.035"], P, "ref"),
        ("Pelvis-centric Repre.", ["0.245", "0.074", "0.354", "3.56", "0.030", "0.838", "0.042"] if f else ["0.232", "0.071", "0.327", "3.94", "0.029", "0.814", "0.039"], P, "ref"),
        ("CLIP encoder", ["0.214", "0.073", "0.315", "3.75", "0.030", "0.844", "0.043"] if f else ["0.238", "0.073", "0.333", "3.57", "0.028", "0.816", "0.037"], P, "ref"),
        ("EgoVideo encoder", ["0.228", "0.077", "0.331", "3.65", "0.030", "0.835", "0.060"] if f else ["0.236", "0.074", "0.322", "3.50", "0.030", "0.812", "0.059"], P, "ref"),
    ]
    same = [
        ("UniEgoMotion as released, scored here", (["0.205", "0.070", "0.310", "2.61", "0.026"] if f else ["0.225", "0.070", "0.319", "2.87", "0.025"]) + (["0.849", "0.047"] if f else ["0.817", "0.044"]), FILE + "; notes of 27 Nov", ""),
        ("UniEgoMotion retrained by us on Nymeria and Ego-Exo4D (<code>uem-mix-v1</code>)", (["0.260", "0.080"] if f else ["0.265", "0.079"]) + [CL, CL, CL, PV, PV], "notes of 4 Dec", ""),
        ("Earlier two-model chain, trained on these data (<code>ee-v2</code>)", (["0.196", "0.071", "0.309 ‡", "11.39 §", "0.052 §"] if f else ["0.218", "0.073", "0.332 ‡", "11.28 §", "0.053 §"]) + (["0.847", "0.075"] if f else ["0.812", "0.079"]), FILE + "; notes of 27 Nov", ""),
        ("The same with V-JEPA 2 image features (<code>ee-v3</code>)", (["0.193", "0.069"] if f else ["0.203", "0.071"]) + [CL, CL, CL, PV, PV], "notes of 2 Dec", ""),
        ("<code>steerv1</code>, <code>steerv2</code>", [span(7, "not run on these clips: trained on Nymeria with a sentence; the image features they read do not exist for Ego-Exo4D")], "", ""),
        ("Earlier two-model chain trained on Nymeria (<code>head-v5</code>, <code>motion-v1</code>)", [span(7, "not run on these clips, for the same reason")], "", ""),
        ("EgoPriMo, our reimplementation", [span(7, "not run on these clips (trained on Nymeria only)")], "", ""),
    ]
    S = FILE + "; J, J-PA also notes of "
    other = [
        ("<code>steerv1</code>", (["0.198", "0.078", "0.341 ‡", "5.21 †", "0.137 †"] if f else ["0.229", "0.080", "0.364 ‡", "4.69 †", "0.137 †"]) + (["0.810", "0.310"] if f else ["0.779", "0.391"]), S + "8 Dec", ""),
        ("<code>steerv2</code> (the training in use since 10 Dec)", (["0.204", "0.080", "0.350 ‡", "6.96 †", "0.138 †"] if f else ["0.231", "0.082", "0.368 ‡", "6.79 †", "0.137 †"]) + (["0.819", "0.196"] if f else ["0.791", "0.233"]), FILE + " only", ""),
        ("<code>steerv2</code>, first training (9 Dec)", (["0.208", "0.080", "0.356 ‡", "6.59 †", "0.143 †"] if f else ["0.233", "0.082", "0.374 ‡", "6.13 †", "0.145 †"]) + (["0.813", "0.271"] if f else ["0.784", "0.320"]), FILE + " only", ""),
        ("EgoPriMo, our reimplementation", (["0.232", "0.084", "0.393 ‡", "4.57 †", "0.139 †"] if f else ["0.305", "0.090", "0.445 ‡", "4.29 †", "0.134 †"]) + (["0.832", "0.114"] if f else ["0.797", "0.120"]),
         (FILE + " only") if f else (S + "10 Dec"), ""),
        ("EgoPriMo as printed in its paper", [span(7, "not reported in this window; over its own 8 s clips: MPJPE " + ("0.456, PA-MPJPE 0.111" if f else "0.477, PA-MPJPE 0.113") + " (second table)")], "paper (read 16 Dec)", "ref"),
        ("UniEgoMotion retrained by us (<code>uem-mix-v1</code>)", (["0.393", "0.106", "0.545", "1.62 †", "0.117 †"] if f else ["0.580", "0.109", "0.704", "1.71 †", "0.164 †"]) + [PV, PV], S + "8 Dec", ""),
        ("Earlier two-model chain trained on Ego-Exo4D only (<code>ee-v2</code>)", (["0.355", "0.107", "0.528 ‡", "9.39 †", "0.144 †"] if f else ["0.373", "0.107", "0.536 ‡", "10.30 †", "0.143 †"]) + [PV, PV], S + "8 Dec", ""),
        ("The recorded bodies themselves", ["", "", "", "0.86 †", "0.123 †", "", ""], FILE, "ref"),
        ("UniEgoMotion as released", [span(7, "not run on Nymeria")], "", ""),
        ("UniEgoMotion with a sentence (<code>uem-text-v1</code>)", [span(7, "still training; scored by queued jobs tonight")], "", ""),
        ("Earlier two-model chain trained on Nymeria (<code>head-v5</code>, <code>motion-v1</code>)", [span(7, "never written out in this format")], "", ""),
    ]
    return [("Printed in the paper: Ego-Exo4D validation, 4,400 clips", paper), ("Ours, on the paper's clips (4,405), scored with the paper's script", same),
            ("Ours, on other clips: 3,663 held-out Nymeria clips, same script (not the paper's data)", other)]


U2 = {
    "id": "U2",
    "title": "Forecasting, in the layout of the UniEgoMotion paper (its Table 2, left half)",
    "sub": "given the images and the head path of the first 2 s · metres · J: MPJPE, J-PA: MPJPE-PA, J-H: MPJPE-H over 2 to 4 s; FS: Foot Slide, FC: Foot Contact, SS: Semantic Similarity, FID over the clip",
    "lead": "The paper scores the joint errors over the first 2 s that are predicted (2 to 4 s) and the other measures over the whole clip.",
    "cols": ["Method", "J (2-4s)", "J-PA (2-4s)", "J-H (2-4s)", "FS", "FC", "SS (↑)", "FID", "Source"],
    "groups": u2_rows("fore"),
    "notes": [("As for reconstruction", "The lines under the reconstruction table hold here too: the measures, the clips, what each method is given, one sample, hands (‡), the floor on Nymeria (†), the low-standing chain (§)."),
              ("Windows of ours", "<code>steerv1</code> and <code>steerv2</code> are given the first 2 s and a sentence and make 3 s more per window; FS and FC are over the 8 s of two chained windows (the second is given the generated 3 to 5 s). "
               "In a single window the last pose is held from 5 s on, which would lower FS (3.62 for <code>steerv1</code>)."),
              ("∗", "The paper's two-stage baseline: a trajectory model first, then the body.")],
}
U3 = {
    "id": "U3",
    "title": "Generation, in the layout of the UniEgoMotion paper (its Table 2, right half)",
    "sub": "given the first image only · metres · J, J-PA, J-H over 0 to 2 s; FS, FC, SS, FID over the clip",
    "lead": "The paper scores the joint errors over the first 2 s and the other measures over the whole clip.",
    "cols": ["Method", "J (0-2s)", "J-PA (0-2s)", "J-H (0-2s)", "FS", "FC", "SS (↑)", "FID", "Source"],
    "groups": u2_rows("gen"),
    "notes": [("As for reconstruction", "The lines under the reconstruction table hold here too."),
              ("Windows of ours", "<code>steerv1</code> and <code>steerv2</code> are given the first frame and a sentence; J is 0.228 for <code>steerv1</code> in the single-window run the notes quote (22.8 cm) and 0.229 in the chained run used here. "
               "FS and FC are over the 8 s of two chained windows; with the last pose held from 5 s on FS would be 2.99."),
              ("Joint error rewards standing still", "On Ego-Exo4D, a body that keeps its first pose scored better than UniEgoMotion and than our chain in an earlier 5 s comparison (notes of 25 Nov). No standing-still row exists in this layout yet."),
              ("∗", "The paper's two-stage baseline: a trajectory model first, then the body.")],
}

# ---------------------------------------------------------------------------------------------------------------- EgoPriMo
PAPER_E = "paper (read 16 Dec)"
TODAY = "computed 16 Dec from the stored predictions"
E_NOTES = [
    ("Where the printed rows come from", "arXiv 2606.08495v2 (29 Sep 2026), Tables I, II and IV, read in the paper's text on 16 Dec and checked against the page on arxiv.org. No code, weights, clip list or scoring script are released."),
    ("The measures, as far as the paper defines them", "Metres. Reconstruction: \"MPJPE measures mean per-joint position error after a single similarity alignment over the entire sequence, while PA-MPJPE uses per-frame Procrustes alignment. "
     "Root Mean and Root Final measure the average and final root-position errors after matching the pelvis positions at the first valid frame with a single translation.\" "
     "Generation and forecasting: M-FID is the Fréchet distance between generated and recorded motions in the feature space of TMR, SemSim the similarity of paired features, (1 + cosine) / 2; "
     "\"Air ratio and foot sliding quantify contact-related artifacts\", with no formula. Whether MPJPE is fitted in generation and forecasting, which seconds are scored, how much is shown before a forecast and how many samples are drawn is not stated."),
    ("What we computed for our rows", "Reconstruction: the four measures by the paper's definitions, from our stored prediction files (<code>egoprimo_table1.py</code>, 16 Dec, CPU; the unfitted and the per-frame-fitted error of the same run reproduce the stored ones to 1e-7). "
     "Generation and forecasting: MPJPE without any fit over the whole 8 s clip (forecasting: over the 6 s not given, and in brackets over all 8 s), PA-MPJPE with a fit per frame, "
     "Air as UniEgoMotion's script defines it (share of frames with every point of the body more than 4 cm above the floor) and Slide as its Foot Slide at 10 frames a second. M-FID and SemSim as UniEgoMotion's script computes FID and Semantic Sim. with the published TMR model (<code>semantic.py</code>, 16 Dec); that these are the paper's, too, is our assumption. The M-FID of our rows has a floor that is not the models': the recorded bodies through our frozen decoder, no model, score 0.094 in reconstruction (0.058 when written with the recorded person's shape and not the average one), and <code>steerv1</code>, <code>steerv2</code> are drawn with reduced noise (with full noise <code>steerv1</code>'s reconstruction FID is 0.126 for 0.227). That Air and Slide are the paper's is our assumption: "
     "UniEgoMotion as released scores Air 0.129 and Slide 2.87 on Ego-Exo4D here where the paper prints 0.055 and 1.84 for its retrained UniEgoMotion."),
    ("Clips", "The paper: 3,000 Nymeria sequences at 15 frames a second with 21 joints for reconstruction; for generation and forecasting \"the same evaluation clips\" for both methods, not described; its split is not published. "
     "Ours on Nymeria: 3,663 clips of 8 s at 10 frames a second, 22 joints, from 109 recordings in homes held out from training (the clips with a narration sentence). Ours on Ego-Exo4D: UniEgoMotion's 4,405 validation clips. "
     "So no row of ours is on the paper's clips."),
    ("What each method is given", "The paper's EgoPriMo: images, text when there is any, and for reconstruction the head path of the whole sequence (its Table I adds that EgoPriMo and UniEgoMotion are evaluated \"without external conditioning\", "
     "which we cannot interpret). <code>steerv1</code>, <code>steerv2</code>: one sentence, the one begun last before the clip; 5 s per window, two windows for 8 s. Our EgoPriMo: every sentence that overlaps the 8 s. UniEgoMotion and the Ego-Exo4D chain: no text."),
    ("Number of samples", "One sample per clip in every row of ours; the paper does not say."),
    ("Our EgoPriMo is a reimplementation", "It is not the authors' model. A second set of numbers exists for it, from its own evaluation on 3,000 windows of our split (joint error without a fit / with a fit per frame): "
     "reconstruction 0.104 / 0.061, generation 0.661 / 0.091, forecasting 0.289 / 0.076; the forecasting number there counts the frames that are given. That set is on the project page only; no file of it is on this machine."),
    ("The paper's UniEgoMotion row", "A UniEgoMotion retrained by the paper's authors on Nymeria and Ego-Exo4D without text. Ours (<code>uem-mix-v1</code>) is retrained the same way by us; it lands near the paper's generation rows and far from its reconstruction and forecasting rows."),
    ("† Floor on Nymeria", "On our conversion of Nymeria the recorded bodies themselves score Air 0.378 and Slide 0.86 (Ego-Exo4D: 0.131 and 4.36). Air and Slide of our Nymeria rows are therefore not comparable with anything printed."),
    ("Slide and the frame rate", "Slide is a distance per frame, so it grows with the time between frames. Ours is at 10 frames a second; the paper does not state its rate for this measure (it names 15, 20 and 30 elsewhere)."),
    ("§", "The Ego-Exo4D chain's exported body stands about 2 cm low; with its height set from the ankles its Slide is 3.55 and its Air 0.020."),
]

E1 = {
    "id": "E1",
    "title": "Reconstruction on Nymeria, in the layout of the EgoPriMo paper (its Table I)",
    "sub": "metres · MPJPE after one fit per sequence · PA-MPJPE after a fit per frame · Root: the pelvis after matching the first frame",
    "lead": "Our rows are computed by the paper's definitions on our own held-out clips; the paper's clips are not available.",
    "cols": ["Method", "MPJPE↓", "PA-MPJPE↓", "Root Mean↓", "Root Final↓", "Source"],
    "groups": [
        ("Printed in the paper: 3,000 Nymeria sequences, 15 frames a second, 21 joints", [
            ("EgoAllo", ["0.1885", "0.1232", "0.5348", "0.9444"], PAPER_E, "ref"),
            ("EgoEgo", ["0.1923", "0.1332", "0.5042", "0.8857"], PAPER_E, "ref"),
            ("UniEgoMotion", ["0.3890", "0.1114", "1.0626", "1.8229"], PAPER_E, "ref"),
            ("EgoPriMo", ["0.1760", "0.0754", "0.4260", "0.8104"], PAPER_E, "ref"),
        ]),
        ("Ours: 3,663 held-out Nymeria clips of 8 s, 10 frames a second, 22 joints", [
            ("<code>steerv1</code>", e1("steerv1"), TODAY, ""),
            ("<code>steerv2</code> (the training in use since 10 Dec)", e1("steerv2-expect80"), TODAY, ""),
            ("<code>steerv2</code>, first training (9 Dec)", e1("steerv2-first"), TODAY, ""),
            ("EgoPriMo, our reimplementation (the paper's own row is printed above: 0.1760 / 0.0754 / 0.4260 / 0.8104)", e1("egoprimo-reimplementation"), TODAY, ""),
            ("UniEgoMotion retrained by us (<code>uem-mix-v1</code>)", ["needs its prediction file (on the cluster)", "0.0794", "needs its prediction file", "needs its prediction file"], FILE, ""),
            ("Earlier two-model chain trained on Ego-Exo4D only (<code>ee-v2</code>)", ["needs its prediction file (on the cluster)", "0.1026", "needs its prediction file", "needs its prediction file"], FILE, ""),
            ("UniEgoMotion as released", [span(4, "not run on Nymeria")], "", ""),
            ("UniEgoMotion with a sentence (<code>uem-text-v1</code>)", [span(4, "still training; scored by queued jobs tonight (PA-MPJPE from its log, the others from its prediction file)")], "", ""),
            ("Earlier two-model chain trained on Nymeria (<code>head-v5</code>, <code>motion-v1</code>)", [span(4, "never written out in this format")], "", ""),
        ]),
    ],
    "notes": [],  # filled below, needs the unfitted numbers
}

E2 = {
    "id": "E2",
    "title": "Generation on Nymeria and Ego-Exo4D, in the layout of the EgoPriMo paper (its Table II)",
    "sub": "given the first image (and text, for the methods that read it) · metres · lower is better, except SemSim",
    "lead": "Our MPJPE is without a fit over the whole clip of up to 8 s; the paper does not say what its MPJPE is here.",
    "cols": ["Method", "MPJPE↓", "PA-MPJPE↓", "Air↓", "M-FID↓", "SemSim↑", "Slide↓", "Source"],
    "groups": [
        ("EgoExo4D, printed in the paper", [
            ("UniEgoMotion", ["0.488", "0.116", "0.055", "0.041", "0.836", "1.84"], PAPER_E, "ref"),
            ("EgoPriMo", ["0.452", "0.106", "0.041", "0.035", "0.852", "1.42"], PAPER_E, "ref"),
        ]),
        ("EgoExo4D, ours: UniEgoMotion's 4,405 validation clips", [
            ("UniEgoMotion as released, scored here", ["0.376", "0.074", "0.129", "0.044", "0.817", "2.87"], FILE + "; MPJPE, PA-MPJPE also notes of 2 and 4 Dec", ""),
            ("UniEgoMotion retrained by us (<code>uem-mix-v1</code>)", ["0.467", "0.084", CL, PV, PV, CL], "notes of 4 Dec", ""),
            ("Earlier two-model chain, trained on Ego-Exo4D (<code>ee-v2</code>)", ["0.351", "0.076", "0.092", "0.079", "0.812", "11.28 §"], FILE + "; MPJPE also notes of 2 Dec", ""),
            ("<code>steerv1</code>, <code>steerv2</code>, the chain trained on Nymeria", [span(6, "not run on these clips: trained on Nymeria; the image features they read do not exist for Ego-Exo4D")], "", ""),
            ("EgoPriMo, our reimplementation (the paper's row: 0.452 / 0.106 / 0.041 / 0.035 / 0.852 / 1.42)", [span(6, "not run on these clips: the reimplementation in use saw Nymeria only")], "", ""),
        ]),
        ("Nymeria, printed in the paper", [
            ("UniEgoMotion", ["1.168", "0.127", "0.091", "0.086", "0.689", "4.37"], PAPER_E, "ref"),
            ("EgoPriMo", ["0.477", "0.113", "0.024", "0.032", "0.855", "1.26"], PAPER_E, "ref"),
        ]),
        ("Nymeria, ours: 3,663 held-out clips of 8 s", [
            ("<code>steerv1</code> (two windows chained)", ["0.506", "0.083", "0.306 †", "0.391", "0.779", "4.69 †"], FILE + "; MPJPE, PA-MPJPE also notes of 8 Dec", ""),
            ("<code>steerv2</code> (the training in use since 10 Dec)", ["0.514", "0.087", "0.360 †", "0.233", "0.791", "6.79 †"], FILE + "; MPJPE, PA-MPJPE also notes of 10 Dec", ""),
            ("<code>steerv2</code>, first training (9 Dec)", ["0.519", "0.086", "0.358 †", "0.320", "0.784", "6.13 †"], FILE + "; MPJPE, PA-MPJPE also notes of 9 Dec", ""),
            ("EgoPriMo, our reimplementation (the paper's row: 0.477 / 0.113 / 0.024 / 0.032 / 0.855 / 1.26)", ["0.614", "0.092", "0.343 †", "0.120", "0.797", "4.29 †"], FILE + "; MPJPE, PA-MPJPE also notes of 10 Dec", ""),
            ("UniEgoMotion retrained by us (<code>uem-mix-v1</code>)", ["1.060", "0.110", "0.350 †", PV, PV, "1.71 †"], FILE + "; MPJPE, PA-MPJPE also notes of 8 Dec", ""),
            ("Earlier two-model chain trained on Ego-Exo4D only (<code>ee-v2</code>)", ["0.772", "0.109", "0.381 †", PV, PV, "10.30 †"], FILE + "; MPJPE, PA-MPJPE also notes of 8 Dec", ""),
            ("The recorded bodies themselves", ["", "", "0.378 †", "", "", "0.86 †"], FILE, "ref"),
            ("UniEgoMotion as released", [span(6, "not run on Nymeria")], "", ""),
            ("UniEgoMotion with a sentence (<code>uem-text-v1</code>)", [span(6, "still training; scored by queued jobs tonight")], "", ""),
            ("Earlier two-model chain trained on Nymeria (<code>head-v5</code>, <code>motion-v1</code>)", [span(6, "never written out in this format")], "", ""),
        ]),
    ],
    "notes": [("As for reconstruction", "The lines under the reconstruction table hold here too."),
              ("All 4,909 clips", "<code>uem-mix-v1</code> has no text, so it is also scored on all 4,909 held-out clips: 1.049 / 0.109, Air 0.344, Slide 1.75. The chain trained on Ego-Exo4D: 0.759 / 0.108."),
              ("Holding the last pose", "<code>steerv1</code> with one window of 5 s and its last pose held to 8 s scores 0.496, lower than the 0.506 of two chained windows. The second window does not beat standing still on this measure.")],
}

E3 = {
    "id": "E3",
    "title": "Forecasting on Nymeria, in the layout of the EgoPriMo paper (its Table IV)",
    "sub": "metres · lower is better, except SemSim",
    "lead": "Ours: the first 2 s of images and head path are given; MPJPE and PA-MPJPE over the 6 s that are not given, in brackets over all 8 s. The paper states neither how much it gives nor which seconds it scores.",
    "cols": ["Method", "MPJPE↓", "PA-MPJPE↓", "Air↓", "M-FID↓", "SemSim↑", "Slide↓", "Source"],
    "groups": [
        ("Printed in the paper", [
            ("UniEgoMotion", ["0.888", "0.124", "0.079", "0.066", "0.801", "2.72"], PAPER_E, "ref"),
            ("EgoPriMo", ["0.456", "0.111", "0.026", "0.029", "0.860", "1.24"], PAPER_E, "ref"),
        ]),
        ("Ours: 3,663 held-out Nymeria clips of 8 s", "FORE"),
    ],
    "notes": [("As for reconstruction", "The lines under the reconstruction table hold here too."),
              ("All 4,909 clips", "<code>uem-mix-v1</code> on all 4,909 held-out clips: 0.713 (0.571) / 0.107 (0.102). The chain trained on Ego-Exo4D: 0.640 (0.520) / 0.108 (0.106)."),
              ("Holding the last pose", "<code>steerv1</code> with one window and its last pose held from 5 s on scores 0.397 (0.324), lower than the chained 0.415 (0.337).")],
}

# ---------------------------------------------------------------------------------------------------------------- Replica
R = {
    "id": "R",
    "title": "Closed loop in apartments never seen (not part of either paper's tables)",
    "sub": "9 Replica test apartments, 216 starts, \"C walks towards the <object>.\" · counts of 216 · metres walked",
    "lead": "Neither paper has such a test. Shown for completeness; one draw per start.",
    "cols": ["Method", "Told which object", "One plan from the first view, first 5 s: walks into something", "… comes within 1 m of the object", "… metres walked",
             "A new plan every second, 8 s: walks into something", "… comes within 1 m of the object", "… metres walked", "Share of the body inside the scene", "Source"],
    "groups": [
        ("", [
            ("<code>steerv1</code>", ["yes", "42", "11", "2.29", "33", "44", "3.46", "5.6 % (one plan: 5.8 %)"], "notes of 8 and 15 Dec; stored result files", ""),
            ("<code>steerv2</code> (the training in use since 10 Dec)", ["yes", "56", "20", "2.82", "36", "57", "4.04", "5.4 %"], "notes of 10 and 15 Dec; stored result files", ""),
            ("<code>steerv2</code>, first training (9 Dec)", ["yes", "58", "27", "2.87", "35", "55", "4.01", "not measured"], "notes of 9 Dec; stored result file", ""),
            ("Earlier two-model chain trained on Nymeria (<code>head-v5</code>, <code>motion-v1</code>)", ["yes", "36", "6", "2.27", "31", "41", "3.94", "not measured"], "notes of 2 and 8 Dec; stored result file", ""),
            ("EgoPriMo, our reimplementation", ["yes", "95", "12", "2.59", "120", "27", "4.50", "23.9 % (one plan); 20.8 % forecasting every second"], "notes of 2, 10 and 15 Dec; stored result files", ""),
            ("EgoPriMo as printed in its paper", ["", span(7, "no such test in the paper; its printed numbers are joint errors (second table): reconstruction 0.1760 / 0.0754, generation 0.477 / 0.113, forecasting 0.456 / 0.111 m")], "paper (read 16 Dec)", "ref"),
            ("UniEgoMotion as released", ["no (it reads no text)", "6", "0", "0.79", "16", "0", "1.82", "not measured (stored walks hold joints only)"], "notes of 2 and 10 Dec; stored result file", ""),
            ("UniEgoMotion retrained by us (<code>uem-mix-v1</code>)", ["no", span(7, "not run")], "", ""),
            ("UniEgoMotion with a sentence (<code>uem-text-v1</code>)", ["yes", span(7, "still training; planned after tonight's scoring")], "", ""),
        ]),
    ],
    "notes": [
        ("Walks into something", "The pelvis is 10 cm or deeper inside the scene, or outside the rooms, for 0.3 s while moving. No step is refused. Share of the body inside: share of the body's surface points inside the scene, averaged over the walk."),
        ("What each is given at a new plan", "<code>steerv1</code>, <code>steerv2</code>: the 2 s just walked with the views drawn along them, and the sentence. The earlier chain: its 2 s of history. "
         "EgoPriMo and UniEgoMotion: a forecast every second, shown the 2 s just walked; neither generates a camera path, so the camera rides on the head joint. "
         "EgoPriMo's body-inside share with forecasting is from the run shown up to 4 s (127 walks into something there)."),
        ("One plan", "Ours end at 5 s. EgoPriMo and UniEgoMotion make 8 s in one clip: over 8 s they walk into something in 131 and 14 starts, come within 1 m in 27 and 0, and walk 4.00 and 1.18 m."),
        ("Not comparable", "UniEgoMotion is never told the object and hardly moves, so its low count is not safety. Views are renders, which every model reads worse than real frames. One draw per start: differences under about 5 to 10 starts are not findings."),
    ],
}


def fore_rows():
    S = FILE + "; MPJPE, PA-MPJPE also notes of "
    return [
        ("<code>steerv1</code> (two windows chained)", ["0.415 (0.337)", "0.082 (0.079)", "0.320 †", "0.310", "0.810", "5.21 †"], S + "8 Dec", ""),
        ("<code>steerv2</code> (the training in use since 10 Dec)", ["0.424 (0.345)", "0.086 (0.082)", "0.367 †", "0.196", "0.819", "6.96 †"], S + "10 Dec", ""),
        ("<code>steerv2</code>, first training (9 Dec)", ["0.426 (0.346)", "0.085 (0.081)", "0.363 †", "0.271", "0.813", "6.59 †"], S + "9 Dec", ""),
        ("EgoPriMo, our reimplementation (the paper's row: 0.456 / 0.111 / 0.026 / 0.029 / 0.860 / 1.24)", ["0.464 (0.373)", "0.090 (0.085)", "0.397 †", "0.114", "0.832", "4.57 †"], S + "10 Dec", ""),
        ("UniEgoMotion retrained by us (<code>uem-mix-v1</code>)", ["0.727 (0.583)", "0.108 (0.103)", "0.420 †", PV, PV, "1.62 †"], S + "10 Dec", ""),
        ("Earlier two-model chain trained on Ego-Exo4D only (<code>ee-v2</code>)", ["0.653 (0.531)", "0.109 (0.107)", "0.405 †", PV, PV, "9.39 †"], FILE + "; the notes have 0.656 from an earlier way of counting clips that end early", ""),
        ("The recorded bodies themselves", ["", "", "0.378 †", "", "", "0.86 †"], FILE, "ref"),
        ("UniEgoMotion as released", [span(6, "not run on Nymeria")], "", ""),
        ("UniEgoMotion with a sentence (<code>uem-text-v1</code>)", [span(6, "still training; scored by queued jobs tonight")], "", ""),
        ("Earlier two-model chain trained on Nymeria (<code>head-v5</code>, <code>motion-v1</code>)", [span(6, "never written out in this format")], "", ""),
    ]


E3["groups"][1] = (E3["groups"][1][0], fore_rows())
E1["notes"] = [
    ("Without any fit", "The joint error our notes and the page have shown beside the paper's 0.1760 so far is without a fit: <code>steerv1</code> " + raw("steerv1") + ", <code>steerv2</code> " + raw("steerv2-expect80") +
     " (first training " + raw("steerv2-first") + "), our EgoPriMo " + raw("egoprimo-reimplementation") + ", <code>uem-mix-v1</code> 0.1887, the Ego-Exo4D chain 0.1982 m. The paper's MPJPE has one fit per sequence; the first column above is ours by that definition."),
    ("The root columns", "Every row of ours is given the recorded head path, which nearly fixes where the body is; the paper's root errors of 0.43 to 1.8 m are of another order, so its methods were either not given the path "
     "in this comparison or scored over much longer sequences. The root columns are not comparable. Of our 3,663 clips, 250 end before 8 s (4 to 6 s)."),
] + E_NOTES

# ---------------------------------------------------------------------------------------------------------------- printed elsewhere
A = {
    "id": "A",
    "title": "EgoAllo and others as printed elsewhere, beside ours (anchors, not rows)",
    "sub": "body reconstruction from glasses · joint error and joint error after a fit, cm · Nymeria and Aria Digital Twin",
    "lead": "The supervisor's question of 15 Dec. Nothing of ours has run on Aria Digital Twin: its licence has to be accepted by the owner first. The clips, joints and fits differ from row to row.",
    "cols": ["Method", "Clips", "Given", "Joint error", "after a fit", "Source"],
    "groups": [
        ("Nymeria", [
            ("EgoAllo, in the EgoPriMo paper's table", ["3,000 sequences of that paper's split", "head path", "18.9", "12.3 (one fit per sequence)"], "arXiv 2606.08495, as read 16 Dec", "ref"),
            ("EgoAllo, in a second paper", ["828 clips of 8 s", "the true head path", "14.9", "10.8"], "arXiv 2611.01627, as read 16 Dec", "ref"),
            ("EgoPriMo as printed", ["3,000 sequences", "images, head path, sentences", "17.6 (one fit per sequence)", "7.5"], "arXiv 2606.08495", "ref"),
            ("<code>steerv1</code> (ours)", ["3,663 held-out clips of 8 s", "images, head path, one sentence", "13.1 (no fit)", "6.9 (a fit per frame)"], "the tables above", ""),
        ]),
        ("Aria Digital Twin, models never trained on it", [
            ("EgoAllo, its own table, windows of 32 frames", ["not stated", "head path", "17.4", "14.6"], "arXiv 2410.03665, Table 2, as read 16 Dec", "ref"),
            ("EgoAllo, its own table, windows of 128 frames", ["not stated", "head path", "15.5", "12.9"], "the same", "ref"),
            ("EgoAllo without its optimiser", ["34 single-person recordings, 15 joints", "head path", "15.9", NR], "arXiv 2512.19283, Table 9, as read 16 Dec", "ref"),
            ("UniEgoMotion as released", ["the same", "images, head path", "14.2", NR], "the same", "ref"),
            ("EgoPoser", ["the same", "head path and wrists", "12.8", NR], "the same", "ref"),
            ("OmniEgoCap", ["the same", "head path and wrists", "12.7", NR], "the same", "ref"),
            ("<code>steerv1</code>, EgoAllo and UniEgoMotion on the same windows, run by us", [span(4, "not run: the dataset's licence and the SMPL-H registration have to be accepted by the owner")], "", ""),
        ]),
    ],
    "notes": [
        ("How to read it", "No two rows share clips, joints and fit, so none ranks against another. On Nymeria EgoAllo, which is given the head path only, is printed at 14.9 to 18.9 cm; ours and EgoPriMo, which also see images and text, at 13.1 and 17.6 cm."),
        ("Where the printed numbers come from", "Read from the papers' pages by a research agent on 16 Dec 2026, not checked against the PDFs by a person; check before quoting. Millimetres in the papers are given in cm here."),
        ("What a comparison of our own needs", "The owner accepts the licence of Aria Digital Twin (it binds the employer) and registers for SMPL-H; then a 10 s sample, EgoAllo as released on our Nymeria clips, and the 34 single-person recordings (100 to 200 GB)."),
    ],
}

TABLES = [U1, U2, U3, E1, E2, E3, A, R]


# ---------------------------------------------------------------------------------------------------------------- writers
def md_text(s: str) -> str:
    return s.replace("<code>", "`").replace("</code>", "`").replace("|", "\\|")


def to_md() -> str:
    out = ["# Comparison tables in the layout of the two papers", "",
           "Built 16 Dec 2026 from numbers that already existed, plus the reconstruction measures of the EgoPriMo paper computed today on the CPU from stored predictions. "
           "No model was run. A cell without a number says what it needs. Semantic similarity and FID were added on the evening of 16 Dec, after the TMR model was fetched (`semantic.py`).", ""]
    for t in TABLES:
        out += [f"## {md_text(t['title'])}", "", md_text(t["sub"]), "", md_text(t["lead"]), ""]
        n = len(t["cols"])
        out.append("| " + " | ".join(md_text(c) for c in t["cols"]) + " |")
        out.append("|" + "---|" + "---:|" * (n - 2) + "---|")
        for label, rows in t["groups"]:
            if label:
                out.append("| **" + md_text(label) + "** |" + " |" * (n - 1))
            for name, cells, source, _cls in rows:
                flat = []
                for c in cells:
                    if isinstance(c, tuple):
                        flat += [md_text(c[2])] + [""] * (c[1] - 1)
                    else:
                        flat.append(md_text(c))
                out.append("| " + " | ".join([md_text(name)] + flat + [md_text(source)]) + " |")
        out.append("")
        for bold, text in t["notes"]:
            out.append(f"- **{md_text(bold)}:** {md_text(text)}")
        out.append("")
    return "\n".join(out)


def esc(s: str) -> str:
    """Escape for HTML, keeping the <code> tags the page itself uses."""
    return html.escape(s, quote=False).replace("&lt;code&gt;", "<code>").replace("&lt;/code&gt;", "</code>")


def to_html() -> str:
    out = ["<!-- Comparison tables in the layout of the two papers; built 16 Dec 2026. Markup as in the view \"Results\" of the page: panel, header, pad, scroll table, details.more.foot with .in spans. -->"]
    for t in TABLES:
        n = len(t["cols"])
        out.append('  <div class="panel">')
        out.append(f'    <header><h2>{esc(t["title"])}</h2><span>{esc(t["sub"])}</span></header>')
        out.append(f'    <div class="pad"><p>{esc(t["lead"])}</p></div>')
        out.append('    <div class="scroll" style="border-top:1px solid var(--line)"><table>')
        out.append("      <tr>" + "".join(("<th>" if i in (0, n - 1) else '<th class="n">') + esc(c) + "</th>" for i, c in enumerate(t["cols"])) + "</tr>")
        for label, rows in t["groups"]:
            if label:
                out.append(f'      <tr><th colspan="{n}">{esc(label)}</th></tr>')
            for name, cells, source, cls in rows:
                tds = [f"<td>{esc(name)}</td>"]
                for c in cells:
                    if isinstance(c, tuple):
                        tds.append(f'<td colspan="{c[1]}">{esc(c[2])}</td>')
                    else:
                        tds.append(f'<td class="n">{esc(c)}</td>')
                tds.append(f"<td>{esc(source)}</td>")
                out.append(('      <tr class="ref">' if cls else "      <tr>") + "".join(tds) + "</tr>")
        out.append("    </table></div>")
        out.append('    <details class="more foot"><summary>Numbers</summary><div class="in">')
        for bold, text in t["notes"]:
            out.append(f"      <span><b>{esc(bold)}:</b> {esc(text)}</span>")
        out.append("    </div></details>")
        out.append("  </div>")
        out.append("")
    return "\n".join(out)


if __name__ == "__main__":
    (OUT / "tables.md").write_text(to_md())
    (OUT / "tables_full.html").write_text(to_html())  # with the source of every row; for_page.py makes the page's shorter tables.html
    print("wrote", OUT / "tables.md", "and", OUT / "tables_full.html")
