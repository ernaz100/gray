"""Every number of our rows in the two papers' tables, gathered into uem_columns.json (tables/build_tables.py reads it).

Joint measures: means over clips of the values stored by UniEgoMotion's eval/compute_3d_metrics.py; nothing is recomputed.
Paper column -> key: Head Rot. Err. head_rot_error; Head Trans. Err. head_trans_error; MPJPE mpjpe_body; MPJPE-PA mpjpe_body_pa;
MPJPE-H mpjpe_hand; Foot Slide sliding_pred; Foot Contact contact_validity_pred. Also air_pred (EgoPriMo's 'Air', assumed) and the
truth's own values. Forecasting over the 6 s not given ('rest'): the stored 2 s stretches, with clips that end early handled.
Added per row where the files exist: semantic similarity and FID (tables/semantic.py), the three floor measures with a floor
per clip (tables/foot_floor.py), and the EgoPriMo paper's reconstruction measures (tables/egoprimo_table1.py).

    python uem_columns.py        (CPU, a few seconds; run in tables/)
"""
import json
from pathlib import Path
import joblib, numpy as np

HERE = Path(__file__).parent
L = Path("/home/ericnazarenus/agent-workspace/gray/local"); D = L / "data"
S = D / "runs/steerv1/as_uem_nymeria_chain"
keys = (S / "clips.txt").read_text().split()             # the 3,663 clips with a sentence, in our folders' order
all_clips = (S / "all_clips.txt").read_text().split()    # the 4,909 clips, in the order of the baselines' files
order = {k: i for i, k in enumerate(all_clips)}
own = {k: i for i, k in enumerate(keys)}
PICK = np.array([order[k] for k in keys])
SEM = D / "tables-semantic"
FOOT = {}
for file in (D / "tables-foot/nymeria/foot_floor.json", D / "tables-foot/stand-still/foot_floor.json"):
    FOOT.update(json.loads(file.read_text()) if file.is_file() else {})


def mean(m, key, pick=None):
    if key not in m:
        return None
    a = np.ravel(np.asarray(m[key], dtype=float))
    if pick is not None and len(a) == len(order):
        a = a[pick]
    return float(np.nanmean(a))


def length(key):
    """Frames at 10 a second that a Nymeria clip has (some end before 8 s), from its name."""
    name, first, rest = key.split("___")
    last, k = rest.split("_start_")
    return min(80, -(-(int(last) - int(first) + 1) // 3) - int(k))


LEN = np.array([length(k) for k in all_clips]) if all_clips and "___" in all_clips[0] else None


def rest(m, key, stretches, names):
    """Mean over the named 2 s stretches, for the 3,663 clips; a stretch file may hold only the clips that reach it."""
    o = {k: i for i, k in enumerate(names)}
    lens = np.array([LEN[order[k]] for k in names])
    parts = []
    for s in stretches:
        if key + s not in m:
            return None
        v = np.ravel(np.asarray(m[key + s], dtype=float))
        if len(v) == len(names):
            parts.append(v[[o[k] for k in keys]])
            continue
        b = int(s.rsplit("_", 1)[1])
        has = next((lens > b + more for more in range(40) if int((lens > b + more).sum()) == len(v)), None)
        if has is None:
            return None
        at = np.cumsum(has) - 1
        parts.append(v[[at[o[k]] for k in keys if has[o[k]]]])
    return float(np.nanmean(np.concatenate(parts)))


FORCE = {}  # EgoForce's measures for some Ego-Exo4D folders (local/office/egoforce/egoforce_columns.py): name -> means over clips
for file in (L / "office/egoforce/result.json", D / "tables-egoforce/result.json"):
    if file.is_file():
        FORCE.update(json.loads(file.read_text())["mean over clips"])


def row(folder, pick=None, sem=None, foot=None, table1=None, nymeria=False, force=None):
    out = {}
    for task, seg in (("recon", ""), ("fore", "_seg_20"), ("gen", "_seg_0")):
        f = Path(folder) / f"metrics_3d_ee4d_{task}.pkl"
        if not f.is_file():
            out[task] = None
            continue
        m = joblib.load(f)
        n_file = len(np.ravel(m["mpjpe_body"]))
        r = {"n": int(n_file if pick is None or n_file != len(order) else len(pick))}
        # joint measures in the paper's window (whole clip for reconstruction, 2-4 s forecasting, 0-2 s generation)
        for name, key in (("head_rot", "head_rot_error"), ("head_trans", "head_trans_error"), ("mpjpe", "mpjpe_body"), ("mpjpe_pa", "mpjpe_body_pa"), ("mpjpe_h", "mpjpe_hand")):
            r[name] = mean(m, key + seg, pick)
            r[name + "_clip"] = mean(m, key, pick)
        # contact measures over the whole clip (the released model's stored values match the paper's this way)
        for name, key in (("slide", "sliding_pred"), ("contact", "contact_validity_pred"), ("air", "air_pred"), ("pene", "pene_pred"),
                          ("slide_truth", "sliding_gt"), ("contact_truth", "contact_validity_gt"), ("air_truth", "air_gt")):
            r[name] = mean(m, key, pick)
        if nymeria and task == "fore" and LEN is not None and n_file in (len(keys), len(order)) and (pick is not None or n_file == len(keys)):
            names = keys if n_file == len(keys) else all_clips
            r["mpjpe_rest"] = rest(m, "mpjpe_body", ("_seg_20", "_seg_40", "_seg_60"), names)
            r["mpjpe_pa_rest"] = rest(m, "mpjpe_body_pa", ("_seg_20", "_seg_40", "_seg_60"), names)
            r["mpjpe_h_rest"] = rest(m, "mpjpe_hand", ("_seg_20", "_seg_40", "_seg_60"), names)
        which = "subset" if pick is not None else "all"
        if sem:
            file, name = sem
            s = json.loads(file.read_text()).get(f"{name}/{task}") if file.is_file() else None
            s = s and (s.get(which) or (s.get("all") if s["all"]["clips"] == r["n"] else None))
            if s and s["clips"] == r["n"]:
                r["semantic"], r["fid"] = s["semantic_similarity"], s["fid"]
        if foot and f"{foot}/{task}" in FOOT:
            s = FOOT[f"{foot}/{task}"]
            s = s.get(which) or (s["all"] if s["all"]["clips"] == r["n"] else None)
            if s and s["clips"] == r["n"]:
                for who, tail in (("predicted", ""), ("recorded", "_truth")):
                    for a, b in (("slide", "slide"), ("contact_m", "contact"), ("air", "air")):
                        r[f"floor_{b}{tail}"] = s["clip_floor"][who][a]
        if force in FORCE and task == "recon":  # the wrists and the joints' rotations, as the EgoForce paper measures them
            r.update({"wrist": FORCE[force]["wrist"], "joint_rot": FORCE[force]["rot_global"], "jerk": FORCE[force]["jerk"]})
        if table1 and task == "recon" and (HERE / "egoprimo_table1" / f"{table1}.json").is_file():
            t = json.loads((HERE / "egoprimo_table1" / f"{table1}.json").read_text())
            t = t.get("mean over the clips in the list, m") if pick is not None else t["mean over clips, m"]
            if t:
                r.update({"fit_sequence": t["mpjpe_sequence_fit"], "root_mean": t["root_mean"], "root_final": t["root_final"], "fit_frame": t["mpjpe_frame_fit"], "raw": t["mpjpe_raw"]})
        out[task] = r
    return out


def ours(run, folder, label):  # one of our folders of tonight (person's shape): names of its files elsewhere
    return dict(folder=D / "runs" / run / folder, sem=(SEM / "nymeria-shape" / label[0] / "semantic.json", label[0]), foot=label[1], table1=label[1], nymeria=True)


def base(name, pick):  # a baseline's folder on Nymeria (4,909 clips in its files)
    return dict(folder=D / "nymeria-uem" / name, pick=pick, sem=(SEM / "nymeria-shape" / name / "semantic.json", name), foot=name, table1=f"{name}-nymeria", nymeria=True)


E = SEM / "ee4d-others/semantic.json"
ROWS = {
    "ee4d/UniEgoMotion released": dict(folder=L / "uniegomotion/exp/uem_v4b_dinov2", sem=(SEM / "ee4d/semantic.json", "uem-released"), force="uem"),
    "ee4d/ee-v2": dict(folder=D / "runs/ee-motion-v2/as_uem", sem=(SEM / "ee4d/semantic.json", "ee-v2"), force="ee-v2"),
    "ee4d/ee-v2 height from ankles": dict(folder=D / "runs/ee-motion-v2/as_uem_height"),
    "ee4d/uem-mix-v1": dict(folder=D / "ee4d-others/uem-mix-v1", sem=(E, "uem-mix-v1")),
    "ee4d/ee-v3": dict(folder=D / "ee4d-others/ee-v3", sem=(E, "ee-v3")),
    "ee4d/steer-ee-v1": dict(folder=D / "ee4d-others/steer-ee-v1", sem=(SEM / "ee4d-steer/semantic.json", "steer-ee-v1"), table1="steer-ee-v1-ee4d", force="ours-full"),
    "ee4d/steer-ee-v1 planner": dict(folder=D / "ee4d-others/steer-ee-v1-planner", sem=(SEM / "ee4d-steer/semantic.json", "steer-ee-v1-planner"), table1="steer-ee-v1-planner-ee4d", force="ours"),
    "ee4d/steer-ee-dino3": dict(folder=D / "ee4d-others/steer-ee-dino3", sem=(SEM / "ee4d-steer-dino3/semantic.json", "steer-ee-dino3")),
    "ee4d/steer-ee-dino3 planner": dict(folder=D / "ee4d-others/steer-ee-dino3-planner", sem=(SEM / "ee4d-steer-dino3/semantic.json", "steer-ee-dino3-planner")),
    "ee4d/hold the starting pose": dict(folder=D / "runs/stand-still/as_uem_ee4d", sem=(SEM / "ee4d-still/semantic.json", "stand-still")),
    # as first written: the average body shape
    "nym3663/steerv1 planner (one window)": dict(folder=D / "runs/steerv1/as_uem_nymeria_planner", foot="steerv1-planner", nymeria=True),
    "nym3663/steerv1 chained": dict(folder=D / "runs/steerv1/as_uem_nymeria_chain", sem=(SEM / "nymeria/semantic.json", "steerv1"), foot="steerv1-chain", table1="steerv1", nymeria=True),
    "nym3663/steerv1 20 steps full noise": dict(folder=D / "runs/steerv1/as_uem_nymeria", sem=(SEM / "nymeria-why/semantic.json", "steerv1-20-steps-full-noise"), foot="steerv1-full", nymeria=True),
    "nym3663/steerv2 planner (one window)": dict(folder=D / "runs/steerv2/as_uem_nymeria_planner", nymeria=True),
    "nym3663/steerv2 chained": dict(folder=D / "runs/steerv2/as_uem_nymeria_chain", sem=(SEM / "nymeria/semantic.json", "steerv2-first"), foot="steerv2-chain", table1="steerv2-first", nymeria=True),
    "nym3663/steerv2-expect80 planner (one window)": dict(folder=D / "runs/steerv2-expect80/as_uem_nymeria_planner", nymeria=True),
    "nym3663/steerv2-expect80 chained": dict(folder=D / "runs/steerv2-expect80/as_uem_nymeria_chain", sem=(SEM / "nymeria/semantic.json", "steerv2-expect80"), foot="steerv2-expect80-chain", table1="steerv2-expect80", nymeria=True),
    "nym3663/EgoPriMo reimplementation (pinhole)": dict(folder=D / "runs/egoprimo/as_uem_pinhole", sem=(SEM / "nymeria/semantic.json", "egoprimo-reimplementation"), foot="egoprimo", table1="egoprimo-reimplementation", nymeria=True),
    # written again on 16 Dec with the recorded person's shape, all three tasks over 8 s
    "nym3663/steerv1, person's shape, 20 steps full noise": ours("steerv1", "as_uem_nymeria_shape_full", ("steerv1-full", "steerv1-shape-full")),
    "nym3663/steerv1, person's shape, planner": ours("steerv1", "as_uem_nymeria_shape_planner", ("steerv1-planner", "steerv1-shape-planner")),
    "nym3663/steerv2-expect80, person's shape, 20 steps full noise": ours("steerv2-expect80", "as_uem_nymeria_shape_full", ("steerv2-expect80-full", "steerv2-expect80-shape-full")),
    "nym3663/steerv2-expect80, person's shape, planner": ours("steerv2-expect80", "as_uem_nymeria_shape_planner", ("steerv2-expect80-planner", "steerv2-expect80-shape-planner")),
    "nym3663/EgoPriMo reimplementation, person's shape": ours("egoprimo", "as_uem_pinhole_shape", ("egoprimo-pinhole", "egoprimo-shape")),
    "nym3663/recorded through our decoder": dict(folder=D / "runs/steer-codec/as_uem_nymeria", sem=(SEM / "nymeria-why/semantic.json", "recorded-through-our-decoder"), foot="recorded-through-decoder", nymeria=True),
    "nym3663/recorded through our decoder, person's shape": dict(folder=D / "runs/steer-codec/as_uem_nymeria_shape", sem=(SEM / "nymeria-why-shape/semantic.json", "recorded-through-our-decoder-recorded-shape"),
                                                                 foot="recorded-through-decoder-shape", nymeria=True),
}
ROWS["nym3663/hold the starting pose"] = dict(folder=D / "runs/stand-still/as_uem_nymeria", sem=(SEM / "nymeria-shape/stand-still/semantic.json", "stand-still"), foot="stand-still", nymeria=True)
for name in ("uem-mix-v1", "uem-released", "uem-text-v1", "uem-text-v1-notext", "ee-v2"):
    ROWS[f"nym3663/{name}"] = base(name, PICK)
    ROWS[f"nym4909/{name}"] = base(name, None)

if __name__ == "__main__":
    result = {name: row(**spec) for name, spec in ROWS.items()}
    (HERE / "uem_columns.json").write_text(json.dumps(result, indent=1))
    f = lambda v, d=3: "   -  " if v is None else f"{v:6.{d}f}"
    for task, title in (("recon", "RECONSTRUCTION (whole clip)"), ("fore", "FORECASTING (J at 2-4 s; contact over the clip)"), ("gen", "GENERATION (J at 0-2 s; contact over the clip)")):
        print(f"\n{title}\n{'':62s} n     HRot  HTrans  MPJPE  MPJPE-PA MPJPE-H  Slide  Contact  Air  | J clip J-PA clip |  rest   PA   | floor per clip: slide contact air (recorded) |  SS    FID  | fit/seq root mean final")
        for name, r in result.items():
            r = r[task]
            if r is None:
                print(f"{name:62s} (no file)"); continue
            g = r.get
            print(f"{name:62s} {r['n']:5d} {f(r['head_rot'])} {f(r['head_trans'])} {f(r['mpjpe'])} {f(r['mpjpe_pa'])} {f(r['mpjpe_h'])} {f(r['slide'],2)} {f(r['contact'])} {f(r['air'])} | {f(r['mpjpe_clip'])} {f(r['mpjpe_pa_clip'])} |"
                  f" {f(g('mpjpe_rest'))} {f(g('mpjpe_pa_rest'))} | {f(g('floor_slide'),2)} {f(g('floor_contact'))} {f(g('floor_air'))} ({f(g('floor_slide_truth'),2)} {f(g('floor_contact_truth'))} {f(g('floor_air_truth'))}) |"
                  f" {f(g('semantic'))} {f(g('fid'))} | {f(g('fit_sequence'))} {f(g('root_mean'))} {f(g('root_final'))}")
