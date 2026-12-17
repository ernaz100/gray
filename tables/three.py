"""Three tables, one per task: every measure the two papers report as columns, the rows the papers print, and one row of ours.

Asked by the owner on 17 Dec 2026 ("3 tables for all 3 tasks; take all the metrics of the paper and add the numbers the papers
report; then ours; not so many rows"). Columns: the union of the UniEgoMotion paper's (Tables 1 and 2) and the EgoPriMo
paper's (Tables I, II, IV); units as printed, metres, Foot Slide in mm per frame. Rows: the methods each paper prints (not
its ablations), block by block, and ours under each block in that paper's definitions: on Ego-Exo4D the network of steerv1
trained there, on Nymeria steerv1, both drawn as the planner draws. Ours is read from uem_columns.json.
for_page.py puts the HTML at the top of the page's view "Tables"; build_tables.py writes three.md.
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
EE, NY = "ee4d/steer-ee-v1 planner", "nym3663/steerv1, person's shape, planner"
EE_FULL, NY_FULL = "ee4d/steer-ee-v1", "nym3663/steerv1, person's shape, 20 steps full noise"
OURS_EE = "<code>steerv1</code>, trained on Ego-Exo4D"
OURS_NY = "<code>steerv1</code>"
RECON = ("Head Rot. Err.", "Head Trans. Err.", "MPJPE", "MPJPE-PA", "MPJPE-H", "Wrist Err.", "Joint Rot. Err.", "Root Mean", "Root Final", "Foot Slide", "Foot Contact", "Sem. Sim. ↑", "FID")
LATER = ("MPJPE", "MPJPE-PA", "MPJPE-H", "Foot Slide", "Foot Contact", "Air", "Sem. Sim. ↑", "FID")
UP = "Sem. Sim. ↑"  # the one column where higher is better
B_UEM = "Ego-Exo4D · UniEgoMotion paper, {table} · its 4,405 validation clips; ours on the same clips, by the paper's script"
B_PRIMO_NY = "Nymeria · EgoPriMo paper, {table} · its clips are not published; ours on our 3,663 held-out clips"
B_PRIMO_EE = "Ego-Exo4D · EgoPriMo paper, {table} · errors over the whole clip"
B_FORCE = "Ego-Exo4D · EgoForce paper, Table 1 · EE4D-Motion at 10 fps, whole sequences, head and wrist poses given; ours as in the first block: 8 s clips, no wrists"
THEIRS = " (retrained by that paper's authors)"


def uem_row(head_rot, head_trans, mpjpe, pa, hands, slide, contact, sim, fid):  # the UniEgoMotion paper's reconstruction columns
    return [head_rot, head_trans, mpjpe, pa, hands, "", "", "", "", slide, contact, sim, fid]


def primo_row(mpjpe, pa, root_mean, root_final):  # the EgoPriMo paper's
    return ["", "", mpjpe, pa, "", "", "", root_mean, root_final, "", "", "", ""]


def force_row(head, mpjpe, wrist, rotation, sim, fid):  # the EgoForce paper's: Head PE, MPJPE, Wrist PE, MPJRE-F, Semantic, FID
    return ["", head, mpjpe, "", "", wrist, rotation, "", "", "", "", sim, fid]


def f(r: dict, key: str, digits: int = 3, mark: str = "") -> str:
    v = r.get(key)
    return "" if v is None else f"{v:.{digits}f}{mark}"


def tables(C: dict) -> list[dict]:
    e, n = C[EE], C[NY]
    ef, nf = C[EE_FULL], C[NY_FULL]
    out = []
    # ------------------------------------------------------------------------------------------------ reconstruction
    r = e["recon"]
    ours_ee = [f(r, "head_rot"), f(r, "head_trans"), f(r, "mpjpe"), f(r, "mpjpe_pa"), f(r, "mpjpe_h", 3, " ‡"), f(r, "wrist"), f(r, "joint_rot"), f(r, "root_mean"), f(r, "root_final"),
               f(r, "slide", 2), f(r, "contact"), f(r, "semantic"), f(r, "fid")]
    ours_force = force_row(f(r, "head_trans"), f(r, "mpjpe"), f(r, "wrist"), f(r, "joint_rot"), f(r, "semantic"), f(r, "fid"))
    released = C["ee4d/UniEgoMotion released"]["recon"]
    r = n["recon"]
    ours_ny = [f(r, "head_rot"), f(r, "head_trans"), f(r, "fit_sequence"), f(r, "mpjpe_pa"), f(r, "mpjpe_h", 3, " ‡"), "", "", f(r, "root_mean"), f(r, "root_final"),
               f(r, "floor_slide", 2, " †"), f(r, "floor_contact", 3, " †"), f(r, "semantic"), f(r, "fid")]
    out.append({
        "task": "recon", "title": "Reconstruction", "sub": "every image and the whole head path are given · metres · lower is better, except Sem. Sim.", "cols": RECON,
        "blocks": [
            (B_UEM.format(table="Table 1"), True, [
                ("AvatarPoser", "", uem_row("–", "–", "0.116", "0.068", "0.240", "7.85", "0.042", "0.872", "0.082")),
                ("EgoEgo", "", uem_row("–", "–", "0.130", "0.075", "0.272", "3.90", "0.033", "0.858", "0.068")),
                ("EgoAllo", "", uem_row("–", "–", "0.163", "0.071", "0.273", "4.10", "0.056", "0.885", "0.043")),
                ("UniEgoMotion", "", uem_row("0.260", "0.058", "0.100", "0.053", "0.180", "3.62", "0.027", "0.918", "0.027")),
                (OURS_EE, "ours", ours_ee)]),
            (B_FORCE, False, [
                ("EgoAllo", "", force_row("–", "0.168", "0.079", "0.612", "0.869", "0.045")),
                ("UniEgoMotion", "", force_row("0.034", "0.091", "0.089", "0.497", "0.917", "0.024")),
                ("EgoForce, online", "", force_row("0.072", "0.073", "0.076", "0.138", "0.987", "0.016")),
                ("EgoForce, offline", "", force_row("0.036", "0.042", "0.044", "0.059", "0.991", "0.012")),
                (OURS_EE, "ours", ours_force)]),
            (B_PRIMO_NY.format(table="Table I") + " · MPJPE after one fit over the sequence", False, [
                ("EgoAllo" + THEIRS, "", primo_row("0.189", "0.123", "0.535", "0.944")),
                ("EgoEgo" + THEIRS, "", primo_row("0.192", "0.133", "0.504", "0.886")),
                ("UniEgoMotion" + THEIRS, "", primo_row("0.389", "0.111", "1.063", "1.823")),
                ("EgoPriMo", "", primo_row("0.176", "0.075", "0.426", "0.810")),
                (OURS_NY, "ours", ours_ny)]),
        ],
        "notes": ["Empty: the paper does not report that measure. The flat hands are never marked as best.",
                  f"MPJPE: mean joint error; in the Nymeria block after one fit over the whole sequence, as that paper defines it (ours without a fit: {f(n['recon'], 'mpjpe')}). "
                  "MPJPE-PA: after a fit per frame. Root: the pelvis after matching the first frame, mean and at the end; the paper's 0.4 to 1.8 m point to longer sequences than our 8 s, "
                  "so those two columns do not compare in size. Foot Slide in mm per frame.",
                  "EgoForce reconstructs only, so it is in this table alone. Wrist Err.: distance of the two wrists; Joint Rot. Err.: difference of the joints' rotations (Frobenius norm), over 22 joints. "
                  "Its protocol is not UniEgoMotion's: EE4D-Motion at 10 fps, errors over whole sequences, head and wrist poses given; its online version sees no future, the offline one does. "
                  "The paper does not say how its EgoAllo and UniEgoMotion rows were made (UniEgoMotion: 0.091 there, 0.100 in its own paper). The released UniEgoMotion scored by us in UniEgoMotion's protocol gives "
                  f"MPJPE {f(released, 'mpjpe')}, wrists {f(released, 'wrist')}, rotation {f(released, 'joint_rot')}. The paper's numbers were checked against its arXiv page on 17 Dec.",
                  "‡ ours has no fingers; flat hands are written out. † with a floor per clip: our Nymeria conversion has no scanned floor.",
                  f"Ours is drawn as the planner draws, 4 steps and reduced noise. With 20 steps and full noise: MPJPE {f(ef['recon'], 'mpjpe')} and FID {f(ef['recon'], 'fid')} on Ego-Exo4D, "
                  f"FID {f(nf['recon'], 'fid')} on Nymeria."],
    })
    # ------------------------------------------------------------------------------------- forecasting and generation
    def later_ee(task, whole=False):
        r = e[task]
        return [f(r, "mpjpe_clip" if whole else "mpjpe"), f(r, "mpjpe_pa_clip" if whole else "mpjpe_pa"), f(r, "mpjpe_h_clip" if whole else "mpjpe_h", 3, " ‡"),
                f(r, "slide", 2), f(r, "contact"), f(r, "air"), f(r, "semantic"), f(r, "fid")]

    def later_ny(task):
        r = n[task]
        tail = "_clip" if task == "gen" else "_rest"
        return [f(r, "mpjpe" + tail), f(r, "mpjpe_pa" + tail), f(r, "mpjpe_h" + tail, 3, " ‡"), f(r, "floor_slide", 2, " †"), f(r, "floor_contact", 3, " †"), f(r, "floor_air", 3, " †"),
                f(r, "semantic"), f(r, "fid")]

    common = ["Empty: the paper does not report that measure. The flat hands are never marked as best. Foot Slide in mm per frame; Air: share of frames with the body off the floor.",
              "‡ ours has no fingers; flat hands are written out. † with a floor per clip: our Nymeria conversion has no scanned floor."]
    still_ee, still_ny = C["ee4d/hold the starting pose"], C["nym3663/hold the starting pose"]
    out.append({
        "task": "fore", "title": "Forecasting", "sub": "the first 2 s are given · metres · lower is better, except Sem. Sim.", "cols": LATER,
        "blocks": [
            (B_UEM.format(table="Table 2") + " · errors over 2 to 4 s", True, [
                ("LSTM", "", ["0.238", "0.066", "0.330", "7.23", "0.031", "", "0.849", "0.058"]),
                ("Two-stage", "", ["0.253", "0.072", "0.361", "3.55", "0.026", "", "0.850", "0.038"]),
                ("UniEgoMotion", "", ["0.206", "0.071", "0.308", "2.60", "0.026", "", "0.849", "0.047"]),
                (OURS_EE, "ours", later_ee("fore"))]),
            (B_PRIMO_NY.format(table="Table IV") + " · ours: errors over the 6 s not given", False, [
                ("UniEgoMotion" + THEIRS, "", ["0.888", "0.124", "", "2.72", "", "0.079", "0.801", "0.066"]),
                ("EgoPriMo", "", ["0.456", "0.111", "", "1.24", "", "0.026", "0.860", "0.029"]),
                (OURS_NY, "ours", later_ny("fore"))]),
        ],
        "notes": common + [f"The EgoPriMo paper does not say how much it gives or which seconds it scores. Ours is drawn as the planner draws; with 20 steps and full noise its FID is "
                           f"{f(ef['fore'], 'fid')} on Ego-Exo4D and {f(nf['fore'], 'fid')} on Nymeria, its MPJPE {f(ef['fore'], 'mpjpe')} and {f(nf['fore'], 'mpjpe_rest')}.",
                           f"For scale: a body that holds the pose it has at 2 s scores MPJPE {f(still_ee['fore'], 'mpjpe')} on Ego-Exo4D and {f(still_ny['fore'], 'mpjpe_rest')} on Nymeria."],
    })
    out.append({
        "task": "gen", "title": "Generation", "sub": "only the first frame is given · metres · lower is better, except Sem. Sim.", "cols": LATER,
        "blocks": [
            (B_UEM.format(table="Table 2") + " · errors over 0 to 2 s", True, [
                ("LSTM", "", ["0.216", "0.067", "0.308", "6.83", "0.028", "", "0.809", "0.090"]),
                ("Two-stage", "", ["0.222", "0.072", "0.323", "4.35", "0.026", "", "0.822", "0.037"]),
                ("UniEgoMotion", "", ["0.226", "0.070", "0.321", "2.89", "0.025", "", "0.817", "0.043"]),
                (OURS_EE, "ours", later_ee("gen"))]),
            (B_PRIMO_EE.format(table="Table II"), False, [
                ("UniEgoMotion" + THEIRS, "", ["0.488", "0.116", "", "1.84", "", "0.055", "0.836", "0.041"]),
                ("EgoPriMo", "", ["0.452", "0.106", "", "1.42", "", "0.041", "0.852", "0.035"]),
                (OURS_EE, "ours", later_ee("gen", whole=True))]),
            (B_PRIMO_NY.format(table="Table II") + " · errors over the whole clip", False, [
                ("UniEgoMotion" + THEIRS, "", ["1.168", "0.127", "", "4.37", "", "0.091", "0.689", "0.086"]),
                ("EgoPriMo", "", ["0.477", "0.113", "", "1.26", "", "0.024", "0.855", "0.032"]),
                (OURS_NY, "ours", later_ny("gen"))]),
        ],
        "notes": common + [f"Ours is drawn as the planner draws; with 20 steps and full noise its FID is {f(ef['gen'], 'fid')} on Ego-Exo4D and {f(nf['gen'], 'fid')} on Nymeria, "
                           f"its MPJPE over 0 to 2 s {f(ef['gen'], 'mpjpe')} on Ego-Exo4D and over the whole clip {f(nf['gen'], 'mpjpe_clip')} on Nymeria.",
                           f"For scale: a body that holds its starting pose scores MPJPE {f(still_ee['gen'], 'mpjpe')} over 0 to 2 s on Ego-Exo4D and {f(still_ny['gen'], 'mpjpe_clip')} over the whole clip on Nymeria."],
    })
    for t in out:  # per block and column: the best value, the second best, and who has the best
        made, said = [], []
        for name, same, rows in t["blocks"]:
            marks = [[""] * len(t["cols"]) for _ in rows]
            wins, ranked = {}, 0  # method -> the columns it is best in; columns with two values or more
            for c, col in enumerate(t["cols"]):
                got = [(float(cells[c].split()[0]), i) for i, (_, _, cells) in enumerate(rows) if cells[c] not in ("", "–") and "‡" not in cells[c]]
                if len(got) < 2:
                    continue
                ranked += 1
                order = sorted({v for v, _ in got}, reverse=col == UP)
                for v, i in got:
                    if v == order[0]:
                        marks[i][c] = "best" if same else "low"
                        wins.setdefault(i, []).append(col.replace(" ↑", ""))
                    elif len(order) > 2 and v == order[1]:
                        marks[i][c] = "second"
            made.append((name, [(label, kind, cells, mark) for (label, kind, cells), mark in zip(rows, marks)]))
            ours = next(i for i, row in enumerate(rows) if row[1])
            parts = name.split(" · ")
            where = f"{parts[0]}, {parts[1].split(',')[0]}" + (", same clips" if same else ", not the same clips or rules")
            mine = wins.get(ours, [])
            parts = [f"ours is best in {len(mine)} of {ranked} measures" + (f" ({', '.join(mine)})" if mine else "")]
            parts += [f"{plain_name(rows[i][0])} in {len(cols)}" for i, cols in wins.items() if i != ours]
            said.append(f"<b>{where}:</b> " + "; ".join(parts) + ".")
        t["blocks"], t["lead"] = made, said
    return out


def plain_name(label: str) -> str:
    return label.replace("<code>", "").replace("</code>", "")


def head(col: str) -> str:
    return col if col == UP else col + " ↓"


LEGEND = ('  <div class="legend"><span><span class="key best">0.093</span>best, rows on the same clips</span>'
          '<span><span class="key low">0.089</span>best number, but the rows are not on the same clips</span>'
          '<span><span class="key second">0.100</span>second best</span>'
          '<span><span class="key ours">ours</span>our row</span><span>↓ lower is better · ↑ higher is better</span></div>')


def to_html(C: dict) -> str:
    out = [LEGEND, ""]
    for t in tables(C):
        n = len(t["cols"])
        out.append('  <div class="panel">')
        out.append(f'    <header><h2>{t["title"]}</h2><span>{t["sub"]}</span></header>')
        out.append('    <div class="pad">' + "".join(f'<p class="wins">{line}</p>' for line in t["lead"]) + "</div>")
        out.append('    <div class="scroll" style="border-top:1px solid var(--line)"><table class="cmp papers">')
        out.append("      <tr><th>Method</th>" + "".join(f'<th class="n">{head(c)}</th>' for c in t["cols"]) + "</tr>")
        for name, rows in t["blocks"]:
            out.append(f'      <tr class="grp"><th colspan="{n + 1}">{name}</th></tr>')
            for label, kind, cells, marks in rows:
                tds = "".join(f'<td class="n{" " + m if m else ""}">{c}</td>' for c, m in zip(cells, marks))
                chip = ' <span class="chip">ours</span>' if kind else ""
                out.append(f'      <tr{" class=" + chr(34) + "ours" + chr(34) if kind else ""}><td>{label}{chip}</td>{tds}</tr>')
        out.append("    </table></div>")
        out.append('    <p class="note">' + " ".join(t["notes"]) + "</p>")
        out.append("  </div>")
        out.append("")
    return "\n".join(out)


def to_md(C: dict) -> str:
    plain = lambda s: s.replace("<code>", "`").replace("</code>", "`")  # noqa: E731
    out = ["# Three tables: the papers' measures, the papers' rows, and ours", "",
           "One table per task. Columns: every measure the UniEgoMotion paper (arXiv 2508.01126) and the EgoPriMo paper (arXiv 2606.08495) report, in their units. "
           "Rows: what each paper prints for its methods, then ours in that paper's definitions. Bold: the best of its block (in the EgoPriMo paper's blocks the rows are on different clips). "
           "Built by `three.py`; ours from `uem_columns.json`. "
           "More rows of ours and the baselines we scored ourselves: `summary.md`, `tables.md`.", ""]
    for t in tables(C):
        out += [f"## {t['title']}", "", t["sub"], "", *[plain(line).replace("<b>", "**").replace("</b>", "**") + "  " for line in t["lead"]], "",
                "| Method | " + " | ".join(head(c) for c in t["cols"]) + " |", "|---|" + "---:|" * len(t["cols"])]
        for name, rows in t["blocks"]:
            out.append(f"| **{plain(name)}** |" + " |" * len(t["cols"]))
            for label, kind, cells, marks in rows:
                out.append(f"| {plain(label)}{' (ours)' if kind else ''} | " + " | ".join(f"**{c}**" if m in ("best", "low") else c for c, m in zip(cells, marks)) + " |")
        out += [""] + [f"- {plain(note)}" for note in t["notes"]] + [""]
    return "\n".join(out)


if __name__ == "__main__":
    columns = json.loads((HERE / "uem_columns.json").read_text())
    (HERE / "three.md").write_text(to_md(columns))
    print(to_md(columns))
