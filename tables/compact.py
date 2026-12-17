"""The short tables: ours against the baselines, one table per task (reconstruction, forecasting, generation), four numbers a row.

Joint error and joint error after a fit per frame in cm, FID and semantic similarity (TMR), in the windows of the UniEgoMotion
paper (whole clip; 2 to 4 s; 0 to 2 s). Rows scored by us come from uem_columns.json; rows printed in papers are typed in
below, in cm. for_page.py puts the HTML at the top of the page's view "Tables" (the full tables go into a fold under it);
build_tables.py writes summary.md.
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
N, E = "nym3663/", "ee4d/"
TASKS = (
    ("recon", "Reconstruction: every image and the whole head path are given", "joint error over the whole clip"),
    ("fore", "Forecasting: the first 2 s are given", "joint error over the next 2 s (2 to 4 s)"),
    ("gen", "Generation: only the first frame is given", "joint error over the first 2 s"),
)
LEAD = {
    "recon": "Ours is ahead on joint error on both datasets. UniEgoMotion trained on the same data has the lower FID.",
    "fore": "Ours is ahead of every baseline on joint error. A body that does not move scores as well, so read the FID with it: UniEgoMotion's is lower.",
    "gen": "Ours is ahead of every baseline on joint error. A body that does not move scores lower still, so read the FID with it: UniEgoMotion's is lower.",
}
NYMERIA = "Held-out Nymeria · 3,663 clips with a sentence, homes never seen"
EGOEXO = "Ego-Exo4D · the UniEgoMotion paper's own 4,405 validation clips, no text"

# (label, small print, kind, source). kind: "ours", "model" (a baseline scored on these clips), "ref" (printed on other clips or
# under other rules, or not a method: grey, never bold). source: a key of uem_columns.json, or per task (cm, cm, FID, similarity, mark).
ROWS = {
    NYMERIA: [
        ("<code>steerv1</code>", "as the planner draws: 4 steps, reduced noise", "ours", N + "steerv1, person's shape, planner"),
        ("<code>steerv1</code>, full noise", "20 steps", "ours", N + "steerv1, person's shape, 20 steps full noise"),
        ("EgoPriMo, our reimplementation", "no code is released; the paper's own numbers are the next row", "model", N + "EgoPriMo reimplementation, person's shape"),
        ("EgoPriMo, as its paper prints", "its own Nymeria clips, which are not published", "ref",
         {"recon": (17.6, 7.5, None, None, "a"), "fore": (45.6, 11.1, 0.029, 0.860, "b"), "gen": (47.7, 11.3, 0.032, 0.855, "b")}),
        ("UniEgoMotion given the same sentence", "its code with a text input, trained by us on Nymeria", "model", N + "uem-text-v1"),
        ("UniEgoMotion, no text", "retrained by us on Nymeria and Ego-Exo4D", "model", N + "uem-mix-v1"),
        ("UniEgoMotion as released", "never trained on Nymeria", "model", N + "uem-released"),
        ("EgoAllo, as the EgoPriMo paper prints", "that paper's clips; head path only", "ref", {"recon": (18.9, 12.3, None, None, "a")}),
        ("A body that holds its starting pose", "the recorded pose, which no model is given: a reference, not a method", "ref", N + "hold the starting pose"),
    ],
    EGOEXO: [
        ("<code>steerv1</code>'s network trained on Ego-Exo4D", "as the planner draws; trained 17 Dec, no text", "ours", E + "steer-ee-v1 planner"),
        ("the same, full noise", "20 steps", "ours", E + "steer-ee-v1"),
        ("UniEgoMotion, as its paper prints", "the released model scored here gives the same within 0.2 cm", "model",
         {"recon": (10.0, 5.3, 0.027, 0.918, ""), "fore": (20.6, 7.1, 0.047, 0.849, ""), "gen": (22.6, 7.0, 0.043, 0.817, "")}),
        ("EgoAllo", "as the UniEgoMotion paper prints", "model", {"recon": (16.3, 7.1, 0.043, 0.885, "")}),
        ("EgoEgo", "as the UniEgoMotion paper prints", "model", {"recon": (13.0, 7.5, 0.068, 0.858, "")}),
        ("AvatarPoser", "as the UniEgoMotion paper prints", "model", {"recon": (11.6, 6.8, 0.082, 0.872, "")}),
        ("Two-stage baseline", "as the UniEgoMotion paper prints", "model", {"fore": (25.3, 7.2, 0.038, 0.850, ""), "gen": (22.2, 7.2, 0.037, 0.822, "")}),
        ("LSTM", "as the UniEgoMotion paper prints", "model", {"fore": (23.8, 6.6, 0.058, 0.849, ""), "gen": (21.6, 6.7, 0.090, 0.809, "")}),
        ("EgoForce, as its paper prints", "online; given both wrists as well; scored over whole sequences. Offline: 4.2", "ref", {"recon": (7.3, None, None, None, "")}),
        ("EgoPriMo, as its paper prints", "", "ref", {"gen": (45.2, 10.6, 0.035, 0.852, "b")}),
        ("A body that holds its starting pose", "the recorded pose, which no model is given: a reference, not a method", "ref", E + "hold the starting pose"),
    ],
}
COLUMNS = ("Joint error, cm", "After a fit, cm", "FID", "Similarity ↑")
# the table at the top: joint error and FID of the three tasks side by side, for the rows that matter most
GLANCE = {
    NYMERIA: ("<code>steerv1</code>", "<code>steerv1</code>, full noise", "EgoPriMo, our reimplementation", "EgoPriMo, as its paper prints", "UniEgoMotion given the same sentence",
              "UniEgoMotion, no text", "UniEgoMotion as released", "A body that holds its starting pose"),
    EGOEXO: ("<code>steerv1</code>'s network trained on Ego-Exo4D", "the same, full noise", "UniEgoMotion, as its paper prints", "EgoForce, as its paper prints", "A body that holds its starting pose"),
}


def values(C: dict, source, task):
    """(joint error cm, after a fit cm, FID, similarity, mark) of a row in a task, or None if the row has nothing there."""
    if isinstance(source, dict):
        return source.get(task)
    r = (C.get(source) or {}).get(task)
    if not r:
        return None
    return (100 * r["mpjpe"], 100 * r["mpjpe_pa"], r.get("fid"), r.get("semantic"), "")


def whole(C: dict, key: str, task: str) -> str:
    """Our joint error over the paper's longer window, for the notes: the whole clip in generation, the 6 s not given in forecasting."""
    r = C[key][task]
    return f"{100 * (r['mpjpe_clip'] if task == 'gen' else r['mpjpe_rest']):.1f}"


def notes(C: dict, task: str) -> list[str]:
    ours, here = N + "steerv1, person's shape, planner", E + "steer-ee-v1 planner"
    out = ["Bold: the best of the rows scored on these clips. Grey rows are printed for other clips or under other rules, or are a reference: not to be ranked. One sample per clip."]
    if task == "recon":
        t1 = json.loads((HERE / "egoprimo_table1" / "steerv1-shape-planner.json").read_text())["mean over clips, m"]["mpjpe_sequence_fit"]
        out.append(f"a: after one fit over the whole sequence, which is how that paper defines the error. By that definition <code>steerv1</code> scores {100 * t1:.1f} cm on our clips.")
    if task == "fore":
        out.append(f"b: over the paper's own, longer stretch, which it does not state. Over the 6 s not given <code>steerv1</code> scores {whole(C, ours, 'fore')} cm.")
    if task == "gen":
        out.append(f"b: over the whole clip. Over the whole 8 s <code>steerv1</code> scores {whole(C, ours, 'gen')} cm on Nymeria and the network trained on Ego-Exo4D {whole(C, here, 'gen')} cm there.")
    return out


def tables(C: dict) -> list[dict]:
    """Per task: title, sub, lead, groups of (name, rows of (label, small, kind, cells, bold flags)), notes."""
    out = []
    for task, title, window in TASKS:
        groups = []
        for name, rows in ROWS.items():
            got = [(label, small, kind, values(C, source, task)) for label, small, kind, source in rows]
            got = [g for g in got if g[3] is not None]
            best = []
            for column in range(4):  # the best among ours and the baselines on these clips
                pool = [g[3][column] for g in got if g[2] != "ref" and g[3][column] is not None]
                best.append((max(pool) if column == 3 else min(pool)) if pool else None)
            made = []
            for label, small, kind, v in got:
                cells = [("" if x is None else f"{x:.{1 if i < 2 else 3}f}") + (f" {v[4]}" if v[4] and i == 0 else "") for i, x in enumerate(v[:4])]
                bold = [kind != "ref" and v[i] is not None and best[i] is not None and round(v[i], 1 if i < 2 else 3) == round(best[i], 1 if i < 2 else 3) for i in range(4)]
                made.append((label, small, kind, cells, bold))
            groups.append((name, made))
        out.append({"task": task, "title": title, "sub": f"{window} · lower is better, except similarity", "lead": LEAD[task], "groups": groups, "notes": notes(C, task)})
    return out


def glance(C: dict) -> list[tuple]:
    """Per dataset: rows of (label, kind, six cells, six bold flags): joint error and FID of reconstruction, forecasting, generation."""
    out = []
    for name, wanted in GLANCE.items():
        got = []
        for label, small, kind, source in ROWS[name]:
            if label in wanted:
                v = [values(C, source, task) for task in ("recon", "fore", "gen")]
                got.append((label, kind, [x[i] if x else None for x in v for i in (0, 2)], [x[4] if x and i == 0 else "" for x in v for i in (0, 2)]))
        best = [min(pool) if (pool := [g[2][c] for g in got if g[1] != "ref" and g[2][c] is not None]) else None for c in range(6)]
        rows = []
        for label, kind, v, marks in got:
            digits = lambda c: 1 if c % 2 == 0 else 3  # noqa: E731
            cells = [("" if x is None else f"{x:.{digits(c)}f}") + (f" {marks[c]}" if marks[c] else "") for c, x in enumerate(v)]
            bold = [kind != "ref" and x is not None and round(x, digits(c)) == round(best[c], digits(c)) for c, x in enumerate(v)]
            rows.append((label, kind, cells, bold))
        out.append((name, rows))
    return out


GLANCE_NOTE = ("Error: mean joint error without any fit, over the whole clip (reconstruction), over 2 to 4 s (forecasting, the first 2 s given) and over 0 to 2 s (generation, the first frame given). "
               "Bold: the best of the rows scored on these clips. Grey rows are not to be ranked: printed for other clips or under other rules, or a reference. "
               "a: after one fit over the whole sequence. b: over that paper's own, longer stretch. EgoForce is given the wrists as well. "
               "Open a task below for the error after a fit, the similarity and the other baselines.")


def row_html(label: str, small: str, kind: str, cells: list[str], bold: list[bool], pairs: bool = False) -> str:
    chip = ' <span class="chip">ours</span>' if kind == "ours" else ""
    tds = "".join(f'<td class="n{" l" if pairs and i % 2 == 0 else ""}">{"<b>" + c + "</b>" if b else c}</td>' for i, (c, b) in enumerate(zip(cells, bold)))
    cls = {"ours": ' class="ours"', "ref": ' class="ref"'}.get(kind, "")
    return f'      <tr{cls}><td>{label}{chip}' + (f"<small>{small}</small>" if small else "") + f"</td>{tds}</tr>"


def to_html(C: dict) -> str:
    out = ['  <div class="panel">',
           '    <header><h2>At a glance: ours against the baselines in the three tasks</h2><span>joint error in cm and FID · lower is better</span></header>',
           '    <div class="scroll"><table class="cmp glance">',
           '      <colgroup><col style="width:31%">' + '<col style="width:11.5%">' * 6 + "</colgroup>",
           '      <tr><th rowspan="2">Method</th><th class="c" colspan="2">Reconstruction</th><th class="c" colspan="2">Forecasting</th><th class="c" colspan="2">Generation</th></tr>',
           '      <tr>' + '<th class="n l"><span class="w">Error, </span>cm</th><th class="n">FID</th>' * 3 + "</tr>"]
    for name, rows in glance(C):
        out.append(f'      <tr class="grp"><th colspan="7">{name}</th></tr>')
        out += [row_html(label, "", kind, cells, bold, pairs=True) for label, kind, cells, bold in rows]
    out += ["    </table></div>", f'    <p class="note">{GLANCE_NOTE}</p>', "  </div>", ""]
    for t in tables(C):
        out.append('  <details class="panel fold">')
        out.append(f'    <summary><span><h2>{t["title"]}</h2></span><span>{t["sub"]}</span></summary>')
        out.append(f'    <div class="pad"><p>{t["lead"]}</p></div>')
        out.append('    <div class="scroll" style="border-top:1px solid var(--line)"><table class="cmp">')
        out.append("      <tr><th>Method</th>" + "".join(f'<th class="n">{c}</th>' for c in COLUMNS) + "</tr>")
        for name, rows in t["groups"]:
            out.append(f'      <tr class="grp"><th colspan="5">{name}</th></tr>')
            out += [row_html(*row) for row in rows]
        out.append("    </table></div>")
        out.append('    <p class="note">' + " ".join(t["notes"]) + "</p>")
        out.append("  </details>")
        out.append("")
    return "\n".join(out)


def to_md(C: dict) -> str:
    plain = lambda s: s.replace("<code>", "`").replace("</code>", "`")  # noqa: E731
    out = ["# Ours against the baselines, one table per task", "",
           "Joint error and joint error after a fit per frame in cm, FID and semantic similarity (TMR); the windows are the UniEgoMotion paper's. "
           "Built by `compact.py` from `uem_columns.json`; printed rows are typed in from the papers. Every other column and row: `tables.md`.", ""]
    out += ["## At a glance", "", "Joint error in cm and FID per task.", "",
            "| Method | Reconstruction: error, cm | FID | Forecasting: error, cm | FID | Generation: error, cm | FID |", "|---|---:|---:|---:|---:|---:|---:|"]
    for name, rows in glance(C):
        out.append(f"| **{name}** | | | | | | |")
        for label, kind, cells, bold in rows:
            mark = " (ours)" if kind == "ours" else (" (printed elsewhere or a reference)" if kind == "ref" else "")
            out.append(f"| {plain(label)}{mark} | " + " | ".join(f"**{c}**" if b else c for c, b in zip(cells, bold)) + " |")
    out += ["", "- " + plain(GLANCE_NOTE), ""]
    for t in tables(C):
        out += [f"## {t['title']}", "", t["sub"], "", t["lead"], "", "| Method | " + " | ".join(COLUMNS) + " |", "|---|---:|---:|---:|---:|"]
        for name, rows in t["groups"]:
            out.append(f"| **{name}** | | | | |")
            for label, small, kind, cells, bold in rows:
                mark = " (ours)" if kind == "ours" else (" (printed elsewhere or a reference)" if kind == "ref" else "")
                out.append(f"| {plain(label)}{mark}" + (f": {plain(small)}" if small else "") + " | " + " | ".join(f"**{c}**" if b else c for c, b in zip(cells, bold)) + " |")
        out += [""] + [f"- {plain(n)}" for n in t["notes"]] + [""]
    return "\n".join(out)


if __name__ == "__main__":
    columns = json.loads((HERE / "uem_columns.json").read_text())
    (HERE / "summary.md").write_text(to_md(columns))
    print(to_md(columns))
