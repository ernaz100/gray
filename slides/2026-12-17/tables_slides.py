"""Writes the three table slides of the deck from tables/three.py (the papers' rows and ours), with fewer rows than the page.

    python3 slides/2026-12-17/tables_slides.py      (then slides/build.py for index.html)

On the slides the models are "ours": no run names. A row a paper retrained itself is marked with a star.
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
REPO = HERE.parent.parent / "tables"
sys.path.insert(0, str(REPO))
import three  # noqa: E402

OUT = HERE / "project/slides"
C = json.loads((REPO / "uem_columns.json").read_text())
KEEP = ("EgoAllo", "UniEgoMotion", "EgoPriMo", "EgoForce")
HEAD = {"Head Rot. Err.": "Head rot. ↓", "Head Trans. Err.": "Head trans. ↓", "MPJPE": "MPJPE ↓", "MPJPE-PA": "MPJPE-PA ↓", "MPJPE-H": "MPJPE-H ↓", "Wrist Err.": "Wrists ↓",
        "Joint Rot. Err.": "Joint rot. ↓", "Root Mean": "Root mean ↓", "Root Final": "Root final ↓", "Foot Slide": "Foot slide ↓", "Foot Contact": "Foot contact ↓", "Air": "Air ↓",
        "Sem. Sim. ↑": "Sem. sim. ↑", "FID": "FID ↓"}


def plain(text: str) -> str:
    return re.sub(r"<[^>]+>", "", text).replace("steerv1", "our model").replace("steerv2", "our second model")


def short(label: str) -> str:
    return label.replace(three.THEIRS, "*")


def shown(block, cols, drop=()):
    """The rows kept on a slide, the columns a paper's row fills, and the best of each column among the rows kept."""
    name, rows = block
    rows = [(label, kind, cells) for label, kind, cells, _ in rows if kind or (label.startswith(KEEP) and not label.startswith(drop))]
    keep = [c for c in range(len(cols)) if any(cells[c] not in ("", "–") for _, kind, cells in rows if not kind)]
    best = {}
    for c in keep:
        nums = [float(cells[c].split()[0]) for _, _, cells in rows if cells[c] not in ("", "–") and "‡" not in cells[c]]
        if len(nums) > 1:
            best[c] = max(nums) if cols[c] == three.UP else min(nums)
    return rows, keep, best


def table(first, label_of, groups, cols, same, width, first_width):
    """One table: groups of (rows, keep, best) that share the kept columns of the first group."""
    keep = groups[0][1][1]
    out = [f'<table class="t" style="width:{width}px">',
           f'<tr><th class="m" style="width:{first_width}px">{first}</th>' + "".join(f"<th>{HEAD[cols[c]]}</th>" for c in keep) + "</tr>"]
    for tag, (rows, _, best) in groups:
        for label, kind, cells in rows:
            tds = []
            for c in keep:
                value = cells[c]
                is_best = c in best and value not in ("", "–") and "‡" not in value and float(value.split()[0]) == best[c]
                cls = ("best" if same else "top") if is_best else ""
                tds.append(f'<td{" class=" + chr(34) + cls + chr(34) if cls else ""}>{value}</td>')
            out.append(f'<tr{" class=" + chr(34) + "ours" + chr(34) if kind else ""}><td class="m">{label_of(short(label), kind, tag)}</td>' + "".join(tds) + "</tr>")
    out.append("</table>")
    return "\n".join(out)


def slide(sid, eyebrow, title, tables, note, aside):
    text = f'<section id="{sid}" data-transition="fade">\n<p class="eyebrow">{eyebrow}</p>\n<h2>{title}</h2>\n' + "\n".join(tables) + f'\n<p class="note">{note}</p>\n<aside>{plain(aside)}</aside>\n</section>\n'
    assert "steer" not in text.lower(), sid
    (OUT / f"{sid}.html").write_text(text)
    print(sid, "rows:", text.count("<tr"), "cells:", text.count("<td") + text.count("<th"))


T = {t["task"]: t for t in three.tables(C)}
LEGEND = "Green: the best of the rows shown, all on the same clips. Pale green: the best number where clips or rules are not the same. ‡ flat hands, not ranked. * retrained by that paper’s authors."
name = lambda ours: (lambda label, kind, tag: ours if kind else label)  # noqa: E731

# reconstruction: the UniEgoMotion paper's clips, then EgoForce's and EgoPriMo's tables side by side
t = T["recon"]
a, force, primo = shown(t["blocks"][0], t["cols"]), shown(t["blocks"][1], t["cols"], drop=("EgoAllo",)), shown(t["blocks"][2], t["cols"])
slide("t-recon", "Tables · reconstruction", "Reconstruction: the head path is given",
      ['<div class="pair">',
       table("Ego-Exo4D · EgoForce paper", name("Ours, trained on Ego-Exo4D"), [("", force)], t["cols"], False, 960, 340),
       table("Nymeria · EgoPriMo paper", name("Ours"), [("", primo)], t["cols"], False, 664, 190),
       "</div>"],
      "Pale green: the best number of a table; clips or rules are not the same as the paper’s. * retrained by that paper’s authors. EgoForce’s table: whole sequences, head and wrist poses given; "
      "ours on UniEgoMotion’s 8 s clips, without wrists. EgoPriMo: MPJPE after one fit per sequence, on its own clips.",
      "Metres. Not on the slide: the UniEgoMotion paper’s Table 1 on its 4,405 Ego-Exo4D validation clips (it is on the page); there ours, the same network trained on that data for two hours, no text, "
      "scores MPJPE 0.093 for the paper’s 0.100 and FID 0.103 for 0.027. Left: the EgoForce paper’s Table 1 (EE4D-Motion at 10 fps), with its own UniEgoMotion row; it reconstructs only, so it is in this table alone. Right: the EgoPriMo paper’s Table I on its own "
      "Nymeria sequences; ours on our 3,663 held-out clips of 8 s. " + " ".join(t["notes"][1:]))

# forecasting
t = T["fore"]
a, b = shown(t["blocks"][0], t["cols"]), shown(t["blocks"][1], t["cols"])
slide("t-fore", "Tables · forecasting", "Forecasting: the first 2 s are given",
      [table("Ego-Exo4D · 2 to 4 s (UniEgoMotion paper)", name("Ours, trained on Ego-Exo4D"), [("", a)], t["cols"], True, 1664, 470),
       table("Nymeria · EgoPriMo paper", name("Ours"), [("", b)], t["cols"], False, 1664, 470)],
      LEGEND + f" For scale: a body that holds its pose scores MPJPE {three.f(C['ee4d/hold the starting pose']['fore'], 'mpjpe')} in the upper table.",
      "Metres. Upper table: the UniEgoMotion paper’s Table 2, errors over 2 to 4 s. Lower table: the EgoPriMo paper’s Table IV; ours over the 6 s that are not given. † floor per clip. EgoForce does not forecast. "
      + " ".join(t["notes"][2:]))

fore = OUT / "t-fore.html"  # the marks on foot slide and air are not explained on this slide: without them (the notes say what they were)
fore.write_text(fore.read_text().replace(" †</td>", "</td>"))

# generation: the EgoPriMo paper's table, errors over the whole clip (the UniEgoMotion paper's first-2-s table is on the page, not on the slide)
t = T["gen"]
b1, b2 = shown(t["blocks"][1], t["cols"]), shown(t["blocks"][2], t["cols"])
first = C["ee4d/hold the starting pose"]["gen"]
slide("t-gen", "Tables · generation", "Generation: only the first frame is given",
      [table("Whole clip (EgoPriMo paper)", lambda label, kind, tag: ("Ours" if kind else label) + " · " + tag, [("Ego-Exo4D", b1), ("Nymeria", b2)], t["cols"], False, 1664, 470)],
      "Pale green: the best number of a block; clips or rules are not the same as the paper’s. * retrained by the EgoPriMo authors. † floor per clip. "
      f"A body that holds its starting pose scores MPJPE {three.f(first, 'mpjpe_clip')} on Ego-Exo4D and {three.f(C['nym3663/hold the starting pose']['gen'], 'mpjpe_clip')} on Nymeria.",
      "Metres. The EgoPriMo paper’s Table II, errors over the whole clip, on Ego-Exo4D and on Nymeria; its UniEgoMotion rows are a UniEgoMotion that paper’s authors retrained. "
      f"The UniEgoMotion paper scores only the first 2 s: there it prints 0.226, ours scores {three.f(C[three.EE]['gen'], 'mpjpe')} and a body holding its pose {three.f(first, 'mpjpe')}; "
      "that table is on the page. EgoForce does not generate. " + " ".join(t["notes"][2:]))
