"""Writes the three table slides of the deck from tables/three.py (the papers' rows and ours), with fewer rows than the page."""
import json
import re
import sys
from pathlib import Path

REPO = Path("/home/ericnazarenus/agent-workspace/gray/repo/tables")
sys.path.insert(0, str(REPO))
import three  # noqa: E402

OUT = Path(__file__).parent / "root/project/slides"
C = json.loads((REPO / "uem_columns.json").read_text())
KEEP = {"EgoAllo", "UniEgoMotion", "EgoPriMo", "Two-stage"}
HEAD = {"Head Rot. Err.": "Head rot. ↓", "Head Trans. Err.": "Head trans. ↓", "MPJPE": "MPJPE ↓", "MPJPE-PA": "MPJPE-PA ↓", "MPJPE-H": "MPJPE-H ↓", "Root Mean": "Root mean ↓",
        "Root Final": "Root final ↓", "Foot Slide": "Foot slide ↓", "Foot Contact": "Foot contact ↓", "Air": "Air ↓", "Sem. Sim. ↑": "Sem. sim. ↑", "FID": "FID ↓"}
plain = lambda s: re.sub(r"<[^>]+>", "", s)  # noqa: E731


def shown(block, cols):
    """The rows kept on a slide, the columns a paper's row fills, and the best of each column among the rows kept."""
    name, rows = block
    rows = [(label, kind, cells) for label, kind, cells, _ in rows if kind or label in KEEP]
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
            out.append(f'<tr{" class=" + chr(34) + "ours" + chr(34) if kind else ""}><td class="m">{label_of(label, kind, tag)}</td>' + "".join(tds) + "</tr>")
    out.append("</table>")
    return "\n".join(out)


def slide(sid, eyebrow, title, tables, note, aside):
    text = f'<section id="{sid}" data-transition="fade">\n<p class="eyebrow">{eyebrow}</p>\n<h2>{title}</h2>\n' + "\n".join(tables) + f'\n<p class="note">{note}</p>\n<aside>{aside}</aside>\n</section>\n'
    (OUT / f"{sid}.html").write_text(text)
    print(sid, "rows:", text.count("<tr"), "cells:", text.count("<td") + text.count("<th"))


T = {t["task"]: t for t in three.tables(C)}
LEGEND = "Green: the best of the rows shown, all on the same clips. Pale green: the best number where the clips are not the same. ‡ flat hands, not ranked."
name = lambda ours: (lambda label, kind, tag: ours if kind else label)  # noqa: E731

# reconstruction
t = T["recon"]
a, b = shown(t["blocks"][0], t["cols"]), shown(t["blocks"][1], t["cols"])
slide("t-recon", "Tables · reconstruction", "Reconstruction: the head path is given",
      [table("Ego-Exo4D · UniEgoMotion paper’s clips", name("Ours, trained on Ego-Exo4D"), [("", a)], t["cols"], True, 1664, 380),
       table("Nymeria · EgoPriMo paper", name("Ours (steerv1)"), [("", b)], t["cols"], False, 1100, 380)],
      LEGEND + " Nymeria: MPJPE after one fit per sequence, as that paper defines it; its clips are not published, ours are our own held-out ones.",
      "Metres; foot slide in mm per frame. Upper table: the UniEgoMotion paper’s Table 1 on its 4,405 Ego-Exo4D validation clips; ours is steerv1’s network trained on that data for two hours, no text, "
      "scored by the paper’s script on the same clips. Lower table: the EgoPriMo paper’s Table I on its own Nymeria sequences; ours is steerv1 on our 3,663 held-out clips of 8 s. "
      + " ".join(plain(n) for n in t["notes"][1:]))

# forecasting
t = T["fore"]
a, b = shown(t["blocks"][0], t["cols"]), shown(t["blocks"][1], t["cols"])
slide("t-fore", "Tables · forecasting", "Forecasting: the first 2 s are given",
      [table("Ego-Exo4D · UniEgoMotion paper · 2 to 4 s", name("Ours, trained on Ego-Exo4D"), [("", a)], t["cols"], True, 1664, 470),
       table("Nymeria · EgoPriMo paper", name("Ours (steerv1)"), [("", b)], t["cols"], False, 1664, 470)],
      LEGEND + f" For scale: a body that holds its pose scores MPJPE {three.f(C['ee4d/hold the starting pose']['fore'], 'mpjpe')} in the upper table.",
      "Metres. Upper table: the UniEgoMotion paper’s Table 2, errors over 2 to 4 s. Lower table: the EgoPriMo paper’s Table IV; ours over the 6 s that are not given. † floor per clip. "
      + " ".join(plain(n) for n in t["notes"][2:]))

# generation
t = T["gen"]
a = shown(t["blocks"][0], t["cols"])
b1, b2 = shown(t["blocks"][1], t["cols"]), shown(t["blocks"][2], t["cols"])
slide("t-gen", "Tables · generation", "Generation: only the first frame is given",
      [table("Ego-Exo4D · UniEgoMotion paper · 0 to 2 s", name("Ours, trained on Ego-Exo4D"), [("", a)], t["cols"], True, 1664, 470),
       table("EgoPriMo paper · whole clip", lambda label, kind, tag: ("Ours" if kind else label) + " · " + tag, [("Ego-Exo4D", b1), ("Nymeria", b2)], t["cols"], False, 1664, 470)],
      LEGEND + f" For scale: a body that holds its starting pose scores MPJPE {three.f(C['ee4d/hold the starting pose']['gen'], 'mpjpe')} in the upper table.",
      "Metres. Upper table: the UniEgoMotion paper’s Table 2, errors over 0 to 2 s. Lower table: the EgoPriMo paper’s Table II, errors over the whole clip, on Ego-Exo4D and on Nymeria. † floor per clip. "
      + " ".join(plain(n) for n in t["notes"][2:]))
