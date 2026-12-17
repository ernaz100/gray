#!/usr/bin/env python3
"""The page's version of the tables: tables_full.html without the source column and the paper's ablation rows, with short
cell notes; written to tables.html and, with --page, into the view "Tables" of the page.

    python3 tables/build_tables.py && python3 tables/for_page.py --page docs/index.html
"""
import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
DROP_ROWS = ("Transformer Encoder", "1D U-Net", "Global Motion Repre.", "Pelvis-centric Repre.", "CLIP encoder", "EgoVideo encoder", "<code>steerv2</code>, first training (9 Dec)")
SHORT = {
    "needs TMR weights": "TMR", "in a file on the cluster": "on Viper", "not reported": "\u2014", "not measured": "\u2014",
    "needs its prediction file (on the cluster)": "on Viper", "needs its prediction file": "on Viper",
    "still training; scored by queued jobs tonight": "training; scored tonight",
    "not run on these clips: trained on Nymeria with a sentence; the image features they read do not exist for Ego-Exo4D": "not run on these clips: no image features for Ego-Exo4D",
    "not run on these clips (trained on Nymeria only; the paper has no reconstruction number on Ego-Exo4D either)": "not run on these clips",
    "not run on these clips (trained on Nymeria only)": "not run on these clips",
    "Earlier two-model chain trained on Nymeria (<code>head-v5</code>, <code>motion-v1</code>)": "Earlier chain, Nymeria (<code>head-v5</code> + <code>motion-v1</code>)",
    "UniEgoMotion retrained by us (<code>uem-mix-v1</code>)": "UniEgoMotion retrained (<code>uem-mix-v1</code>)",
    "UniEgoMotion retrained by us on Nymeria and Ego-Exo4D (<code>uem-mix-v1</code>)": "UniEgoMotion retrained (<code>uem-mix-v1</code>)",
    "<code>steerv2</code> (the training in use since 10 Dec)": "<code>steerv2</code>",
    "Earlier two-model chain trained on Ego-Exo4D only (<code>ee-v2</code>)": "Earlier chain, Ego-Exo4D (<code>ee-v2</code>)",
    "Earlier two-model chain, trained on these data (<code>ee-v2</code>)": "Earlier chain, Ego-Exo4D (<code>ee-v2</code>)",
    "Earlier two-model chain, trained on Ego-Exo4D (<code>ee-v2</code>)": "Earlier chain, Ego-Exo4D (<code>ee-v2</code>)",
    "The same with V-JEPA 2 image features (<code>ee-v3</code>)": "The same with V-JEPA 2 (<code>ee-v3</code>)",
    "EgoPriMo as printed in its paper (its own clips; MPJPE there is after one fit per sequence)": "EgoPriMo as printed (own clips, one fit per sequence)",
    "not reported in this window; over its own 8 s clips: MPJPE 0.456, PA-MPJPE 0.111 (second table)": "over its own 8 s clips: 0.456 / 0.111",
    "not reported in this window; over its own 8 s clips: MPJPE 0.477, PA-MPJPE 0.113 (second table)": "over its own 8 s clips: 0.477 / 0.113",
    "not run on these clips: trained on Nymeria; the image features they read do not exist for Ego-Exo4D": "not run on these clips: no image features for Ego-Exo4D",
    "UniEgoMotion with a sentence, trained by us on Nymeria (<code>uem-text-v1</code>)": "UniEgoMotion with a sentence (<code>uem-text-v1</code>)",
    "The same model, the sentence withheld": "… sentence withheld",
    "UniEgoMotion as released (never trained on Nymeria)": "UniEgoMotion as released",
    "<code>steerv1</code>, drawn as the planner draws": "<code>steerv1</code>, as the planner draws",
    "<code>steerv1</code>, drawn with 20 steps and full noise": "<code>steerv1</code>, full noise",
    "<code>steerv2</code>, drawn as the planner draws": "<code>steerv2</code>, as the planner draws",
    "<code>steerv2</code>, drawn with 20 steps and full noise": "<code>steerv2</code>, full noise",
    "<code>steerv1</code>'s model trained on these data, no text (<code>steer-ee-v1</code>), 20 steps and full noise": "<code>steerv1</code>'s model trained here (<code>steer-ee-v1</code>), full noise",
    "<code>steer-ee-v1</code>, drawn as the planner draws": "<code>steer-ee-v1</code>, as the planner draws",
    "The same model with DINOv3 image features (<code>steer-ee-dino3</code>), 20 steps and full noise": "… with DINOv3 (<code>steer-ee-dino3</code>), full noise",
    "<code>steer-ee-dino3</code>, drawn as the planner draws": "<code>steer-ee-dino3</code>, as the planner draws",
    "trained in the night of 16 Dec on Viper (80,000 steps); being written out and scored there": "trained tonight; being scored on Viper",
    "not run on these clips: trained with sentences, which these clips do not have (the paper has no EgoPriMo reconstruction number on Ego-Exo4D either)": "not run on these clips: they have no sentences",
    "not run on these clips: trained with sentences, which these clips do not have": "not run on these clips: they have no sentences",
    "<code>steerv1</code>, <code>steerv2</code>, our EgoPriMo, as trained on Nymeria": "<code>steerv1</code>, <code>steerv2</code>, our EgoPriMo (Nymeria)",
    "EgoPriMo as printed (the row above; its own 3,000 sequences)": "EgoPriMo as printed (own clips)",
    "EgoPriMo as printed (the row above; its own clips)": "EgoPriMo as printed (own clips)",
}
DROP_GROUPS = ("as first written",)  # groups kept in tables.md only
SUB = ('One table per task: every measure the UniEgoMotion paper and the EgoPriMo paper report, the rows they print, and ours in blue.')
FOLD = ('<span><h2>More rows</h2></span>'
        '<span>ours with both samplings, the baselines we scored ourselves, a body that does not move, the papers\' full tables</span>')


def short(fragment: str) -> str:
    out, in_table, has_source, dropping = [], False, False, False
    for line in fragment.split("\n"):
        if "<table" in line:
            in_table, has_source, dropping = True, False, False
            line = line.replace("<table>", '<table class="tight">')
        if in_table and "<tr" in line:
            if re.search(r'<tr><th colspan="\d+">', line):  # a group's heading
                dropping = any(word in line for word in DROP_GROUPS)
            if dropping:
                continue
            if any(f">{name}</td>" in line for name in DROP_ROWS):
                continue
            cells = re.findall(r"<t[hd][^>]*>.*?</t[hd]>", line)
            if cells and re.fullmatch(r"<th[^>]*>Source</th>", cells[-1]):
                has_source = True
            if has_source and cells:
                head = re.fullmatch(r'(<th colspan=")(\d+)(">.*</th>)', cells[0], re.S) if len(cells) == 1 else None
                if head:
                    cells = [f"{head.group(1)}{int(head.group(2)) - 1}{head.group(3)}"]
                else:
                    last = re.match(r'<td colspan="(\d+)"', cells[-1])
                    if last and int(last.group(1)) > 1:  # a note across the measures and the source: one column less
                        cells[-1] = cells[-1].replace(f'colspan="{last.group(1)}"', f'colspan="{int(last.group(1)) - 1}"', 1)
                    else:
                        cells = cells[:-1]
                line = re.match(r"\s*<tr[^>]*>", line).group(0) + "".join(cells) + "</tr>"
            for old, new in SHORT.items():
                line = line.replace(f">{old}</td>", f">{new}</td>")
        if "</table>" in line:
            in_table = False
        out.append(line)
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--page", type=Path, default=None)
    args = parser.parse_args()
    fragment = short((HERE / "tables_full.html").read_text())
    (HERE / "tables.html").write_text(fragment)
    if args.page:
        page = args.page.read_text()
        a = page.index('<section class="view" id="tables">')
        b = page.index("</section>", a) + len("</section>\n\n")
        import compact  # ours beside the baselines we scored ourselves: into the fold, above the papers' full layouts
        import three  # the three tables of the view: the papers' measures and rows, and ours

        columns = json.loads((HERE / "uem_columns.json").read_text())
        view = ('<section class="view" id="tables">\n  <div><h1>Tables</h1>\n    <p class="sub">' + SUB + "</p></div>\n\n" + three.to_html(columns).rstrip("\n")
                + '\n\n  <details class="panel fold">\n    <summary>' + FOLD + '</summary>\n    <div class="tray">\n' + compact.to_html(columns).rstrip("\n") + "\n\n"
                + fragment.rstrip("\n") + "\n    </div>\n  </details>\n</section>\n\n")
        page = page[:a] + view + page[b:]
        from night_panels import ee_panel, panels  # the panels of 17 Dec on the view "New"; a new one goes above the FID panel

        first, second = panels(columns)
        for mark, panel in (("<!--NIGHT17-->", first), ("<!--EE17-->", ee_panel(columns)), ("<!--FID16-->", second)):
            start = page.find(f'  <div class="panel">{mark}')
            if start < 0:
                start = page.index('  <div class="panel"><!--FID16-->')
                page = page[:start] + panel + "\n" + page[start:]
            else:
                end = page.index('\n  <div class="panel">', start + 10) + 1
                page = page[:start] + panel + "\n" + page[end:]
        args.page.write_text(page)
    print("rows:", fragment.count("<tr"), "| cells still waiting for TMR:", fragment.count(">TMR</td>"))


if __name__ == "__main__":
    main()
