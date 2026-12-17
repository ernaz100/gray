"""The two panels of 17 Dec on the page's view "New", built from uem_columns.json: joint error in the three tasks on held-out
Nymeria (ours, our EgoPriMo reimplementation, UniEgoMotion with and without text), and the FID of the same rows.
for_page.py --page puts them into the page (markers <!--NIGHT17--> and <!--FID16-->)."""
import re

P = "nym3663/"
OURS = "steerv1, person's shape, planner"
FULL = "steerv1, person's shape, 20 steps full noise"
V2 = "steerv2-expect80, person's shape, planner"
V2FULL = "steerv2-expect80, person's shape, 20 steps full noise"
PRIMO = "EgoPriMo reimplementation, person's shape"
TEXT, NOTEXT, MIX, RELEASED, STILL = "uem-text-v1", "uem-text-v1-notext", "uem-mix-v1", "uem-released", "hold the starting pose"
CODEC = "recorded through our decoder, person's shape"


def bar(label: str, small: str, value, top: float, digits: int = 1, ref: bool = False) -> str:
    if value is None:
        return f'<div class="row"><span class="lab">{label}<small>{small}</small></span><span class="trk"></span><span class="val">being computed</span></div>'
    shown = f"{value:.{digits}f}"
    plain = re.sub(r"<[^>]+>", "", label)
    return (f'<div class="row" title="{plain}: {shown}"><span class="lab">{label}<small>{small}</small></span><span class="trk"><span class="fill{" ref" if ref else ""}" '
            f'style="width:{min(100.0, 100 * value / top):.1f}%"></span></span><span class="val">{shown}</span></div>')


def say(value, digits: int = 1) -> str:
    return "…" if value is None else f"{value:.{digits}f}"


def panels(C: dict) -> tuple[str, str]:
    def get(key, task, name, scale=100.0):
        r = (C.get(P + key) or {}).get(task) or {}
        return None if r.get(name) is None else scale * r[name]

    def fid(key, task="recon"):
        return get(key, task, "fid", 1.0)

    def three(key):
        return " / ".join(say(fid(key, task), 3) for task in ("recon", "fore", "gen"))

    rows = []
    for task, title, paper in (("recon", "Reconstruction: head path given, the whole clip", "the paper: 17.6 on its own clips, after one fit per sequence"),
                               ("fore", "Forecasting: the first 2 s given, error over 2 to 4 s", f"the paper scores 6 s: 45.6; ours over those: {say(get(PRIMO, 'fore', 'mpjpe_rest'))}"),
                               ("gen", "Generation: the first frame given, error over 0 to 2 s", f"the paper scores the whole clip: 47.7; ours there: {say(get(PRIMO, 'gen', 'mpjpe_clip'))}")):
        rows.append(f'<div class="gh">{title}</div>')
        rows.append(bar("<code>steerv1</code>", f"as the planner draws; with full noise {say(get(FULL, task, 'mpjpe'))}", get(OURS, task, "mpjpe"), 60))
        rows.append(bar("Our EgoPriMo reimplementation", paper, get(PRIMO, task, "mpjpe"), 60))
        rows.append(bar("UniEgoMotion given the sentence", f"trained by us on Nymeria; the sentence withheld: {say(get(NOTEXT, task, 'mpjpe'))}", get(TEXT, task, "mpjpe"), 60, ref=True))
        rows.append(bar("UniEgoMotion, no text", f"retrained by us on Nymeria and Ego-Exo4D; as released: {say(get(RELEASED, task, 'mpjpe'))}", get(MIX, task, "mpjpe"), 60, ref=True))
        if task != "recon":
            rows.append(bar("A body that holds its starting pose", "the recorded pose, which no model is given", get(STILL, task, "mpjpe"), 60, ref=True))
    behind = {task: (get(TEXT, task, "mpjpe") or 0) - (get(OURS, task, "mpjpe") or 0) for task in ("recon", "fore", "gen")}
    joined = "\n      ".join(rows)
    first = f"""  <div class="panel"><!--NIGHT17-->
    <header><h2>Given the same sentence ours is {behind["fore"]:.0f} and {behind["gen"]:.0f} cm ahead of UniEgoMotion in forecasting and generation, though no better than not moving; UniEgoMotion's FID is lower, {say(fid(TEXT), 2)} for our {say(fid(FULL), 2)}</h2><span>joint error, cm, lower is better · 3,663 held-out Nymeria clips · one sample per clip · every column under <a href="#tables">Tables</a></span></header>
    <div class="bars" role="img" aria-label="Joint error in the three tasks of the UniEgoMotion paper on held-out Nymeria: ours, our EgoPriMo reimplementation, and UniEgoMotion with and without text">
      {joined}
    </div>
  <dl class="facts" style="margin:0;border-top:1px solid var(--line)">
    <div><dt>What the sentence is worth</dt><dd><b>{say(get(NOTEXT, "gen", "mpjpe"))} → {say(get(TEXT, "gen", "mpjpe"))} cm</b>UniEgoMotion's generation over 2 s, the same model with the sentence withheld and given</dd></div>
    <div><dt>FID, the three tasks</dt><dd><b>{three(TEXT)}</b>UniEgoMotion with the sentence; <code>steerv1</code> with full noise {three(FULL)}; our decoder alone costs 0.058</dd></div>
    <div><dt>Not moving</dt><dd><b>{say(get(STILL, "gen", "mpjpe"))} cm</b>generation over 2 s for a body that holds the recorded starting pose: below every model. Over 8 s: {say(get(STILL, "gen", "mpjpe_clip"))}, ours {say(get(OURS, "gen", "mpjpe_clip"))}</dd></div>
    <div><dt>After a fit per frame</dt><dd><b>{say(get(OURS, "recon", "mpjpe_pa"))} / {say(get(TEXT, "recon", "mpjpe_pa"))} cm</b>reconstruction, ours / UniEgoMotion with the sentence; our EgoPriMo {say(get(PRIMO, "recon", "mpjpe_pa"))}, the paper's 7.5</dd></div>
  </dl>
    <details class="more foot"><summary>Details</summary><div class="in"><span>The night of 16 Dec. Our rows were written again with the recorded person's body shape, as UniEgoMotion's code writes its own (before: the average shape), each steer model once as the planner draws it (4 steps, reduced starting noise) and once with 20 steps and full noise, all three tasks over 8 s. UniEgoMotion with a sentence (<code>uem-text-v1</code>) is its released code with a text input added by us, trained on Nymeria for 785,400 steps; it is given the sentence under way at the clip's first frame, <code>steerv1</code> the one begun last before the clip. The released model ran on our Nymeria clips with its own statistics. The released model ({say(get(RELEASED, "recon", "mpjpe"))} cm in reconstruction here, 10.0 on its own Ego-Exo4D clips) was never trained on Nymeria. EgoPriMo's numbers are from its paper (its own clips, which are not published); ours is a reimplementation. Foot slide, foot contact, similarity and the EgoPriMo paper's own measures are in the tables. Joint error rewards not moving: the last row of forecasting and of generation is a body that holds the recorded pose it starts from, which no model is given.</span></div>
      </details>
  </div>
"""
    was = lambda key: say(fid(key), 3)  # noqa: E731  (the rows as first written, with the average shape)
    bars = ['<div class="gh">No model</div>',
            bar("Two halves of the recorded clips", "what this many clips give by chance", 0.010, 0.25, 3, True),
            bar("Recorded bodies through our decoder", "the floor of every row of ours; 0.094 with the average shape", fid(CODEC) or 0.058, 0.25, 3, True),
            '<div class="gh">Our models, written with the person\'s shape</div>',
            bar("Our EgoPriMo reimplementation", f"50 steps; before, with the average shape: {was('EgoPriMo reimplementation (pinhole)')}", fid(PRIMO), 0.25, 3),
            bar("<code>steerv1</code>, 20 steps, full noise", f"joint error {say(get(FULL, 'recon', 'mpjpe'))} cm", fid(FULL), 0.25, 3),
            bar("<code>steerv2</code>, 20 steps, full noise", f"joint error {say(get(V2FULL, 'recon', 'mpjpe'))} cm", fid(V2FULL), 0.25, 3),
            bar("<code>steerv2</code>, as the planner draws", f"4 steps, reduced noise; before: {was('steerv2-expect80 chained')}", fid(V2), 0.25, 3),
            bar("<code>steerv1</code>, as the planner draws", f"joint error {say(get(OURS, 'recon', 'mpjpe'))} cm; before: {was('steerv1 chained')}", fid(OURS), 0.25, 3),
            '<div class="gh">UniEgoMotion on the same clips</div>',
            bar("Retrained by us, no text", "Nymeria and Ego-Exo4D", fid(MIX), 0.25, 3, True),
            bar("Given the sentence", "trained by us on Nymeria", fid(TEXT), 0.25, 3, True),
            bar("As released", "never trained on Nymeria", fid(RELEASED), 0.25, 3, True),
            '<div class="gh">Printed in the papers, on their own clips</div>',
            bar("UniEgoMotion, reconstruction", "Ego-Exo4D; scored here: 0.028", 0.027, 0.25, 3, True),
            bar("EgoPriMo, forecasting", "Nymeria; it prints no reconstruction FID", 0.029, 0.25, 3, True)]
    joined = "\n      ".join(bars)
    second = f"""  <div class="panel"><!--FID16-->
    <header><h2>Written like UniEgoMotion's own files and drawn with full noise, our FID is {say(fid(PRIMO), 3)} to {say(fid(V2FULL), 3)}; our decoder alone costs 0.058, and UniEgoMotion trained on Nymeria scores {say(fid(TEXT), 3)}</h2><span>FID against the recorded clips, lower is better · 3,663 held-out Nymeria clips, reconstruction · nothing trained</span></header>
    <div class="bars" role="img" aria-label="FID against the recorded clips: recorded bodies without a model, our models, UniEgoMotion on the same clips, and the papers' printed values">
      {joined}
    </div>
  <dl class="facts" style="margin:0;border-top:1px solid var(--line)">
    <div><dt>Body shape</dt><dd><b>{was("steerv1 chained")} → {say(fid(OURS), 3)}</b><code>steerv1</code> as the planner draws: the average shape → the person's. The decoder alone: 0.094 → 0.058</dd></div>
    <div><dt>Full noise</dt><dd><b>{say(fid(OURS), 3)} → {say(fid(FULL), 3)}</b><code>steerv1</code>; joint error {say(get(OURS, "recon", "mpjpe"))} → {say(get(FULL, "recon", "mpjpe"))} cm</dd></div>
    <div><dt>All three tasks, full noise</dt><dd><b>{three(FULL)}</b><code>steerv1</code>, reconstruction / forecasting / generation; as the planner draws {three(OURS)}</dd></div>
    <div><dt>Our EgoPriMo</dt><dd><b>{three(PRIMO)}</b>the paper prints 0.029 (forecasting) and 0.032 (generation) on its own clips</dd></div>
  </dl>
    <details class="more foot"><summary>Details</summary><div class="in"><span>FID is the distance between the predicted and the recorded clips of the same held-out set, in the feature space of a text-and-motion model (TMR); the scoring reproduces the UniEgoMotion paper's values for its released model. Every body of ours is 36 numbers per frame, decoded by one frozen motion autoencoder. The recorded bodies sent through exactly that path, without any model, score 0.058 when written with the recorded person's shape, as UniEgoMotion's code writes its predictions, and 0.094 with the average shape, which all our rows had until 16 Dec. Smoothing the joints changes nothing, so it is not jitter. As the planner draws (4 steps, reduced starting noise) the limbs move 28 % less than recorded, which gives the lowest joint error and a high FID; with 20 steps and full noise they move as much as recorded. So the FID was not a matter of training data: it is the decoder (0.058, which only another body representation or a retrained autoencoder removes), the shape (repaired) and the sampling (a choice per use). UniEgoMotion's FID on these clips in forecasting / generation: retrained {say(fid(MIX, "fore"), 3)} / {say(fid(MIX, "gen"), 3)}, given the sentence {say(fid(TEXT, "fore"), 3)} / {say(fid(TEXT, "gen"), 3)}, as released {say(fid(RELEASED, "fore"), 3)} / {say(fid(RELEASED, "gen"), 3)}.</span></div>
      </details>
  </div>
"""
    return first, second


def ee_panel(C: dict) -> str:
    """steerv1's network trained on Ego-Exo4D, on the UniEgoMotion paper's own clips, beside the paper's printed row."""
    def get(key, task, name, scale=100.0):
        r = (C.get("ee4d/" + key) or {}).get(task) or {}
        return None if r.get(name) is None else scale * r[name]

    def three(key, name="fid", digits=3):
        return " / ".join(say(get(key, task, name, 1.0), digits) for task in ("recon", "fore", "gen"))

    printed = {"recon": 10.0, "fore": 20.6, "gen": 22.6}
    rows = []
    for task, title in (("recon", "Reconstruction: head path given, the whole clip"), ("fore", "Forecasting: the first 2 s given, error over 2 to 4 s"),
                        ("gen", "Generation: the first frame given, error over 0 to 2 s")):
        rows.append(f'<div class="gh">{title}</div>')
        rows.append(bar("<code>steerv1</code>'s model trained on Ego-Exo4D", f"as the planner draws; with full noise {say(get('steer-ee-v1', task, 'mpjpe'))}", get("steer-ee-v1 planner", task, "mpjpe"), 30))
        rows.append(bar("UniEgoMotion, as its paper prints", f"the released model scored here: {say(get('UniEgoMotion released', task, 'mpjpe'))}", printed[task], 30, ref=True))
        rows.append(bar("Our earlier two-model chain", "<code>ee-v3</code>, trained on the same data", get("ee-v3", task, "mpjpe"), 30, ref=True))
        if task == "recon":
            rows.append(bar("EgoForce, as its paper prints", "online; given both wrists as well; whole sequences. Offline: 4.2", 7.3, 30, ref=True))
        else:
            rows.append(bar("A body that holds its starting pose", "the recorded pose, which no model is given", get("hold the starting pose", task, "mpjpe"), 30, ref=True))
    joined = "\n      ".join(rows)
    ours = lambda task, name="mpjpe": say(get("steer-ee-v1 planner", task, name))  # noqa: E731
    return f"""  <div class="panel"><!--EE17-->
    <header><h2>Trained on Ego-Exo4D, our model reconstructs at {ours("recon")} cm on UniEgoMotion's own clips, where its paper prints 10.0; in forecasting and generation it is ahead too, and a body that does not move is ahead of both</h2><span>joint error, cm, lower is better · the UniEgoMotion paper's 4,405 validation clips, its own scorer · no text · one sample per clip</span></header>
    <div class="bars" role="img" aria-label="Joint error on the UniEgoMotion paper's own validation clips: steerv1's model trained on Ego-Exo4D, UniEgoMotion as printed, our earlier chain, EgoForce as printed">
      {joined}
    </div>
  <dl class="facts" style="margin:0;border-top:1px solid var(--line)">
    <div><dt>After a fit per frame</dt><dd><b>{ours("recon", "mpjpe_pa")} / 5.3 cm</b>reconstruction, ours / UniEgoMotion as printed; head {ours("recon", "head_trans")} / 5.8 cm</dd></div>
    <div><dt>Where it is behind</dt><dd><b>{say(get("steer-ee-v1 planner", "recon", "slide", 1.0), 2)} / 3.62</b>foot slide in reconstruction, ours / UniEgoMotion; distance from the floor {ours("recon", "contact")} / 2.7 cm</dd></div>
    <div><dt>FID, the three tasks</dt><dd><b>{three("steer-ee-v1")}</b>ours with full noise; UniEgoMotion prints 0.027 / 0.047 / 0.043. As the planner draws: {three("steer-ee-v1 planner")}</dd></div>
    <div><dt>Not moving</dt><dd><b>{say(get("hold the starting pose", "gen", "mpjpe"))} cm</b>generation over 2 s for a body that holds the recorded starting pose; UniEgoMotion 22.6, ours {ours("gen")}. Its FID there: {say(get("hold the starting pose", "gen", "fid", 1.0), 3)}</dd></div>
  </dl>
    <details class="more foot"><summary>Details</summary><div class="in"><span>Item 9 of the list (EgoForce) and the tables' empty rows. <code>steerv1</code>'s network with one window of 8 s, trained in the night of 16 Dec on UniEgoMotion's training data (EE4D-Motion) for 80,000 steps, two hours on Viper; no text, since the data has none; per frame it reads UniEgoMotion's own DINOv2 token. Written out through our body decoder with the recorded person's shape and flat hands, scored by UniEgoMotion's script on its 4,405 validation clips. Reduced noise helps the joint error here as on Nymeria: with 20 steps and full noise it is level in reconstruction and still ahead in the other two tasks. Joint error rewards not moving, and in this data people mostly stay in place: a body that holds the recorded starting pose (the last row of forecasting and generation) beats UniEgoMotion and ours on the paper's own columns, similarity included ({say(get("hold the starting pose", "gen", "semantic", 1.0), 3)} in generation for the paper's 0.817); only FID tells it apart ({say(get("hold the starting pose", "gen", "fid", 1.0), 3)}). So the lead in forecasting and generation says little; the reconstruction number is the one that counts. With the DINOv3 features of the pinhole view that <code>steerv1</code> reads on Nymeria it is no better: {say(get("steer-ee-dino3 planner", "recon", "mpjpe"))} cm in reconstruction. EgoForce is given the wrists, which ours is not, runs causally and is scored over whole sequences; its own table has UniEgoMotion at 9.1 cm. So the row is an anchor, not a ranking. Assumed without the owner's answer: no wrists, no text, UniEgoMotion's protocol.</span></div>
      </details>
  </div>
"""
