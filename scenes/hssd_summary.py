"""All checked houses together: which are usable, and the houses held back for choosing models.

    python scenes/hssd_summary.py --data DATA/hssd --checks OUT        # writes scenes/hssd_houses.json

Usable: 3 goal objects or more, and 60 or more of the walks asked for (40 starts to every object) reach 0.5 m with a
0.25 m body. Tightly furnished houses stay in; what cannot be walked is left out walk by walk, not house by house.
"""
import argparse
import collections
import json
import random
from pathlib import Path

import hssd

BODY = "human 0.25"
HELD = 15


def usable(r):
    b = r["bodies"][BODY]
    why = []
    if sum(r["goals"].values()) < 3:
        why.append("few objects")
    if b["walks_0.5"] < 60:
        why.append("few walks")
    return why


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--checks", type=Path, required=True)
    a = ap.parse_args()
    all_houses = hssd.allowed(a.data)
    done = {h: json.loads((a.checks / f"{h}.json").read_text()) for h in all_houses if (a.checks / f"{h}.json").exists()}
    print(len(done), "of", len(all_houses), "checked; not checked:", [h for h in all_houses if h not in done])
    for body in next(iter(done.values()))["bodies"]:
        t = collections.Counter()
        for r in done.values():
            t.update({k: r["bodies"][body][k] for k in ("starts", "walks_0.5", "walks_1.0", "asked")})
        n = sum(len(r["bodies"][body]["never_reached_0.5"]) for r in done.values())
        print(f"{body}: starts {t['starts']}, within 0.5 m {t['walks_0.5'] / t['asked']:.1%}, 1 m {t['walks_1.0'] / t['asked']:.1%}"
              f" of {t['asked']}; objects never reached within 0.5 m: {n}")
    goals = collections.Counter()
    homes = collections.Counter()
    for r in done.values():
        goals.update(r["goals"])
        homes.update(k for k, v in r["goals"].items() if v)
    print("objects inside rooms:", dict(goals), "in how many houses:", dict(homes))
    why = {h: usable(done[h]) if h in done else ["does not load"] for h in all_houses}
    good = [h for h, w in why.items() if not w]
    print("usable:", len(good), "; not:", {h: w for h, w in why.items() if w})
    shares = sorted(r["bodies"][BODY]["walks_0.5"] / max(r["bodies"][BODY]["asked"], 1) for r in done.values())
    areas = sorted(r["bodies"][BODY]["area_m2"] for r in done.values())
    q = lambda v: [round(v[int(p * (len(v) - 1))], 2) for p in (0, 0.1, 0.5, 0.9, 1)]
    print("share of walks per house, lowest/10%/middle/90%/highest:", q(shares), "; walkable m2:", q(areas))
    same = collections.Counter(h.split("_")[0] for h in all_houses)
    alone = [h for h in good if same[h.split("_")[0]] == 1]     # houses sharing a first number may be one home
    held = sorted(random.Random(1).sample(alone, HELD)) if len(alone) > 2 * HELD else []
    (Path(__file__).parent / "hssd_houses.json").write_text(json.dumps(
        {"train": [h for h in good if h not in held], "held_back": held, "left_out": {h: w for h, w in why.items() if w}}, indent=1) + "\n")
    print("held back:", held)


if __name__ == "__main__":
    main()
