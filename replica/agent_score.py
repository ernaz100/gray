"""Walks whose sentence was chosen along the way (walk.py --sentences ...), scored as the sentence tests were (torch env, CPU).

    env/bin/python agent_score.py --out runs/agent [--base runs/blind/steer_every15_seen30.npz] [<label>=<walk file> ...]

Without files: every walk file in --out (steer*.npz and the like, not the records). Each is scored with prompt_score.measures
on the 216 starts of runs/blind, and so is the base (steerv1 with the one sentence "C walks towards the X." throughout):

    arrives           the pelvis comes within 1 m of the object the task names, at any time
    arrives, no wall  the same with no wall between the pelvis and the object (scene.Scene.beside); without this an object in the next room counts
    still there       and is within 1 m at the end
    into something    walk_score.py's rule (the pelvis in a blocked cell for 0.3 s while moving)

for all starts, for those with the object behind the walker at the start (bearing over 90 degrees) and for the others.
A walk longer than 8 s is also scored on its first 8 s, to be held against the stored walks. With the walk's choices
(<file>_said.json): how often each sentence was said. Writes <out>/agent.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from prompt_score import RATE, measures, summary
from paths import WORK


def cut(data, seconds: int) -> dict:
    """The first ``seconds`` of a walk file's arrays (joints are 30 per second, the track 15 and one more)."""
    return {"joints": data["joints"][:, : 2 * RATE * seconds], "track": data["track"][:, : RATE * seconds + 1]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("walks", nargs="*", help="<label>=<walk file>")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base", type=Path, default=WORK / "runs/blind/steer_every15_seen30.npz")
    args = parser.parse_args()
    starts = np.load(args.base.parent / "starts.npz")
    behind = starts["bearing"] > 90
    files = {"fixed: walks towards (the base)": args.base}
    if args.walks:
        files |= {item.split("=", 1)[0]: Path(item.split("=", 1)[1]) for item in args.walks}
    else:
        files |= {p.stem: p for p in sorted(args.out.glob("*.npz")) if p.name != "starts.npz" and not p.stem.endswith(("_record", "_plans", "_views", "_boxes"))}
    scenes, depths, result = {}, {}, {}
    parts = (("all", np.ones(len(behind), bool)), ("behind", behind), ("ahead", ~behind))
    print(f"{'walk':<52}{'s':>4} | {'arrives':^20} | {'still there':^20} | {'into something':^20} | {'arrives, no wall':^20} | turns round in 3 s")
    print(f"{'':<56} | " + " | ".join(f"{'all':>6} {'behind':>6} {'ahead':>6}" for _ in range(4)) + " | (object behind)")
    for label, file in files.items():
        data = np.load(file)
        seconds = (data["track"].shape[1] - 1) // RATE
        row = {"file": str(file), "seconds": seconds}
        for span in sorted({seconds, min(seconds, 8)}, reverse=True):
            m = measures(data if span == seconds else cut(data, span), starts, scenes, depths)
            row[f"{span}s"] = {name: summary(m, keep) for name, keep in parts}
            r = row[f"{span}s"]
            cells = lambda key: " ".join(f"{r[n][key]:>6}" for n, _ in parts)  # noqa: E731
            print(f"{label:<52}{span:>4} | {cells('within_1m')} | {cells('stays_within_1m')} | {cells('into_something')} | {cells('beside')} | {r['behind']['turns_round_3s']:>6}")
        said = file.with_name(file.stem + "_said.json")
        if said.is_file():
            choices = json.loads(said.read_text())
            kinds = sorted({c["kind"] for walk in choices.values() for c in walk})
            row["said"] = {name: {kind: int(sum(c["kind"] == kind for start, walk in choices.items() if keep[int(start)] for c in walk)) for kind in kinds} for name, keep in parts}
            row["first_said"] = {name: {kind: int(sum(walk[0]["kind"] == kind for start, walk in choices.items() if keep[int(start)])) for kind in kinds} for name, keep in parts}
            row["walks_told_to_stop"] = {name: int(sum(any(c["kind"] == "stop" for c in walk) for start, walk in choices.items() if keep[int(start)])) for name, keep in parts}
            print(f"{'':<8}said, all choices: {row['said']['all']}; first choice with the object behind: {row['first_said']['behind']}; walks told to stop: {row['walks_told_to_stop']['all']}")
        result[label] = row
    (args.out / "agent.json").write_text(json.dumps(result, indent=1))
    print(f"wrote {args.out / 'agent.json'}")


if __name__ == "__main__":
    main()
