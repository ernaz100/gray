"""HSSD training houses: which may be loaded, and fetching them.

    python scenes/hssd.py --out DATA/hssd --count 6        # six at random (always the same six)

HumanCLAW, the final benchmark, is 41 of HSSD's 43 validation houses. A house may therefore only be loaded if it is on
the official training list (scene_splits.yaml) and is not DOUBTFUL; `allowed` is the one place that decides it.
HSSD is CC BY-NC 4.0 (huggingface.co/datasets/hssd/hssd-hab).
"""
import argparse
import json
import random
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SITE = "https://huggingface.co/datasets/hssd/hssd-hab/resolve/main/"
DOUBTFUL = {"105515211_173104179"}  # shares its first number with a benchmark house


def allowed(root):
    """The houses that may be trained on: (ids)."""
    lists, name = {}, None
    for line in (Path(root) / "scene_splits.yaml").read_text().splitlines():
        if re.match(r"^\w+:", line):
            name = line.split(":")[0]
            lists[name] = []
        elif line.strip().startswith("-"):
            lists[name].append(line.strip()[1:].strip().strip("'\""))
    train, val = set(lists["train"]), set(lists["val"])
    assert len(train) == 125 and len(val) == 43 and not train & val, (len(train), len(val))
    return sorted(train - DOUBTFUL)


def check(root, house):
    if house not in allowed(root):
        raise ValueError(f"{house} is not an allowed training house (HumanCLAW is HSSD's validation split)")


def fetch(root, name):
    to = Path(root) / name
    if not to.exists():
        to.parent.mkdir(parents=True, exist_ok=True)
        part = to.with_name(to.name + ".part")
        for again in range(6):
            try:
                with urllib.request.urlopen(SITE + name, timeout=60) as r:
                    part.write_bytes(r.read())
                break
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if getattr(e, "code", None) == 404 or again == 5:
                    raise
                time.sleep(5 * 2 ** again)      # the site asks for patience when many files are fetched
        part.rename(to)
    return to


def objects_of(root, house):
    scene = json.loads((Path(root) / f"scenes/{house}.scene_instance.json").read_text())
    return sorted({Path(o["template_name"]).name for o in scene["object_instances"]})


def get(root, houses):
    for h in houses:
        check(root, h)
    names = [f"{a}/{h}{b}" for h in houses for a, b in
             (("scenes", ".scene_instance.json"), ("stages", ".glb"), ("stages", ".stage_config.json"),
              ("semantics/scenes", ".semantic_config.json"))]
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(lambda n: fetch(root, n), names))
        ids = sorted({o for h in houses for o in objects_of(root, h)})
        missing = []

        def one(o):
            folder = ("objects/decomposed/" + o.split("_part_")[0] if "_part_" in o else
                      f"objects/{o[0]}" if len(o) == 40 else "objects/openings")
            try:
                text = fetch(root, f"{folder}/{o}.object_config.json").read_text()
                for key in ("render_asset", "collision_asset"):
                    asset = json.loads(text).get(key)
                    if asset:
                        fetch(root, f"{folder}/{asset}")
            except urllib.error.HTTPError as e:
                missing.append((o, e.code))
        list(pool.map(one, ids))
    return ids, missing


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--count", type=int, default=6)
    a = ap.parse_args()
    for n in ("scene_splits.yaml", "hssd-hab.scene_dataset_config.json", "semantics/hssd-hab_semantic_lexicon.json",
              "semantics/objects.csv", "README.md"):
        fetch(a.out, n)
    houses = random.Random(0).sample(allowed(a.out), a.count)
    ids, missing = get(a.out, houses)
    size = sum(f.stat().st_size for f in Path(a.out).rglob("*") if f.is_file()) / 1e9
    print(len(allowed(a.out)), "allowed; fetched", houses, f"{len(ids)} object models, {size:.2f} GB; missing:", missing[:5], len(missing))
    if any(code != 404 for _, code in missing):
        raise SystemExit("not everything arrived (the site limits requests): run it again")
