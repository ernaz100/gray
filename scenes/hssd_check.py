"""Do HSSD training houses work for a human-size body, and what does HumanCLAW's camera see in them?

    ENV-HABITAT/python scenes/hssd_check.py --data DATA/hssd --house 102344280 --out OUT

One house per call. Writes OUT/<house>.json and pictures. Objects are HumanCLAW's six goal kinds. A walk counts as
possible for a body if the start can be stood on and a path ends within REACH of the object's box, seen from above.
Starts and objects are taken inside the annotated rooms only: gardens, terraces and garages lie behind closed doors.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import habitat_sim
import magnum as mn
import numpy as np

import hssd

KINDS = ("chair", "bed", "couch", "potted_plant", "toilet", "tv")
BODIES = {"robot 0.18": (0.18, 0.88), "human 0.25": (0.25, 1.75), "human 0.30": (0.30, 1.75)}
REACH = (0.5, 1.0)       # hips to the object's box, m
CAMERAS = {"humanclaw": (448, 90.0, -np.degrees(np.arctan2(0.4, 0.6))), "ours": (448, 80.0, 0.0)}
EYE = 1.6
OUTSIDE = ("outdoor", "porch", "terrace", "deck", "balcony", "garage", "yard", "garden", "patio", "driveway")


def simulator(data, house):
    b = habitat_sim.SimulatorConfiguration()
    b.scene_dataset_config_file = str(data / "hssd-hab.scene_dataset_config.json")
    b.scene_id = house
    b.enable_physics = False    # our build has no Bullet; the furniture is loaded all the same
    b.random_seed = 0
    sensors = []
    for name, (px, fov, tilt) in CAMERAS.items():
        s = habitat_sim.CameraSensorSpec()
        s.uuid, s.sensor_type, s.resolution, s.hfov = name, habitat_sim.SensorType.COLOR, [px, px], fov
        s.position, s.orientation = mn.Vector3(0, EYE, 0), mn.Vector3(np.radians(tilt), 0, 0)
        sensors.append(s)
    return habitat_sim.Simulator(habitat_sim.Configuration(b, [habitat_sim.AgentConfiguration(sensor_specifications=sensors)]))


def goals(sim, kinds):
    """The goal objects: (kind, box in the world as low and high corner)."""
    out = []
    for o in sim.get_rigid_object_manager().get_objects_by_handle_substring("").values():
        key = Path(o.creation_attributes.handle).name.split(".")[0]
        if kinds.get(key) in KINDS:
            box = habitat_sim.geo.get_transformed_bb(o.root_scene_node.cumulative_bb, o.transformation)
            out.append((kinds[key], np.array(box.min), np.array(box.max)))
    return out


def walkable(sim, radius, height, furniture=True):
    s = habitat_sim.NavMeshSettings()
    s.set_defaults()
    s.agent_radius, s.agent_height, s.agent_max_climb, s.cell_size = radius, height, 0.2, 0.05
    s.include_static_objects = furniture
    f = habitat_sim.PathFinder()
    assert sim.recompute_navmesh(f, s) and f.is_loaded
    return f


def rooms(data, house):
    marks = json.loads((data / f"semantics/scenes/{house}.semantic_config.json").read_text())["region_annotations"]
    return [m for m in marks if not any(w in m["label"].lower() for w in OUTSIDE)]


def inside(marks, p):
    """The room a point lies in, or None."""
    for i, m in enumerate(marks):
        if not m["min_bounds"][1] - 0.3 <= p[1] <= m["max_bounds"][1]:
            continue
        q = np.array(m["poly_loop"])[:, [0, 2]]
        a, b = q, np.roll(q, -1, 0)
        cross = (a[:, 1] > p[2]) != (b[:, 1] > p[2])
        with np.errstate(divide="ignore", invalid="ignore"):
            x = a[:, 0] + (p[2] - a[:, 1]) / (b[:, 1] - a[:, 1]) * (b[:, 0] - a[:, 0])
        if (cross & (p[0] < x)).sum() % 2:
            return i
    return None


def ends(finder, low, high, reach):
    """Places on the map within `reach` of the box and on its storey."""
    n = 24
    edge = np.concatenate([np.stack([np.linspace(low[0], high[0], n), np.full(n, z)], 1) for z in (low[2], high[2])]
                          + [np.stack([np.full(n, x), np.linspace(low[2], high[2], n)], 1) for x in (low[0], high[0])])
    out = []
    for x, z in edge:
        for up in (low[1], low[1] - 1.0):      # a picture or a plant can stand on furniture
            p = np.array(finder.snap_point(np.array([x, up, z], np.float32)))
            if np.isfinite(p).all() and -0.3 < low[1] - p[1] < 1.8:
                gap = np.maximum(np.maximum(low[[0, 2]] - p[[0, 2]], p[[0, 2]] - high[[0, 2]]), 0)
                if np.linalg.norm(gap) <= reach:
                    out.append(p)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--house", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--starts", type=int, default=40)
    a = ap.parse_args()
    hssd.check(a.data, a.house)
    a.out.mkdir(parents=True, exist_ok=True)
    kinds = {r["id"]: r["main_category"] for r in csv.DictReader(open(a.data / "semantics/objects.csv"))}
    began = time.time()
    sim = simulator(a.data, a.house)
    result = {"house": a.house, "loads_s": round(time.time() - began, 1),
              "objects": len(sim.get_rigid_object_manager().get_object_handles())}
    marks = rooms(a.data, a.house)
    things = goals(sim, kinds)
    result["goals_everywhere"] = len(things)
    things = [t for t in things if inside(marks, (t[1] + t[2]) / 2) is not None]
    result["goals"] = {k: sum(t[0] == k for t in things) for k in KINDS}

    finders = {name: walkable(sim, *body) for name, body in BODIES.items()}
    small = finders["robot 0.18"]
    small.seed(0)
    starts = []
    for _ in range(20000):
        p = np.array(small.get_random_navigable_point())
        if len(starts) < a.starts and inside(marks, p) is not None:
            starts.append(p)
    assert len(starts) == a.starts
    result["bodies"] = {}
    for name, f in finders.items():
        areas = [f.island_area(i) for i in range(f.num_islands)]
        row = {"area_m2": round(f.navigable_area, 1), "largest_part": round(max(areas) / sum(areas), 3)}
        stand = [np.array(f.snap_point(s)) for s in starts]
        good = [np.isfinite(q).all() and np.linalg.norm(q - s) < 0.25 for q, s in zip(stand, starts)]
        row["starts"] = int(sum(good))
        for reach in REACH:
            count, lengths, lost = 0, [], []
            for kind, low, high in things:
                to, before = ends(f, low, high, reach), count
                if not to:
                    lost.append(kind)
                    continue
                for q, ok in zip(stand, good):
                    if ok:
                        path = habitat_sim.MultiGoalShortestPath()
                        path.requested_start, path.requested_ends = q, to
                        if f.find_path(path):
                            count += 1
                            lengths.append(path.geodesic_distance)
                if count == before:
                    lost.append(kind)
            row[f"never_reached_{reach}"] = lost
            row[f"walks_{reach}"] = count
            row[f"length_{reach}"] = round(float(np.median(lengths)), 1) if lengths else None
        row["asked"] = len(starts) * len(things)
        result["bodies"][name] = row

    f = finders["human 0.25"]
    result["area_without_furniture_m2"] = round(walkable(sim, *BODIES["human 0.25"], furniture=False).navigable_area, 1)
    f.seed(1)
    floors = np.array([f.get_random_navigable_point()[1] for _ in range(2000)])
    level = np.round(floors / 0.5) * 0.5
    result["share_at_height"] = {str(h): round(float((level == h).mean()), 2) for h in np.unique(level) if (level == h).mean() > 0.01}
    main_floor = float(np.median(floors))
    plan = {n: g.get_topdown_view(0.05, main_floor) for n, g in finders.items()}
    np.savez(a.out / f"{a.house}-plan.npz", low=np.array(f.get_bounds()[0]), floor=main_floor,
             kinds=[t[0] for t in things], boxes=np.array([[t[1], t[2]] for t in things]),
             **{n.replace(" ", "_"): v for n, v in plan.items()})
    f.seed(1)
    agent, rng, taken, shots = sim.get_agent(0), np.random.default_rng(0), 0.0, []
    for i in range(200):
        s = habitat_sim.AgentState()
        s.position = np.array(f.get_random_navigable_point())
        turn = rng.uniform(0, 2 * np.pi)
        s.rotation = habitat_sim.utils.common.quat_from_angle_axis(turn, np.array([0, 1.0, 0]))
        agent.set_state(s)
        t = time.time()
        seen = sim.get_sensor_observations()
        taken += time.time() - t
        if i % 25 == 0:
            shots.append(np.concatenate([seen[c][..., :3] for c in CAMERAS], 0))
    result["pictures_per_s"] = round(200 * len(CAMERAS) / taken)
    np.save(a.out / f"{a.house}.npy", np.concatenate(shots, 1))
    (a.out / f"{a.house}.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
