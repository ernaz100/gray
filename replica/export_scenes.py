"""Stage A (habitat env): what the closed loop needs of each Replica scene, so that it runs without Habitat.

    env-habitat/bin/python export_scenes.py        ->  data/replica_hab/<scene>.npz

On a 5 cm grid in the scan's own frame (z up), for the scene's main floor: walkable (Habitat's navigation mesh), blocked (scene geometry
between 0.3 and 1.5 m above the floor, the rule of gray/ground.py), the floor height, and the labelled objects (class, centre, size).
"""
import json, numpy as np, habitat_sim, magnum as mn
from pathlib import Path
from render_set import L, CELL, BAND, vertices  # noqa: F401  (render_set runs nothing on import when given no arguments)

(L / 'replica_hab').mkdir(exist_ok=True)
for scene in sorted(p.name for p in (L / 'replica').iterdir() if p.is_dir()):
    # Habitat's own configuration of Replica leaves the scan lying on its side here; this one names the up axis per scene
    (L / 'replica_hab' / f'{scene}.stage_config.json').write_text(json.dumps({
        "render_asset": f"../replica/{scene}/mesh.ply", "nav_asset": f"../replica/{scene}/habitat/mesh_semantic.navmesh",
        "semantic_asset": f"../replica/{scene}/habitat/mesh_semantic.ply", "semantic_descriptor_filename": f"../replica/{scene}/habitat/info_semantic.json",
        "up": [0, 0, 1], "front": [0, 1, 0], "origin": [0, 0, 0], "shader_type": "flat"}))
    cfg = habitat_sim.SimulatorConfiguration(); cfg.scene_id = str(L / 'replica_hab' / f'{scene}.stage_config.json'); cfg.create_renderer = False
    a = habitat_sim.agent.AgentConfiguration(); a.sensor_specifications = []
    sim = habitat_sim.Simulator(habitat_sim.Configuration(cfg, [a])); pf = sim.pathfinder; pf.seed(0)
    samples = np.array([pf.get_random_navigable_point() for _ in range(4000)])
    heights = np.round(samples[:, 1], 1); values, counts = np.unique(heights, return_counts=True); level = float(values[counts.argmax()])
    floor = float(np.median(samples[heights == level, 1]))
    points = vertices(scene)
    origin = points[:, :2].min(0) - 0.5; shape = np.ceil((points[:, :2].max(0) + 0.5 - origin) / CELL).astype(int)
    blocked = np.zeros((shape[1], shape[0]), dtype=bool)
    band = points[(points[:, 2] > floor + BAND[0]) & (points[:, 2] < floor + BAND[1])]
    cell = np.floor((band[:, :2] - origin) / CELL).astype(int); blocked[cell[:, 1], cell[:, 0]] = True
    walkable = np.zeros_like(blocked)
    for row in range(shape[1]):
        for col in range(shape[0]):
            x, y = origin + (np.array([col, row]) + 0.5) * CELL
            walkable[row, col] = pf.is_navigable(np.array([x, floor, -y], dtype=np.float32), 0.2)
    objects = [o for o in json.loads((L / 'replica' / scene / 'habitat' / 'info_semantic.json').read_text())['objects'] if 'oriented_bbox' in o]
    np.savez_compressed(L / 'replica_hab' / f'{scene}.npz', origin=origin, cell=CELL, floor=floor, walkable=walkable, blocked=blocked,
                        names=np.array([o['class_name'] for o in objects]), centres=np.array([o['oriented_bbox']['abb']['center'] for o in objects]),
                        sizes=np.array([o['oriented_bbox']['abb']['sizes'] for o in objects]),
                        turns=np.array([o['oriented_bbox']['orientation']['rotation'] for o in objects]))  # quaternion x, y, z, w: world = turn * (point in the box's frame)
    print(f"{scene:16s} floor {floor:6.2f}  walkable {walkable.sum() * CELL**2:5.1f} m2 (mesh says {pf.navigable_area:5.1f})  blocked cells {blocked.sum():6d}  walkable and blocked {int((walkable & blocked).sum()):4d}  objects {len(objects)}", flush=True)
    sim.close()
