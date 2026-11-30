"""Stage 1 (habitat env): views of Replica from real Nymeria head poses, with the true blocked distance along 16 directions.

    env-habitat/bin/python render_set.py <per scene> <out.npz>

Camera: the pinhole of gray/pinhole.py (79.6 degrees, rendered 896 x 896, averaged to 224). Pose: height, pitch and roll of a
held-out Nymeria moment at now (real_poses.npy), put at a random walkable point with a random heading.
Truth: as gray/ground.py "blocked": the first 5 cm cell along the direction that holds scene geometry between 0.3 and 1.5 m
above the floor, up to 5 m (16 directions, the first is the camera's horizontal view direction).
"""
import sys, math, numpy as np, habitat_sim, magnum as mn, quaternion
from pathlib import Path
from paths import DATA as L, WORK
CELL, BAND, RAYS, FAR, STEP, CLEAR = 0.05, (0.3, 1.5), 16, 5.0, 0.05, 0.3
per, target = (int(sys.argv[1]), sys.argv[2]) if __name__ == "__main__" else (0, "")
poses = np.load(WORK / 'real_poses.npy'); rng = np.random.default_rng(0)
TO_Z_UP = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)  # (X, Y up, Z) -> (X, -Z, Y)

def vertices(scene):
    with open(L / 'replica' / scene / 'mesh.ply', 'rb') as f:
        count = 0
        while True:
            line = f.readline().decode().strip()
            if line.startswith('element vertex'): count = int(line.split()[-1])
            if line == 'end_header': break
        data = np.fromfile(f, dtype=np.dtype([('p', '<f4', 3), ('n', '<f4', 3), ('c', 'u1', 3)]), count=count)
    return data['p'].astype(np.float64)

def blocked_map(points, floor):
    band = points[(points[:, 2] > floor + BAND[0]) & (points[:, 2] < floor + BAND[1])]
    origin = points[:, :2].min(0) - 0.5
    shape = np.ceil((points[:, :2].max(0) + 0.5 - origin) / CELL).astype(int)
    grid = np.zeros((shape[1], shape[0]), dtype=bool)
    cell = np.floor((band[:, :2] - origin) / CELL).astype(int)
    grid[cell[:, 1], cell[:, 0]] = True
    return origin, grid

def distances(origin, grid, position, ahead):
    angle = ahead + np.arange(RAYS) * 2 * math.pi / RAYS
    reach = np.arange(STEP, FAR + STEP / 2, STEP)
    points = position[None, None, :2] + reach[None, :, None] * np.stack([np.cos(angle), np.sin(angle)], -1)[:, None]
    cell = np.floor((points - origin) / CELL).astype(int)
    inside = (cell[..., 0] >= 0) & (cell[..., 0] < grid.shape[1]) & (cell[..., 1] >= 0) & (cell[..., 1] < grid.shape[0])
    stop = inside & grid[np.clip(cell[..., 1], 0, grid.shape[0] - 1), np.clip(cell[..., 0], 0, grid.shape[1] - 1)]
    return np.where(stop.any(-1), reach[stop.argmax(-1)], FAR)

def main():
    out = {k: [] for k in ('image', 'pose', 'blocked', 'scene', 'position', 'ahead', 'clearance', 'camera')}
    scenes = sorted(p.name for p in (L / 'replica').iterdir() if p.is_dir())
    for number, scene in enumerate(scenes):
        cfg = habitat_sim.SimulatorConfiguration(); cfg.scene_id = str(L / 'replica_hab' / f'{scene}.stage_config.json')
        s = habitat_sim.CameraSensorSpec(); s.uuid = 'rgb'; s.resolution = [896, 896]; s.hfov = 79.6; s.position = mn.Vector3(0, 0, 0)
        a = habitat_sim.agent.AgentConfiguration(); a.sensor_specifications = [s]
        sim = habitat_sim.Simulator(habitat_sim.Configuration(cfg, [a])); pf = sim.pathfinder; pf.seed(number)
        points, maps, done, tries = vertices(scene), {}, 0, 0
        heights = np.round([pf.get_random_navigable_point()[1] for _ in range(2000)], 1)
        levels = [h for h in np.unique(heights) if (heights == h).mean() >= 0.1]  # real floors, not table tops the navigation mesh also has
        while done < per and tries < per * 200:
            tries += 1
            p = np.array(pf.get_random_navigable_point(), dtype=np.float64)
            clearance = pf.distance_to_closest_obstacle(p.astype(np.float32), 2.0)
            if clearance < CLEAR: continue
            floor = round(float(p[1]), 1)
            if floor not in levels: continue
            if floor not in maps: maps[floor] = blocked_map(points, float(p[1]))
            pose = poses[rng.integers(len(poses))]
            first, second = pose[3:6] / np.linalg.norm(pose[3:6]), pose[6:9]
            second = second - first * (first @ second); second /= np.linalg.norm(second)
            R = np.stack([first, second, np.cross(first, second)])  # camera axes in the columns, frame anchored at now (forward +Z, up +Y)
            yaw = rng.uniform(0, 2 * math.pi); c, s_ = math.cos(yaw), math.sin(yaw)
            turn = np.array([[c, 0, s_], [0, 1, 0], [-s_, 0, c]])
            W = TO_Z_UP @ turn @ R  # the Aria camera's axes in Replica's world: x down, y left, z forward
            right, up, forward = -W[:, 1], -W[:, 0], W[:, 2]
            position = np.array([p[0], -p[2], p[1] + pose[1]])
            if position[2] - p[1] > 2.2: continue
            state = habitat_sim.AgentState(); state.position = position.astype(np.float32)
            state.rotation = quaternion.from_rotation_matrix(np.stack([right, up, -forward], axis=1))
            sim.get_agent(0).set_state(state)
            image = sim.get_sensor_observations()['rgb'][..., :3].astype(np.float32)
            if (image.sum(-1) == 0).mean() > 0.05: continue  # looking out of the scan
            small = image.reshape(224, 4, 224, 4, 3).mean((1, 3))
            ahead = math.atan2(forward[1], forward[0]) if math.hypot(forward[0], forward[1]) > 0.3 else math.atan2(up[1], up[0]) if forward[2] < 0 else math.atan2(-up[1], -up[0])
            origin, grid = maps[floor]
            out['image'].append(small.astype(np.float16)); out['pose'].append(np.concatenate([[0, pose[1], 0], R[:, 0], R[:, 1]]).astype(np.float32))
            out['blocked'].append(distances(origin, grid, position, ahead).astype(np.float32)); out['scene'].append(scene)
            camera = np.eye(4); camera[:3, 0], camera[:3, 1], camera[:3, 2], camera[:3, 3] = right, -up, forward, position; out['camera'].append(camera)  # world from camera: right, down, forward
            out['position'].append(position); out['ahead'].append(ahead); out['clearance'].append(clearance); done += 1
        print(scene, done, 'views;', len(maps), 'floor levels; walkable', round(pf.navigable_area, 1), 'm2', flush=True)
        sim.close()
    np.savez(target, **{k: np.array(v) for k, v in out.items()})
    b = np.array(out['blocked']); print(len(b), 'views; blocked distance ahead: median', np.median(b[:, 0]).round(2), 'share at 5 m', (b[:, 0] >= FAR).mean().round(3), 'nearer than 0.3', (b[:, 0] < 0.3).mean().round(3))

if __name__ == '__main__':
    main()
