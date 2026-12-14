"""Replica with colours per vertex only, drawn by Habitat, one view per camera pose on stdin (Habitat env; started by scan.Flat).

    env-habitat/bin/python flat_server.py <scene> <pipe> <size> <hfov>

stdin: float64, 16 per pose: world-from-camera, row-major, camera axes right, down, forward, in the scan's frame (as
render_poses.cpp). Each is answered on the pipe with u8 size x size x 3, top row first. Set up as render_set.py.
"""
import sys

import habitat_sim
import magnum as mn
import numpy as np
import quaternion

from paths import DATA as L

scene, pipe, size, hfov = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
cfg = habitat_sim.SimulatorConfiguration()
cfg.scene_id = str(L / "replica_hab" / f"{scene}.stage_config.json")
sensor = habitat_sim.CameraSensorSpec()
sensor.uuid, sensor.resolution, sensor.hfov, sensor.position = "rgb", [size, size], hfov, mn.Vector3(0, 0, 0)
agent = habitat_sim.agent.AgentConfiguration()
agent.sensor_specifications = [sensor]
sim = habitat_sim.Simulator(habitat_sim.Configuration(cfg, [agent]))
with open(pipe, "wb") as out:
    while True:
        raw = sys.stdin.buffer.read(16 * 8)
        if len(raw) < 16 * 8:
            break
        camera = np.frombuffer(raw, "<f8").reshape(4, 4)
        state = habitat_sim.AgentState()
        state.position = camera[:3, 3].astype(np.float32)
        state.rotation = quaternion.from_rotation_matrix(np.stack([camera[:3, 0], -camera[:3, 1], -camera[:3, 2]], axis=1))
        sim.get_agent(0).set_state(state)
        out.write(np.ascontiguousarray(sim.get_sensor_observations()["rgb"][..., :3], dtype=np.uint8).tobytes())
        out.flush()
sim.close()
