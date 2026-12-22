# The closed loop: walking through Replica apartments

A model is put somewhere in a scanned apartment and told "C walks towards the <object>.". It sees the rendered view, plans,
walks the first second of the plan, and looks again. Runs on the workstation; the renderer needs a display.

| File | Does |
|---|---|
| `walk.py` | **the loop**; `--run` which model, `--every` frames walked per plan, `--seen` frames of history, `--choose 8 --by critic` |
| `critic.py` | the critic (a first experiment): `starts`, `collect`, `nymeria`, `train`, `score` |
| `agent_score.py` | scores walk files: arrives, goes into something; for objects ahead and behind |
| `scene.py` | an apartment's map and objects, and the 216 starts; `starts.py` draws their first views |
| `view_tests.py`, `free_probe.py` | what steerv2's expected view is good for (finding 2) |
| `scan.py`, `scan_score.py`, `box_kind.py` | harder conditions: a poorer scan, a box or a wardrobe in the way |
| `chooser.py` | a sentence chosen every 2 s by something above the model, or a waypoint every second (`--sentences waypoint`, for `steerv3`) |
| `penetration.py` | how much of the body is inside the scene |
| `walk_film.py`, `waypoint_film.py`, `critic_film.py`, `walk_render.py` | videos (`walk_blender.py` draws the body in the scan for all of them) |
| `walk_score.py`, `prompt_score.py`, `paths.py` | shared: the collision rule, the measures, where the data is |
| `real_poses.py`, `render_set.py`, `export_scenes.py`, `flat_server.py`, `render_poses.cpp` | set-up, once per scan; all but the first and the last run in the Habitat environment |

`walk.py` has many switches, one per question that was asked; the first ten or so are the ones that matter.

## Setting up (done once on the workstation, 30 Nov 2026)

- **Replica**: `download.sh` of github.com/facebookresearch/Replica-Dataset (34 GB packed, 43 GB unpacked) into `data/replica`.
- **Habitat** 0.3.3 (navigation mesh; its renderer only for the vertex-colour views): built from source into a Python 3.12
  environment, `HABITAT_BUILD_GUI_VIEWERS=OFF HABITAT_WITH_BULLET=OFF CMAKE_POLICY_VERSION_MINIMUM=3.5 pip install . --no-build-isolation`.
  Needs `libglvnd-devel mesa-libEGL-devel`. Current Habitat cannot draw Replica's HDR textures.
- **Replica's renderer**: the same repository with its Pangolin and Eigen submodules. Pangolin and the SDK are built with
  the bundled Eigen (the system's Eigen 5 needs a newer C++ standard than the SDK's flags) and
  `-DCMAKE_CXX_FLAGS="-w -include cstdint -include limits"` for GCC 16; needs `glew-devel libjpeg-turbo-devel`.
  `render_poses.cpp` is added to `ReplicaSDK/CMakeLists.txt` as one more executable beside `ReplicaRenderer`.
- **DINOv3** ViT-S/16: the checkout and weights the features were made with (`dinov3/`, `data/weights/dinov3_vits16.pth`).
- On the workstation Habitat and torch live in two environments (`env-habitat`, `env`), which is why the steps are split.

## Conventions that cost time

- Replica is z-up. The tracks' frame (x, height, z) maps to the scan's (x, -z, height + floor).
- The Aria camera's axes in a head pose are x down, y left, z forward (so the picture's right is -y, its down is x).
- Habitat keeps the navigation mesh y-up but draws the scan as stored; `render_set.py` places the camera in the scan's frame.
- The models were trained on pictures with a mean brightness of 78 (of 255). Replica's renderer at its default exposure gives
  157; each picture is scaled to 78, as a camera's exposure would do.
