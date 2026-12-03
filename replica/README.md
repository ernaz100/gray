# Replica: views for the gap check, and the closed loop

The planner (`gray/head.py`) put into the Replica scans (Straub et al. 2019; research licence, non-commercial): does it read
rooms it was never trained on from rendered pictures, and does it get to a named object when its own steps decide what it
sees next. Everything runs on the workstation; nothing here needs a cluster. Results are in `DESIGN.md`.

## What is where

| File | Runs in | Does |
|---|---|---|
| `paths.py` | | where data and tools are (`GRAY_LOCAL`) |
| `real_poses.py` | torch env | head poses of held-out Nymeria moments at now (height, pitch, roll), reused as camera poses |
| `export_scenes.py` | Habitat env | per scene: walkable floor (Habitat's navigation mesh), blocked cells (geometry 0.3 to 1.5 m above the floor), labelled objects |
| `render_set.py` | Habitat env | 60 views per scene from those poses, drawn by Habitat (vertex colours only), and the true blocked distance in 16 directions |
| `render_poses.cpp` | | Replica's own renderer (full HDR textures, mirrors) driven by camera poses: a file of poses, or one at a time on stdin |
| `render_full.py` | Habitat env | the views of `render_set.py` again with `render_poses` |
| `gap.py` | torch env | the planner's free-distance guess on those views against real Nymeria frames |
| `loop.py` | torch env | the closed loop: render, plan 5 s, walk 1 s, again; "C walks towards the <object>." |
| `baselines.py` | torch env | the same episodes walked blind: straight, a random wanderer, the shortest way |
| `loop.py --compare <run> --pivot surprise\|bump\|random` | torch env | the comparator in the loop: surprise per second, and another plan after a trigger |
| `film.py` | Habitat env | kept episodes as videos: the camera's view next to the map |
| `viewer.py`, `viewer.html` | torch env | the loop to prompt by hand: a page with the scan, the generated body in it and the camera's view; `env/bin/python viewer.py`, then http://127.0.0.1:8772/ |

Order: `real_poses`, `export_scenes`, then either `render_set`, `render_full`, `gap` (the gap check) or `loop`, `film`.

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
- The planner was trained on pictures with a mean brightness of 78 (of 255). Replica's renderer at its default exposure gives
  157; each picture is scaled to 78, as a camera's exposure would do. The gap check does not depend on it (0.76 to 0.77 m at three exposures).
