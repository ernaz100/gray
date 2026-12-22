# The models, and Nymeria in the form they read

| Step | Script | Job | Output in `/ptmp/enazaren/gray` |
|---|---|---|---|
| Head path of each recording | `tracks.py` | `moments.sbatch` | `tracks/` |
| The list of samples: 5 s from where a sentence starts; training and held-out homes | `moments.py`, `census.py` | `moments.sbatch` | `moments/moments.npz` |
| Image feature per frame (DINOv3 class token of an undistorted view) | `pinhole.py`, `rectify.py` | `pinhole.sbatch` | `pinhole/` |
| 7 x 7 image grid per frame | `patches.py` (`--all`) | `patches.sbatch` | `grids/` |
| Body motion of each recording | `body.py` | `body.sbatch` | `body/` |
| Maps of the homes, only for scoring and for the critic's labels | `layout.py`, `ground.py` | `layout.sbatch`, `ground.sbatch` | `layout/`, `ground/` |
| Train `steerv1` | `steer.py` | `steer.sbatch` | `runs/<name>/` |
| Train `steerv2` (`--expect 0.5` gives the version in use, `steerv2-expect80`) | `steer2.py` | | `runs/<name>/` |
| Score head paths on held-out homes | `score.py` | `score.sbatch` | `runs/<name>/score*.json` |

Shared: `frames.py` (coordinate frames), `text.py` (sentence to CLIP features), `mesh.py` (the body as a mesh), `common.py`.
