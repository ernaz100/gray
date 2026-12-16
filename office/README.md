# Our office as a scene (iReplica, scene TUB_2OG)

Scripts of 16 Dec 2026, written for the workstation (paths are absolute; the data is in
`local/data/ireplica/` and, by its licence, never in this repository). In the order they were used:

| script | what it does |
|---|---|
| `remote_zip.py`, `zip_members.py`, `zip_take.py` | list a zip file on Edmond without downloading it, and take single members out of it (the three office videos out of `first_person.zip`) |
| `to_float.py` | the scan's PLY (double positions) as a PLY Habitat reads; `data/replica_hab/TUB_2OG.stage_config.json` points at the result, so `replica/flat_server.py` draws the office as it draws Replica |
| `top.py` | the scan from above with the recorded camera paths |
| `render_check.py` | the scan drawn from recorded camera poses next to the video frames of the same moments (pose convention: quaternion w, x, y, z; world from camera; camera axes right, down, forward) |
| `export_scene.py` | `data/replica_hab/TUB_2OG.npz` in the format of `replica/export_scenes.py` (walkable, blocked, floor; no objects), and the check of the recorded paths against it |
| `objects.py` | the named things of the scene: the dataset's doors, chairs, tables and sofa as boxes, and the conference table by hand |
| `starts.py` | starts taken from the recorded walks (one a second), their first views, and what the person did in the 8 s after each |
| `score.py` | the walks of `replica/blind_steer.py` in the office: into something, within 1 m of the named thing, and against the person |

Results and limits: DESIGN.md, "Our office as a scene". The data itself stays out of this repository; pictures made from
it for the page (`docs/img/office-*.jpg`) are in it, by the owner's decision of 16 Dec 2026 (same group as the data's authors).
