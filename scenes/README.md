# Training scenes for the waypoint actor

| File | Does |
|---|---|
| `hssd.py` | which HSSD houses may be loaded (**never HSSD's validation split: 41 of its 43 houses are the HumanCLAW benchmark**), and fetching them |
| `hssd_check.py` | one house: walkable maps for a robot-size and a human-size body, possible walks to HumanCLAW's six goal kinds, pictures with its camera |

First check, 22 Dec 2026: six training houses at random (seed 0), 40 starts each, 139 goal objects inside rooms, 5,560 walks asked.

| Body (radius, height) | starts it can stand on | path to within 0.5 m of the object | to within 1 m |
|---|---:|---:|---:|
| robot, 0.18 m, 0.88 m | 240 | 4,421 (80 %) | 4,743 (85 %) |
| human, 0.25 m, 1.75 m | 230 | 4,254 (77 %) | 4,666 (84 %) |
| human, 0.30 m, 1.75 m | 226 | 3,858 (69 %) | 4,197 (75 %) |

- Distances are from the hips to the object's box, on the map only: nobody has walked these houses yet.
- Most of what fails also fails for the robot. 495 of the robot's 1,139 failures within 0.5 m are in one house on
  several levels that our map does not connect (108294870_176710551).
- Gardens, terraces and garages lie behind closed doors, so starts and objects are taken inside the annotated rooms only.
- The house light is Habitat's default, which is dark (mean brightness 58 to 80 of 255 in three houses); HumanCLAW's code sets
  no other light for the house either.
- Habitat without Bullet draws the houses and builds the maps; HumanCLAW itself needs its patched build with Bullet.

HSSD is CC BY-NC 4.0; the houses and pictures of them are not in this repository.
