# Training scenes for the waypoint actor

| File | Does |
|---|---|
| `hssd.py` | which HSSD houses may be loaded (**never HSSD's validation split: 41 of its 43 houses are the HumanCLAW benchmark**), and fetching them |
| `hssd_check.py` | one house: walkable maps for a robot-size and a human-size body, possible walks to HumanCLAW's six goal kinds, pictures with its camera |
| `hssd_export.py`, `hssd_starts.py` | a house in the form of the Replica scenes (scene name `hssd-<house>`), and starts in it, so that everything in `replica/` runs there |
| `hssd_summary.py` | all houses together; writes `hssd_houses.json`: 108 to train on, 15 held back for choosing models |

Check of 22 Dec 2026: 123 of the 124 allowed houses (108736611_177263226 crashes our Habitat build), 40 starts each, 3,270 goal
objects inside rooms, 130,800 walks asked.

| Body (radius, height) | starts it can stand on | path to within 0.5 m of the object | to within 1 m |
|---|---:|---:|---:|
| robot, 0.18 m, 0.88 m | 4,920 | 70.5 % | 76.6 % |
| human, 0.25 m, 1.75 m | 4,640 | 62.3 % | 69.5 % |
| human, 0.30 m, 1.75 m | 4,488 | 55.3 % | 63.7 % |

- Distances are from the hips to the object's box, on the map only.
- 563 of the 3,270 objects are never reached within 0.5 m by the 0.25 m body. Leave out single walks that are impossible, not
  whole houses: the worst house still has 121 possible ones of those asked.
- In the 31 houses where fewer than half of the walks are possible the furniture stands close: 34 % as they are, 73 % without any
  furniture, 44 % without doors and door frames, 41 % for a body that climbs 0.45 m. No single kind of object explains it.
- Houses that share a first number may be one home, so none of them is held back.
- Gardens, terraces and garages lie behind closed doors, so starts and objects are taken inside the annotated rooms only.
- The house light is Habitat's default, which is dark (mean brightness 58 to 80 of 255 in three houses); HumanCLAW's code sets
  no other light for the house either.
- Habitat without Bullet draws the houses and builds the maps; HumanCLAW itself needs its patched build with Bullet.

HSSD is CC BY-NC 4.0; the houses and pictures of them are not in this repository.

First walks, 23 Dec: `steerv3` led by waypoints off the map in 24 of the training houses (seed 2), 9 starts each, 16 s. 205 of 216 come within
1 m of the object with no wall between, 3 go into something by the hips, 84 by the whole body. Replica with the same rules: 206, 3 and 44.
