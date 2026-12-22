# Clusters

One file per cluster says where things are there: the repository, the data folder, the Python
interpreter, the options a GPU job needs, the partitions to try, and settings for its GPUs.
`jobs/submit.sh` (run on the workstation) reads them, so a training is submitted with the same
command anywhere:

    jobs/submit.sh ask     9 steer steerv1-new --patches @data/grids     # when would each cluster start it?
    jobs/submit.sh fastest 9 steer steerv1-new --patches @data/grids     # submit where it starts soonest
    jobs/submit.sh viper   9 steer steerv1-new --patches @data/grids

`@data` is replaced by the cluster's data folder. Trainings run as chains of 1-hour jobs that
resume one another; the run folder is `<data>/runs/<run name>` on the cluster that ran it.

## What is where

| Data | Size | Viper | Raven |
|---|---:|---|---|
| Nymeria: features, image grids, moments, maps, body | 700 GB | yes | no |
| `ee4d/` (UniEgoMotion's data in our form) | 13 GB | yes | no |
| `hml3d/` (HumanML3D in our form) | 2 GB | yes | no |
| `uem/` (UniEgoMotion's predictions and validation truth, SMPL-X) | 2 GB | yes | no |

Viper and Raven are the two clusters in use (user, 25 Nov 2026): only they have room for Nymeria. They are meant to hold
the same data, so that any training can go to either; Raven has not been set up yet (it was down on 25 Nov).
Until then everything runs on Viper.

## Adding a cluster, or data to one

1. Clone the repository to the place its file names as `GRAY_CODE` (`git clone https://github.com/ernaz100/gray`).
2. Check that `GRAY_PYTHON` exists and has torch for that cluster's GPUs.
3. Copy the data the trainings need into `GRAY_DATA`. The clusters cannot reach one another; copy from
   the workstation, where `gray/local/data` holds `ee4d` and `hml3d`.
4. `jobs/submit.sh ask ...` then lists the cluster with a start time.

A run that started on one cluster continues there: its saved state is in that cluster's `runs` folder.

## A parked training

The models in `archive/README.md` are not on `main`. On the cluster, `jobs/parked.sh` makes `gray-full` beside the repository
from the tag `full-2026-12-17`, with its job files pointed there; submit from that folder, with its own `jobs/`.
