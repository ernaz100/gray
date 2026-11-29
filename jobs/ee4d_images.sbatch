#!/bin/bash
# Image features for UniEgoMotion's data from the Ego-Exo4D videos (gray/ee4d_images.py): DINOv3 of the fisheye and the pinhole view
# per frame ("frames"), V-JEPA 2 of the 2 s before every third frame ("clips"). Finished takes are skipped on a rerun.
#
#   sbatch -p apudev -t 15 -a 0 jobs/ee4d_images.sbatch frames --limit 900 --takes <take> ...   # a test
#   sbatch jobs/ee4d_images.sbatch frames                                               # everything, 16 tasks
#   sbatch jobs/ee4d_images.sbatch clips
#
# Log: /ptmp/enazaren/gray/runs/gray-ee4d-images-<job id>_<task>.log     Output: /ptmp/enazaren/gray/ee4d/gray_<split>_*.npy
#
#SBATCH -J gray-ee4d-images
#SBATCH -t 04:00:00
#SBATCH -a 0-15
#SBATCH --constraint=apu --gres=gpu:1 -c 24 --mem=110000
#SBATCH -D /u/enazaren/projects/gray
#SBATCH -o /ptmp/enazaren/gray/runs/%x-%A_%a.log
set -eo pipefail
export TORCH_BLAS_PREFER_HIPBLASLT=0 HF_HUB_OFFLINE=1
type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh
module load ffmpeg/7.1
step="$1"; shift
PY=/u/enazaren/envs/torch/bin/python; EE=/ptmp/enazaren/gray/ee4d
flock $EE/images.lock $PY -m gray.ee4d_images prepare --ee4d $EE   # the first task makes the files
$PY -u -m gray.ee4d_images "$step" --ee4d $EE --weights /ptmp/enazaren/gray/weights/vjepa2-vitl-fpc64-256 --part "$SLURM_ARRAY_TASK_ID" --parts 16 "$@"
