#!/bin/bash
# Train steerv1's model on UniEgoMotion's data (EE4D-Motion), without a sentence (gray/steer_ee.py).
#
#   sbatch -p apudev -t 15 jobs/steer_ee.sbatch steer-ee-test --steps 300 --eval-every 150 --val-windows 128 --log-every 50   # a test
#   jobs/chain_train.sh 9 jobs/steer_ee.sbatch steer-ee-v1
#   jobs/chain_train.sh 9 jobs/steer_ee.sbatch steer-ee-dino3 --images pinhole_dino3 --grids pinhole_grid    # what steerv1 reads
#
# Reads /ptmp/enazaren/gray/ee4d (gray/ee4d.py: gray_train/, gray_val/, gray_<split>_image.npy).
# Log: /ptmp/enazaren/gray/runs/gray-steer-ee-<job id>.log     Output: /ptmp/enazaren/gray/runs/<name>
#
#SBATCH -J gray-steer-ee
#SBATCH -t 01:00:00
#SBATCH --constraint=apu --gres=gpu:1 -c 24 --mem=110000
#SBATCH -D /u/enazaren/projects/gray
#SBATCH -o /ptmp/enazaren/gray/runs/%x-%j.log
set -eo pipefail
export TORCH_BLAS_PREFER_HIPBLASLT=0
NAME="$1"; shift
/u/enazaren/envs/torch/bin/python -u -m gray.steer_ee train --amp --resume --workers 12 --ee4d /ptmp/enazaren/gray/ee4d --save-dir "/ptmp/enazaren/gray/runs/$NAME" "$@"
