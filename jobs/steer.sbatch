#!/bin/bash
# Train steerv1 or a variant of it (gray/steer.py): one model for head path and body.
#
#   jobs/chain_train.sh 9 jobs/steer.sbatch steerv1-vjepa --vjepa /ptmp/enazaren/gray/vjepa-seen
#   jobs/chain_train.sh 9 jobs/steer.sbatch steerv1-fixed --patches /ptmp/enazaren/gray/grids --fixed-starts
#   sbatch -p apudev -t 15 jobs/steer.sbatch steer-test --vjepa /ptmp/enazaren/gray/vjepa-seen --steps 300 --eval-every 150   # a test
#
# Log: /ptmp/enazaren/gray/runs/gray-steer-<job id>.log     Output: /ptmp/enazaren/gray/runs/<name>
#
#SBATCH -J gray-steer
#SBATCH -t 01:00:00
#SBATCH --constraint=apu --gres=gpu:1 -c 24 --mem=110000
#SBATCH -D /u/enazaren/projects/gray
#SBATCH -o /ptmp/enazaren/gray/runs/%x-%j.log
set -eo pipefail
export TORCH_BLAS_PREFER_HIPBLASLT=0
NAME="$1"; shift
/u/enazaren/envs/torch/bin/python -u -m gray.steer --amp --resume --workers 12 --save-dir "/ptmp/enazaren/gray/runs/$NAME" "$@"
