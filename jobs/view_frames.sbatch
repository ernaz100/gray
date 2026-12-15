#!/bin/bash
# Views with their class token for every recording, the pairs the view decoder is trained on (gray/view_frames.py).
# Finished recordings are skipped on a rerun.
#
#   sbatch -p apudev -t 15 -a 0 jobs/view_frames.sbatch --limit 3000 --out /ptmp/enazaren/gray/views-test <sequence id> ...   # a test
#   sbatch jobs/view_frames.sbatch                                                                                          # everything, 16 tasks
#
# Log: /ptmp/enazaren/gray/runs/gray-views-<job id>_<task>.log     Output: /ptmp/enazaren/gray/views/<id>/
#
#SBATCH -J gray-views
#SBATCH -t 02:00:00
#SBATCH -a 0-15
#SBATCH --constraint=apu --gres=gpu:1 -c 24 --mem=110000
#SBATCH -D /u/enazaren/projects/gray
#SBATCH -o /ptmp/enazaren/gray/runs/%x-%A_%a.log
set -eo pipefail
export TORCH_BLAS_PREFER_HIPBLASLT=0
type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh
module load ffmpeg/7.1
/u/enazaren/envs/torch/bin/python -u -m gray.view_frames --part "$SLURM_ARRAY_TASK_ID" --parts 16 "$@"
