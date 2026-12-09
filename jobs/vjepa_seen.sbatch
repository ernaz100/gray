#!/bin/bash
# V-JEPA 2 grids per moment and number of seen frames, for steerv1-vjepa (gray/vjepa_seen.py). Finished recordings are skipped on a rerun.
#
#   sbatch -p apudev -t 15 -a 0 jobs/vjepa_seen.sbatch --limit 16 --time --out /ptmp/enazaren/gray/vjepa-seen-test <id> <id>   # a timing test
#   sbatch jobs/vjepa_seen.sbatch                                                 # everything, 16 tasks of 1 hour (rerun until done)
#   MINUTES=15 sbatch -p apudev -t 15 -a 0-63%2 jobs/vjepa_seen.sbatch            # the same in 15-minute jobs, two at a time
#
# Jobs can run side by side: each works through its own sixteenth first, then through what is left, and a recording
# is claimed by one job at a time (a claim of a stopped job is taken over after 30 minutes).
#
# Log: /ptmp/enazaren/gray/runs/gray-vjepa-seen-<job id>_<task>.log     Output: /ptmp/enazaren/gray/vjepa-seen/<id>/
#
#SBATCH -J gray-vjepa-seen
#SBATCH -t 1:00:00
#SBATCH -a 0-15
#SBATCH --constraint=apu --gres=gpu:1 -c 24 --mem=110000
#SBATCH -D /u/enazaren/projects/gray
#SBATCH -o /ptmp/enazaren/gray/runs/%x-%A_%a.log
set -eo pipefail
export TORCH_BLAS_PREFER_HIPBLASLT=0 HF_HUB_OFFLINE=1
type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh
module load ffmpeg/7.1
/u/enazaren/envs/torch/bin/python -u -m gray.vjepa_seen --weights /ptmp/enazaren/gray/weights/vjepa2-vitl-fpc64-256 --part "$((SLURM_ARRAY_TASK_ID % 16))" --parts 16 --minutes "${MINUTES:-60}" "$@"
