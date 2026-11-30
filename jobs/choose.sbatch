#!/bin/bash
# Can the comparator choose among drawn head paths? (gray/choose.py). Trains nothing.
#
#   sbatch -p apudev -t 15 jobs/choose.sbatch
#   sbatch -p apudev -t 15 jobs/choose.sbatch --moments 256 --out /ptmp/enazaren/gray/runs/choose-test
#
# Log: /ptmp/enazaren/gray/runs/gray-choose-<job id>.log     Output: /ptmp/enazaren/gray/runs/choose/choose.json and choose.npz
#
#SBATCH -J gray-choose
#SBATCH -t 00:30:00
#SBATCH --constraint=apu --gres=gpu:1 -c 24 --mem=110000
#SBATCH -D /u/enazaren/projects/gray
#SBATCH -o /ptmp/enazaren/gray/runs/%x-%j.log
set -eo pipefail
export TORCH_BLAS_PREFER_HIPBLASLT=0
RUNS=/ptmp/enazaren/gray/runs
/u/enazaren/envs/torch/bin/python -u -m gray.choose --head $RUNS/head-v5 --token $RUNS/compare-v2 --grid $RUNS/compare-v3 "$@"
