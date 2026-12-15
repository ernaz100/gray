#!/bin/bash
# Train the view decoder (gray/view_decoder.py): it draws the view that a DINOv3 class token stands for.
#
#   jobs/chain_train.sh 16 jobs/view_decoder.sbatch view-decoder-v1 --data /ptmp/enazaren/gray/views /ptmp/enazaren/gray/views-replica --shares 0.85 0.15
#   sbatch -p apudev -t 15 jobs/view_decoder.sbatch view-decoder-test --data /ptmp/enazaren/gray/views-test --steps 600 --eval-every 300   # a test
#
# Log: /ptmp/enazaren/gray/runs/gray-view-decoder-<job id>.log     Output: /ptmp/enazaren/gray/runs/<name> (last.pt, log.jsonl, sheet-*.jpg)
#
#SBATCH -J gray-view-decoder
#SBATCH -t 01:00:00
#SBATCH --constraint=apu --gres=gpu:1 -c 24 --mem=110000
#SBATCH -D /u/enazaren/projects/gray
#SBATCH -o /ptmp/enazaren/gray/runs/%x-%j.log
set -eo pipefail
export TORCH_BLAS_PREFER_HIPBLASLT=0
NAME="$1"; shift
/u/enazaren/envs/torch/bin/python -u -m gray.view_decoder --amp --resume --save-dir "/ptmp/enazaren/gray/runs/$NAME" "$@"
