#!/bin/bash
# UniEgoMotion's own code on Viper (/ptmp/enazaren/uem/code), and Nymeria in its format (gray/nymeria_uem.py).
#
#   sbatch -p apudev -t 15 jobs/uem.sbatch gray bodies --limit 8          # python -m gray.nymeria_uem bodies --limit 8
#   sbatch -a 0-7 jobs/uem.sbatch gray features --parts 8                 # --part is the array task
#   sbatch jobs/uem.sbatch uem eval/save_uem_preds.py ...                 # a script of UniEgoMotion's code
#   jobs/chain_train.sh 30 jobs/uem.sbatch train /ptmp/enazaren/uem/exp/<name> DATA.DATA_DIR /ptmp/enazaren/uem/mix TRAIN.NUM_STEPS 785400
#
#   sbatch jobs/uem.sbatch mod as_uem write ...                          # python -m gray.as_uem write ...
#
# Another copy of the code: code=<folder> as the first argument (the environment of sbatch does not reach the job here),
# e.g. the copy with the text input (gray/uem_text.py):
#   jobs/chain_train.sh 28 jobs/uem.sbatch code=/ptmp/enazaren/uem/code-text train /ptmp/enazaren/uem/exp/<name> \
#       DATA.DATA_DIR /ptmp/enazaren/uem/nymeria-train DATA.COND_TEXT True TRAIN.NUM_STEPS 785400
#
# A resumed training keeps the learning rate of its checkpoint (TRAIN.USE_CKPT_LR True): without it the code sets the
# rate back to TRAIN.LR at every resume, which undid the drop at the end of `uem-mix-v1` (DESIGN.md, 8 Dec 2026).
#
# Several commands in one job: separate them with "--then".
# Log: /ptmp/enazaren/uem/logs/<job name>-<job id>.log
#
#SBATCH -J uem
#SBATCH -t 01:00:00
#SBATCH --constraint=apu --gres=gpu:1 -c 24 --mem=110000
#SBATCH -D /u/enazaren/projects/gray
#SBATCH -o /ptmp/enazaren/uem/logs/%x-%A_%a.log
set -eo pipefail
export TORCH_BLAS_PREFER_HIPBLASLT=0
export PYTHONPATH=/u/enazaren/envs/uem-extra
type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh
module load ffmpeg/7.1
python=/u/enazaren/envs/torch/bin/python
code=/ptmp/enazaren/uem/code
if [[ "${1:-}" == code=* ]]; then code="${1#code=}"; shift; fi
[ -d "$code" ] || { echo "no UniEgoMotion code in $code"; exit 1; }
echo "UniEgoMotion's code: $code"
one() {
  kind="$1"; shift
  if [ "$kind" = gray ]; then
    what="$1"; shift
    extra=(); [ "$what" = features ] && [ -n "$SLURM_ARRAY_TASK_ID" ] && extra=(--part "$SLURM_ARRAY_TASK_ID")
    (cd /u/enazaren/projects/gray && "$python" -u -m gray.nymeria_uem "$what" "${extra[@]}" "$@")
  elif [ "$kind" = train ]; then  # train <run folder> [settings]: continues from the newer of resume.ckpt and last.ckpt
    exp="$1"; shift
    from=(); newest=$(ls -t "$exp"/resume.ckpt "$exp"/last.ckpt 2>/dev/null | head -1 || true)
    [ -n "$newest" ] && from=(MODEL.CKPT_PATH "$newest" TRAIN.USE_CKPT_LR True)
    (cd "$code" && PYTHONPATH="$PYTHONPATH:$code" "$python" -u run/train_uem.py CONFIG ./config/uem.yaml TRAIN.EXP_PATH "$exp" "$@" "${from[@]}")
  elif [ "$kind" = mod ]; then
    (cd /u/enazaren/projects/gray && "$python" -u -m "gray.$1" "${@:2}")
  else
    (cd "$code" && PYTHONPATH="$PYTHONPATH:$code" "$python" -u "$@")
  fi
}
args=()
for a in "$@"; do
  if [ "$a" = "--then" ]; then one "${args[@]}"; args=(); else args+=("$a"); fi
done
one "${args[@]}"
