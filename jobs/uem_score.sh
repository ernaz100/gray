#!/bin/bash
# Scores a UniEgoMotion run trained by jobs/uem.sbatch with UniEgoMotion's own scripts, on Ego-Exo4D's validation clips
# and on the held-out Nymeria clips (gray/nymeria_uem.py truth). Run in the repository on Viper:
#
#   jobs/uem_score.sh uem-mix-v1 [ee4d nymeria]
#   UEM_CODE=/ptmp/enazaren/uem/code-text jobs/uem_score.sh uem-text-v1 nymeria nymeria-notext    # a run with the text input
#   (UEM_CODE is read here, on the login node, and handed to the jobs as their first argument)
#
# nymeria-notext: the same held-out clips sampled with the sentence hidden (TRAIN.EVAL_NO_TEXT), for a run trained with
# DATA.COND_TEXT; its results go to <run>/on-nymeria-notext.
#
# Per data set: three jobs that sample (eval/save_uem_preds.py: every 10th validation window, one sample, 1,000 steps,
# seed 62; reconstruction, generation, forecasting), then one job that scores them (eval/compute_3d_metrics.py) and
# prints the table. Sampling is given 2 h: it cannot resume, and 1,000 steps for some 4,400 to 4,900 clips was not timed.
# Results: /ptmp/enazaren/uem/exp/<run>/on-<data set>/{preds,metrics_3d}_ee4d_<task>.pkl; the table is at the end of
# the log /ptmp/enazaren/uem/logs/uem-score-<data set>-<job id>_*.log
set -eo pipefail
name="$1"; shift
with=(); [ -n "${UEM_CODE:-}" ] && with=("code=$UEM_CODE")
sets=("$@"); [ ${#sets[@]} -gt 0 ] || sets=(ee4d nymeria)
root=/ptmp/enazaren/uem
run="$root/exp/$name"
[ -f "$run/last.ckpt" ] || { echo "no $run/last.ckpt"; exit 1; }
for set in "${sets[@]}"; do
  more=()
  case "$set" in
    ee4d)    data="$root/ee4d-mix"; truth="$root/gt" ;;      # Ego-Exo4D's validation clips with the statistics of the mix
    nymeria) data="$root/nymeria";  truth="$root/nymeria" ;; # held-out homes
    nymeria-notext) data="$root/nymeria"; truth="$root/nymeria"; more=(TRAIN.EVAL_NO_TEXT True) ;;
    *) echo "unknown data set $set"; exit 1 ;;
  esac
  [ -f "$truth/uniegomotion/ee_val_gt_for_evaluation.pkl" ] || { echo "no truth in $truth"; exit 1; }
  out="$run/on-$set"
  mkdir -p "$out"
  after=""; score=()
  for task in recon gen fore; do
    id=$(sbatch --parsable -t 02:00:00 -J "uem-preds-$set-$task" jobs/uem.sbatch "${with[@]}" uem eval/save_uem_preds.py \
      CONFIG "$run/hparams.yaml" TRAIN.EXP_PATH "$out" DATA.DATA_DIR "$data" MODEL.CKPT_PATH "$run/last.ckpt" TRAIN.EVAL_TASK "$task" "${more[@]}")
    echo "$set $task: sampling $id"
    after="$after:$id"
    score+=(uem eval/compute_3d_metrics.py --DATA_DIR "$truth" --EXP_PATH "$out" --EVAL_TASK "$task" --then)
  done
  id=$(sbatch --parsable -t 01:00:00 -J "uem-score-$set" --dependency="afterok$after" jobs/uem.sbatch "${with[@]}" "${score[@]}" mod as_uem table --whole "$out")
  echo "$set: scoring $id"
done
