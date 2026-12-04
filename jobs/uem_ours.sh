#!/bin/bash
# Our chain of gray/flex.py on the held-out Nymeria clips UniEgoMotion is scored on (jobs/uem_score.sh), in the same protocol.
# Run in the repository on Viper:
#
#   jobs/uem_ours.sh ee-head-v2 ee-motion-v2
#
# Job 1: the clips' recordings (Nymeria in UniEgoMotion's format, /ptmp/enazaren/uem/nymeria) into our form with gray/ee4d.py
# (skipped when already there), then gray/as_uem.py write. Job 2: UniEgoMotion's metric script and the table.
# The models read UniEgoMotion's DINOv2 feature per frame ("image"), which the Nymeria conversion has.
# Results: /ptmp/enazaren/gray/runs/<body run>/as_uem_nymeria; the table at the end of the log uem-ours-score-<job id>_*.log
set -eo pipefail
head="$1"; body="$2"
runs=/ptmp/enazaren/gray/runs
there=/ptmp/enazaren/gray/nymeria-uem   # ee4d/: what gray/ee4d.py reads and writes; uem/: the truth and the body model for as_uem
mkdir -p "$there/ee4d" "$there/uem"
[ -e "$there/ee4d/uniegomotion" ] || ln -s /ptmp/enazaren/uem/nymeria/uniegomotion "$there/ee4d/uniegomotion"
[ -e "$there/uem/ee_val_gt_for_evaluation.pkl" ] || ln -s /ptmp/enazaren/uem/nymeria/uniegomotion/ee_val_gt_for_evaluation.pkl "$there/uem/ee_val_gt_for_evaluation.pkl"
[ -e "$there/uem/smplx" ] || ln -s /ptmp/enazaren/gray/uem/smplx "$there/uem/smplx"
out="$runs/$body/as_uem_nymeria"
convert=(); [ -f "$there/ee4d/gray_val.npz" ] || convert=(mod ee4d convert --data "$there" --split val --then)
first=$(sbatch --parsable -t 01:00:00 -J uem-ours-write jobs/uem.sbatch "${convert[@]}" mod as_uem write --ee4d "$there/ee4d" --uem "$there/uem" \
  --head-run "$runs/$head" --body-run "$runs/$body" --out "$out")
echo "convert and write: $first"
score=()
for task in recon gen fore; do
  score+=(uem eval/compute_3d_metrics.py --DATA_DIR /ptmp/enazaren/uem/nymeria --EXP_PATH "$out" --EVAL_TASK "$task" --then)
done
second=$(sbatch --parsable -t 01:00:00 -J uem-ours-score --dependency="afterok:$first" jobs/uem.sbatch "${score[@]}" mod as_uem table --whole --rest "$out")
echo "scoring: $second"
