#!/bin/bash
# Make the folder gray-full beside this repository: the tag full-2026-12-17, with all the parked code (archive/README.md).
# For a parked training on a cluster, run it there once, then submit from that folder as before:
#
#   cd /u/enazaren/projects/gray && git pull && jobs/parked.sh
#   cd ../gray-full && jobs/chain_train.sh 9 jobs/motion.sbatch <run name> ...
#
# Why not only check the tag out: its job files name the folder projects/gray, so they would run the code of main, where the
# parked modules are gone. Here they are pointed to projects/gray-full. Data and runs stay where they are.
set -eo pipefail
tag=full-2026-12-17
cd "$(dirname "$0")/.."
folder="$(dirname "$PWD")/gray-full"
[ -e "$folder" ] && { echo "there: $folder"; exit 0; }
git rev-parse -q --verify "refs/tags/$tag" > /dev/null || git fetch -q origin "refs/tags/$tag:refs/tags/$tag"
git worktree add -q --detach "$folder" "$tag"
cd "$folder"
grep -rlE 'projects/gray($|[^-A-Za-z0-9_])' jobs | xargs sed -i -E 's#projects/gray($|[^-A-Za-z0-9_])#projects/gray-full\1#g'
echo "made: $folder"
