#!/usr/bin/env bash
# Run all trials of one treatment, pushing each finished trial.
#   bash harness/run_treatment.sh 2            # trials 1..10
#   bash harness/run_treatment.sh 2 4 10       # trials 4..10
# Stops at the first failure (e.g. usage limit). Run the same command again later:
# finished steps are skipped, so it picks up where it stopped.
# Set NO_PUSH=1 to skip pushing (testing).
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
t=${1:?treatment 1-6}; from=${2:-1}; to=${3:-10}

for r in $(seq "$from" "$to"); do
  b="treatment$t-trial$r"
  echo "=============== $b"
  python3 harness/run_trial.py --treatment "$t" --trial "$r"
  [ "${NO_PUSH:-0}" = 1 ] && continue
  # 1) the trial's code + its tags -> the team repo on GitHub
  git push -q origin "$b" "refs/tags/$b-*:refs/tags/$b-*"
  # 2) the trial's log -> main branch (results/logs/), so everyone can measure
  git add "results/logs/$b.jsonl"
  git commit -qm "log $b" || true
  git pull -q --rebase origin main
  git push -q origin main
  echo "pushed $b"
done
echo "treatment $t trials $from..$to done"
