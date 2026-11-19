#!/usr/bin/env bash
# Run all trials of one treatment, pushing each finished trial.
#   bash harness/run_treatment.sh 2            # trials 1..10
#   bash harness/run_treatment.sh 2 4 10       # trials 4..10
#   bash harness/run_treatment.sh 2 --agent codex   # use Codex CLI (any position)
#   bash harness/run_treatment.sh 2 --prefix exp2   # separate experiment: branches/tags exp2/treatment2-trialR,
#                                                   # logs results/logs/exp2/ (any position)
# Stops at the first failure (e.g. usage limit). Run the same command again later:
# finished steps are skipped, so it picks up where it stopped.
# Set NO_PUSH=1 to skip pushing (testing).
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
extra=(); pos=(); prefix=""
while [ $# -gt 0 ]; do
  case "$1" in
    --agent) extra+=(--agent "$2"); shift 2 ;;
    --prefix) prefix="${2%/}"; extra+=(--prefix "$prefix"); shift 2 ;;
    *) pos+=("$1"); shift ;;
  esac
done
t=${pos[0]:?treatment 1-6}; from=${pos[1]:-1}; to=${pos[2]:-10}

for r in $(seq "$from" "$to"); do
  b="${prefix:+$prefix/}treatment$t-trial$r"
  echo "=============== $b"
  python3 harness/run_trial.py --treatment "$t" --trial "$r" ${extra[@]+"${extra[@]}"}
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
