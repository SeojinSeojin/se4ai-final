#!/usr/bin/env bash
# Treatment 7 (by hand). Run inside your treatment7 worktree after finishing a step.
# Each person has their own trial number (see the T7 table in docs/HOWTO.md).
#   first time:  git worktree add -b treatment7-trial<N> <dir> base-plain
#   each step:   bash <repo>/harness/tag_manual.sh <domain 1-3> <skill 1-10>
# The trial number is read from the current branch name (treatment7-trial<N>).
set -euo pipefail
d=${1:?domain number 1-3}; s=${2:?skill number 1-10}
branch=$(git branch --show-current)
[[ $branch =~ ^treatment7-trial[0-9]+$ ]] || { echo "current branch is '$branch', expected treatment7-trial<N>" >&2; exit 1; }
tag="${branch}-domain${d}-skill${s}"
git add -A
git commit -qm "$tag" --allow-empty
git tag "$tag"
echo "tagged $tag"
echo "push later: git push origin $branch 'refs/tags/$branch-*:refs/tags/$branch-*'"
