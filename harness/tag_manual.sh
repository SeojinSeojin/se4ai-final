#!/usr/bin/env bash
# Treatment 7 (by hand). Run inside your treatment7 worktree after finishing a step.
#   first time:  git worktree add -b treatment7-trial1 /tmp/shrinking-runs/treatment7-trial1 base-plain
#   each step:   ../path/to/repo/harness/tag_manual.sh <domain 1-3> <skill 1-10>
set -euo pipefail
d=${1:?domain number 1-3}; s=${2:?skill number 1-10}
tag="treatment7-trial1-domain${d}-skill${s}"
git add -A
git commit -qm "$tag" --allow-empty
git tag "$tag"
echo "tagged $tag"
echo "push later: git push origin treatment7-trial1 'refs/tags/treatment7-*:refs/tags/treatment7-*'"
