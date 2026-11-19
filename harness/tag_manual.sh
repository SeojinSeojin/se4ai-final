#!/usr/bin/env bash
# Treatment 7 (by hand). Run inside your treatment7 worktree after finishing a step.
# See the T7 section in docs/HOWTO.md for which branch to use.
#   continue:    git worktree add <dir> codex-low/treatment7-trial<N>
#   each step:   bash <repo>/harness/tag_manual.sh <domain 1-3> <skill 1-10>
# Tags are named after the current branch ([<prefix>/]treatment7-trial<N>), so the
# experiment prefix (e.g. codex-low/) and the trial number come from the branch name.
set -euo pipefail
d=${1:?domain number 1-3}; s=${2:?skill number 1-10}
branch=$(git branch --show-current)
[[ $branch =~ ^([A-Za-z0-9_.-]+/)?treatment7-trial[0-9]+$ ]] || { echo "current branch is '$branch', expected [<prefix>/]treatment7-trial<N>" >&2; exit 1; }
tag="${branch}-domain${d}-skill${s}"
git add -A
git commit -qm "$tag" --allow-empty
git tag "$tag"
echo "tagged $tag"
echo "push later: git push origin $branch 'refs/tags/$branch-*:refs/tags/$branch-*'"
