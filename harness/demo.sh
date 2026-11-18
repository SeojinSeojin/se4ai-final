#!/usr/bin/env bash
# Run the demo of any step, straight from its tag.
#   ./harness/demo.sh treatment2-trial1-domain1-skill3
set -euo pipefail
tag=${1:?usage: demo.sh <tag>}
root=$(git rev-parse --show-toplevel)
dir=$(mktemp -d)
git -C "$root" worktree add -q --detach "$dir" "$tag"
trap 'git -C "$root" worktree remove --force "$dir"' EXIT
cd "$dir"
demo=$(git diff --name-only "$tag~1" "$tag" -- 'demo_*.py' | head -1)
demo=${demo:-$(ls demo_*.py 2>/dev/null | sort | tail -1)}
[ -n "$demo" ] || { echo "no demo_*.py at $tag"; exit 1; }
echo "== $tag: python $demo"
python3 "$demo"
