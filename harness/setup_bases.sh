#!/usr/bin/env bash
# Create the three starting branches the LLM trials grow from.
# Each holds ONLY the data (and ezr.py for base-ezr): no harness, no prompts,
# no requirements doc, no CLAUDE.md, so the LLM cannot see the experiment.
# Safe: builds commits in a temp dir with a temp index; your checkout is untouched.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

make_base () {
  local name=$1; shift
  if git rev-parse --verify --quiet "$name" >/dev/null; then echo "$name exists, skipping"; return; fi
  local tmp idx tree commit
  tmp=$(mktemp -d); idx=$(mktemp -u)
  cp -r data "$tmp/"
  for f in "$@"; do cp "$f" "$tmp/"; done
  printf '__pycache__/\n*.pyc\n' > "$tmp/.gitignore"
  GIT_INDEX_FILE=$idx git --work-tree="$tmp" add -A
  tree=$(GIT_INDEX_FILE=$idx git write-tree)
  commit=$(git commit-tree "$tree" -m "$name: starting point")
  git branch "$name" "$commit"
  rm -rf "$tmp" "$idx"
  echo "created $name"
}

make_base base-plain
make_base base-sklearn
make_base base-ezr lib/ezr/ezr.py
echo "Push with: git push origin base-plain base-sklearn base-ezr"
