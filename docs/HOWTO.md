# How to run

## 1. Setup

```bash
git clone <repo-url> && cd shrinking-code
pip install scikit-learn pandas matplotlib
```

- Log in to Claude Code with your Claude plan (`/status` to check).
- `echo $ANTHROPIC_API_KEY` must print nothing (otherwise you pay API prices).
- No `~/.claude/CLAUDE.md`.

**Using Codex instead of Claude Code:** `codex login` (ChatGPT plan), `OPENAI_API_KEY` unset, no `~/.codex/AGENTS.md`, then add `--agent codex` to every command below. The whole team must use the same agent.

## 2. Pilot (first, once)

Runs 10 steps to check everything works and how much usage it costs.

```bash
python harness/run_trial.py --treatment 2 --trial 1 --domains 1
python harness/usage.py results/logs/treatment2-trial1.jsonl
```

Post the output in the chat.

## 3. Run your treatments

```bash
bash harness/run_treatment.sh 1     # T1 plain
bash harness/run_treatment.sh 2     # T2 plain + reuse
bash harness/run_treatment.sh 3     # T3 sklearn
bash harness/run_treatment.sh 4     # T4 sklearn + reuse
bash harness/run_treatment.sh 5     # T5 ezr
bash harness/run_treatment.sh 6     # T6 ezr + reuse
```

Runs trials 1 to 10 and pushes everything automatically.
If it stops (usage limit), run the same command again later. It continues where it stopped.

## 4. T7 (by hand)

T7 is one hand-written run, done as a relay on a single branch, one domain per person, in domain order:

| Branch | Domain | Who | Status |
|---|---|---|---|
| `codex-low/treatment7-trial1` | 1 marketing | Lunxiao | done (10 tags) |
| `codex-low/treatment7-trial1` | 2 telco | | |
| `codex-low/treatment7-trial1` | 3 nasa93 | | |

T7 is written by hand, not by Codex. It lives under the `codex-low/` prefix only so that `python harness/measure.py --prefix codex-low` measures T1–T7 together.

Continue on the shared branch (do not start a new one, or cross-domain reuse is lost):

```bash
git fetch origin
git worktree add ../t7 codex-low/treatment7-trial1 && cd ../t7
```

Use a folder outside `/tmp` (macOS clears it on reboot). Steps are in `prompts/steps.json`.
Reuse is expected: import from `lib.py` and earlier demos. Only `*.py` lines count, so keep notes and scratch scripts out of this folder (`tag_manual.sh` commits everything in it).
For each step: write the code, then `bash <repo>/harness/tag_manual.sh <domain> <step>` from inside your T7 folder. Push the branch and its tags when your domain is done:

```bash
git push origin codex-low/treatment7-trial1 'refs/tags/codex-low/treatment7-trial1-*:refs/tags/codex-low/treatment7-trial1-*'
```

## 5. Results

```bash
git pull && python harness/measure.py --fetch
```

Open `analysis.ipynb` in Colab and run all.

## Changing prompts

Edit files in `prompts/`, check with `--dry-run`, push to `main`.
Only before real runs start.
