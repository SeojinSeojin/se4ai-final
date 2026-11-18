# Shrinking-Code Experiment (CSC 591, SE for AI)

Does a well-factored library make each new skill cheaper to write?
Seven treatments × N trials × 3 domains × 10 steps, measured from git tags.

- Requirements: [`docs/requirements.md`](docs/requirements.md)
- Step plan (what each step asks): [`prompts/steps.json`](prompts/steps.json)
- Settings (model, domain order, treatments): [`config.json`](config.json)
- **Step-by-step guide: [`docs/HOWTO.md`](docs/HOWTO.md)**

## Layout

| Where | What |
|---|---|
| `main` | harness, prompts, data, docs, results. The only branch we merge into. |
| `base-plain`, `base-sklearn`, `base-ezr` | starting points: data only (+ `ezr.py`). No harness, no CLAUDE.md. |
| `treatment<T>-trial<R>` | one branch per trial, never merged. Tags: `treatment<T>-trial<R>-domain<D>-skill<S>` |

## Run

One command per treatment (trials 1 to 10, pushes after each): `bash harness/run_treatment.sh <1-6>`. Add `--agent codex` to use Codex CLI instead of Claude Code.
Full guide, including the pilot and T7: [`docs/HOWTO.md`](docs/HOWTO.md).

## Measure and analyse

```bash
python harness/measure.py --fetch      # -> results/loc.csv (new lines per step, from tags)
```
Then open `analysis.ipynb` in Colab: histograms + `same` tables (ported from ezr.lua).

**new code** = lines added in `*.py` between a tag and the previous tag (a modified line counts as new; deletions count nothing). The first step is measured against the base branch.

## Run any demo

```bash
bash harness/demo.sh treatment2-trial1-domain1-skill3
```

## Tests

```bash
python -m pytest -q tests
```
