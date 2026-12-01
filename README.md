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
| `codex-low/treatment<T>-trial<R>` | one branch per trial, never merged. Tags: `codex-low/treatment<T>-trial<R>-domain<D>-skill<S>` |

The reported experiment lives under the `codex-low/` prefix (Codex CLI, `gpt-6.2-sol`, effort low; T7 is by hand). Domains: 1 marketing, 2 telco, 3 nasa93.

## Run

One command per treatment (trials 1 to 10, pushes after each):

```bash
bash harness/run_treatment.sh <1-6> --agent codex --prefix codex-low
```
Full guide, including the pilot and T7: [`docs/HOWTO.md`](docs/HOWTO.md).

## Measure and analyse

```bash
python harness/measure.py --fetch --prefix codex-low    # -> results/loc-codex-low.csv (new lines per step, from tags)
python harness/transfer.py --prefix codex-low           # -> results/transfer-codex-low.csv (earlier-domain files each step imports)
python harness/report_numbers.py results/loc-codex-low.csv  # -> every report number + same verdict: results/same_tables/, figures/t*.dat
python harness/library_growth.py                        # -> helper-module vs demo lines per domain, later/first domain ratios (T2, T4, T6, T7)
python harness/tables.py results/loc-codex-low.csv      # -> results/table_codex-low_*.csv
python harness/plot.py results/loc-codex-low.csv --treatments 1 2   # -> results/figures/hist_*.png
python harness/ezr_tune.py                              # -> results/ezr_tuning.csv, results/ezr_tuning_check.csv (ezr tunes ezr; report table tab:tuning, ~10 min, no LLM)
```
`same` (Cohen + KS + Cliff's delta, ported from ezr.lua) is in `harness/stats.py`; `analysis.ipynb` has histograms and `same` tables.

**new code** = lines added in `*.py` between a tag and the previous tag (a modified line counts as new; deletions count nothing). The first step is measured against the base branch.

## Run any demo

Any step's demo, straight from its tag:

```bash
bash harness/demo.sh codex-low/treatment<T>-trial<R>-domain<D>-skill<S>
bash harness/demo.sh codex-low/treatment2-trial1-domain1-skill3     # e.g. T2, trial 1, marketing, step 3
```

Every demo of one trial, in order:

```bash
for t in $(git tag --list 'codex-low/treatment2-trial1-*' | sort -V); do bash harness/demo.sh "$t"; done
```

T3/T4 demos need `scikit-learn`, `numpy`, `pandas` and `scipy`; the others need only Python 3.10+.

## Tests

```bash
python -m pytest -q tests
```
