"""Replay NASA93 proposals and measure how estimates change as history grows."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

MIN_HISTORY = 20
PROBE_SIZE = 15
CHECKPOINT_STEP = 5
DECISION_MARGIN = 0.10
TOLERANCE = 0.10
CONFIRMATIONS = 3
LABELS = {"Kloc+": "scope (thousand lines)", "Effort-": "effort (staff-months)",
          "Defects-": "defects"}


def load_projects():
    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    projects = pd.read_csv(path, dtype=str).apply(lambda col: col.str.strip())
    projects = projects.replace("?", np.nan)
    for name in projects:
        if name[0].isupper():
            projects[name] = pd.to_numeric(projects[name])
    return projects.sort_values("YearX", kind="stable").reset_index(drop=True)


def estimate(history, proposals, inputs, goals):
    numeric = [name for name in inputs if name[0].isupper()]
    symbolic = [name for name in inputs if name[0].islower()]
    preprocess = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), numeric),
        ("symbolic", OneHotEncoder(handle_unknown="ignore"), symbolic),
    ])
    model = make_pipeline(
        preprocess,
        RandomForestRegressor(n_estimators=64, min_samples_leaf=3, random_state=93),
    )
    # Fit on a log scale so exceptionally large projects have less leverage.
    model.fit(history[inputs], np.log1p(history[goals]))
    predictions = np.expm1(model.predict(proposals[inputs]))
    return pd.DataFrame(predictions, columns=goals, index=proposals.index)


def decide(history, forecast):
    median = history[forecast.index].median()
    lower = median * (1 - DECISION_MARGIN)
    upper = median * (1 + DECISION_MARGIN)
    maximize = np.array([name.endswith("+") for name in forecast.index])
    favorable = np.where(maximize, forecast > upper, forecast < lower)
    adverse = np.where(maximize, forecast < lower, forecast > upper)
    if adverse.sum() >= 2:
        return "REJECT"
    if favorable.sum() >= 2:
        return "APPROVE"
    return "QUESTION"


def replay(projects, inputs, goals):
    print("Proposal decisions")
    print("Replay by project year, using file order within each year.")
    print("Each call comes before the current project's results enter the history.")
    print(f"QUESTION until {MIN_HISTORY} completed projects are available.")
    print("After that, compare estimated scope, effort and defects with the")
    print("medians for completed projects. Differences within 10% count as neutral.")
    print("More scope, less effort and fewer defects are favorable.")
    print("APPROVE with at least two favorable estimates. REJECT with at least")
    print("two adverse estimates. QUESTION all other cases.")
    for index, project in projects.iterrows():
        history = projects.iloc[:index].dropna(subset=goals)
        prefix = f"Project {project['idX']:>2} ({int(project['YearX'])}, {len(history):>2} completed)"
        if len(history) < MIN_HISTORY:
            print(f"{prefix}  QUESTION  Too little history")
            continue
        forecast = estimate(history, projects.iloc[[index]], inputs, goals).iloc[0]
        details = ", ".join(f"{LABELS[name]} {forecast[name]:,.1f}" for name in goals)
        print(f"{prefix}  {decide(history, forecast):<8}  {details}")


def stability(projects, inputs, goals):
    history = projects.iloc[:-PROBE_SIZE].dropna(subset=goals)
    probe = projects.iloc[-PROBE_SIZE:]
    counts = list(range(MIN_HISTORY, len(history), CHECKPOINT_STEP)) + [len(history)]
    forecasts = np.stack([
        estimate(history.iloc[:count], probe, inputs, goals).to_numpy()
        for count in counts
    ])
    print("\nHow many completed projects are enough?")
    print(f"Each model estimates the same {len(probe)} later proposals, held out")
    print("from training. Start at 20 completed projects, add five at a time,")
    print("and include the final available count.")
    print("At a stable checkpoint, at least 90% of proposal estimates for each")
    print("measure stay within 10% of that checkpoint at every later check,")
    print("with at least three later checks. Changes use a one-unit denominator")
    print("floor for estimates below one.")
    print("Completed projects | Largest 90th-percentile change at any later check")
    enough = None
    for index, count in enumerate(counts[:-CONFIRMATIONS]):
        baseline = forecasts[index]
        changes = np.abs(forecasts[index + 1:] - baseline) / np.maximum(baseline, 1)
        worst = np.quantile(changes, 0.9, axis=1, method="higher").max()
        print(f"{count:>18} | {worst:>6.1%}")
        if enough is None and worst <= TOLERANCE:
            enough = count
    if enough is None:
        print(f"No stable point confirmed with {len(history)} completed training projects.")
    else:
        print(f"Estimates first met this stability rule at {enough} completed projects.")
    print("This measures how much estimates move as history grows. Accuracy is a separate question.")


def main():
    projects = load_projects()
    goals = [name for name in projects if name.endswith(("+", "-"))]
    inputs = [name for name in projects if not name.endswith(("X", "+", "-"))]
    replay(projects, inputs, goals)
    stability(projects, inputs, goals)


if __name__ == "__main__":
    main()
