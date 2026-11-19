"""Replay software proposals and check estimate stability on NASA93."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder


SIZE = "Kloc+"
OUTCOMES = ["Effort-", "Defects-"]
REPLAY_COUNT = 12
LIMITS_PER_KLOC = np.array([25, 40])
DECISION_MARGIN = 0.15
STABILITY_TOLERANCE = 0.10
STABLE_UPDATES = 2


def load_projects():
    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    projects = pd.read_csv(path, dtype=str, keep_default_na=False)
    for name in projects:
        values = projects[name].str.strip().replace("?", np.nan)
        projects[name] = (
            pd.to_numeric(values, errors="raise") if name[0].isupper() else values
        )
    return projects


def estimate(history, proposals, features):
    numeric = [name for name in features if name[0].isupper()]
    symbolic = [name for name in features if not name[0].isupper()]
    inputs = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), numeric),
        ("symbolic", OneHotEncoder(handle_unknown="ignore"), symbolic),
    ])
    # Fit in log space so the biggest projects do not dominate both outcomes.
    model = make_pipeline(
        inputs,
        RandomForestRegressor(n_estimators=200, min_samples_leaf=3, random_state=42),
    )
    completed = history.dropna(subset=OUTCOMES)
    model.fit(completed[features], np.log1p(completed[OUTCOMES]))
    return np.expm1(model.predict(proposals[features]))


def decision(prediction, limits):
    ratios = prediction / limits
    if (ratios > 1 + DECISION_MARGIN).any():
        return "REJECT", "at least one estimate is more than 15% over its limit"
    if (ratios < 1 - DECISION_MARGIN).all():
        return "APPROVE", "both estimates are more than 15% below their limits"
    return "QUESTION", "an estimate is close enough to its limit to review"


def replay(projects, history, proposals, features):
    print("Proposal decisions")
    print("Demo limits per thousand lines of planned code: "
          "25 staff-months and 40 defects. Replace these assumptions with program limits.")
    print("Size is treated as planned scope. This historical replay uses recorded size as its proxy.")
    print("Each decision uses only earlier projects in file order. The replay reveals "
          "each outcome before the next proposal.")
    for count, (index, proposal) in enumerate(proposals.iterrows(), start=len(history)):
        size = proposal[SIZE]
        project = proposal["idX"]
        if pd.isna(size) or size <= 0:
            print(f"  Project {project}: QUESTION — confirm planned code size.")
            continue
        earlier = projects.iloc[:count]
        prediction = estimate(earlier, proposals.loc[[index]], features)[0]
        limits = size * LIMITS_PER_KLOC
        verdict, reason = decision(prediction, limits)
        print(f"  Project {project}: {verdict} — {prediction[0]:,.0f} staff-months "
              f"(limit {limits[0]:,.0f}), {prediction[1]:,.0f} defects "
              f"(limit {limits[1]:,.0f}). {reason.capitalize()}.")


def check_stability(history, probes, features):
    print("\nWhen estimates settle")
    print("I keep the same 12 proposals out of training throughout this check. "
          "For each outcome, I track the 90th-percentile change across those proposals.")
    print("I call the estimates settled when both changes stay at or below 10% "
          "for two consecutive updates. Changes are relative to the previous estimate.")
    previous = None
    consecutive = 0
    settled_at = None
    checkpoints = sorted(set(range(21, len(history) + 1, 10)) | {len(history)})
    for count in checkpoints:
        current = estimate(history.iloc[:count], probes, features)
        if previous is None:
            print(f"  {count} past projects: starting estimates.")
        else:
            changes = np.abs(current - previous) / np.maximum(previous, 1)
            effort_change, defect_change = np.quantile(changes, 0.90, axis=0)
            print(f"  {count} past projects: effort changed {effort_change:.1%}, "
                  f"defects changed {defect_change:.1%}.")
            if max(effort_change, defect_change) <= STABILITY_TOLERANCE:
                consecutive += 1
                if consecutive == STABLE_UPDATES:
                    settled_at = count
            else:
                consecutive = 0
                settled_at = None
        previous = current
    if settled_at is None:
        print(f"  Keep collecting completed projects. At {len(history)} past projects, "
              "the estimates have yet to settle by this rule.")
    else:
        print(f"  Estimates met the rule at {settled_at} past projects "
              f"and held through the final check at {len(history)}.")
    errors = (probes[OUTCOMES] - current).abs().median()
    print(f"  At the final checkpoint, the median miss on the held-out projects "
          f"was {errors.iloc[0]:,.0f} staff-months and {errors.iloc[1]:,.0f} defects.")


def main():
    projects = load_projects()
    # Planned size is a known input at decision time, even though MOOT marks it
    # as a goal. The other goal values and ignored columns stay out of the model.
    features = [name for name in projects if not name.endswith(("+", "-", "X"))]
    features.append(SIZE)
    history = projects.iloc[:-REPLAY_COUNT]
    proposals = projects.iloc[-REPLAY_COUNT:]
    replay(projects, history, proposals, features)
    check_stability(history, proposals, features)


if __name__ == "__main__":
    main()
