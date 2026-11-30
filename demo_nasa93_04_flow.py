"""Replay NASA93 proposals and track how much estimates move as history grows."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


TARGETS = ["Effort-", "Defects-"]
SIZE = "Kloc+"
WARMUP = 20
CHECK_EVERY = 5
STABILITY_TOLERANCE = 0.10
STABLE_CHECKS = 3


def load_projects():
    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    projects = pd.read_csv(path, dtype=str).apply(lambda column: column.str.strip())
    projects = projects.replace("?", np.nan)
    for name in projects:
        if name[0].isupper() or name == "idX":
            projects[name] = pd.to_numeric(projects[name])
    return projects.sort_values(["YearX", "idX"])


def estimate_model(features):
    numeric = [name for name in features if name[0].isupper() and name != SIZE]
    symbolic = [name for name in features if name[0].islower()]
    preprocessing = ColumnTransformer([
        ("size", make_pipeline(
            SimpleImputer(strategy="median"),
            FunctionTransformer(np.log1p),
            StandardScaler(),
        ), [SIZE]),
        ("numeric", make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
        ), numeric),
        ("symbolic", make_pipeline(
            SimpleImputer(strategy="constant", fill_value="missing"),
            OneHotEncoder(handle_unknown="ignore"),
        ), symbolic),
    ], sparse_threshold=0)
    return make_pipeline(
        preprocessing,
        TransformedTargetRegressor(regressor=Ridge(alpha=1), func=np.log1p,
                                   inverse_func=np.expm1),
    )


def fit_history(history, features):
    # Only completed projects with both measured outcomes can train this model.
    return estimate_model(features).fit(history[features], history[TARGETS])


def decision(estimates, typical, high):
    if np.any(estimates > high):
        return "REJECT", "staff effort or defects exceed the high threshold"
    if np.all(estimates <= typical):
        return "APPROVE", "both estimates are within typical historical levels"
    return "QUESTION", "staff effort or defects are above typical levels"


def predict(model, proposals):
    return np.maximum(model.predict(proposals), 0)


def print_decision(model, proposal, features, typical, high):
    estimates = predict(model, proposal[features])[0]
    effort, defects = estimates
    action, reason = decision(estimates, typical, high)
    project_id = int(proposal["idX"].iat[0])
    year = int(proposal["YearX"].iat[0])
    record = proposal.index[0] + 1
    print(f"Project {project_id:2d} ({year}, record {record:2d}) | {action:8} | "
          f"{effort:8,.1f} staff-months, {defects:8,.0f} defects | {reason}")


def report_changes(checks, probe_count):
    print(f"\nWhen do estimates settle? Fixed panel of {probe_count} proposals.")
    print("The panel's actual effort and defects were never used. "
          "Each check adds five completed projects.")
    print("Settled means every estimate on the panel moves by at most 10% "
          "at three successive checks.")
    run = 0
    settled_at = None
    for count, movement in checks:
        print(f"  {count:2d} completed projects | largest change {movement:6.1%}")
        if movement <= STABILITY_TOLERANCE:
            run += 1
            if run == STABLE_CHECKS:
                settled_at = count
        else:
            run = 0
            settled_at = None
    if settled_at is None:
        print("Still changing. This replay did not establish a stable history size.")
    else:
        print(f"Settled after {settled_at} completed projects and stayed within "
              "the limit through the latest check.")


def main():
    projects = load_projects()
    features = [name for name in projects if not name.endswith(("X", "+", "-"))]
    # Proposed size is a scope input, even though MOOT marks size as a goal.
    features.append(SIZE)
    # Hold out the latest years together so no panel year enters training.
    panel_start = projects["YearX"].quantile(0.80, interpolation="higher")
    panel = projects.loc[projects["YearX"] >= panel_start]
    arrivals = projects.loc[projects["YearX"] < panel_start]
    history = arrivals.iloc[:WARMUP].dropna(subset=TARGETS).copy()

    typical = history[TARGETS].median().to_numpy()
    high = history[TARGETS].quantile(0.75).to_numpy()
    print("NASA93 budget review | historical proposal replay")
    print("Proposals arrive by year, then by project ID within a year. "
          "The replay reveals each outcome after its decision.")
    print(f"The first {WARMUP} projects supply the starting history. "
          "Proposed size is treated as known at review time.")
    print("Budget and quality limits were not supplied. This demo uses fixed "
          "thresholds from the starting history.")
    print(f"  Typical (median)     {typical[0]:,.1f} staff-months, {typical[1]:,.0f} defects")
    print(f"  High (75th pct.)    {high[0]:,.1f} staff-months, {high[1]:,.0f} defects")
    print("Approve if both estimates are typical or lower. Reject if either "
          "exceeds its high threshold. Question the rest.\n")

    model = fit_history(history, features)
    previous = predict(model, panel[features])
    last_check = len(history)
    checks = []
    for position in range(WARMUP, len(arrivals)):
        proposal = arrivals.iloc[[position]]
        print_decision(model, proposal, features, typical, high)

        completed = proposal.dropna(subset=TARGETS)
        if not completed.empty:
            history = pd.concat([history, completed])
            model = fit_history(history, features)
        if len(history) - last_check == CHECK_EVERY:
            current = predict(model, panel[features])
            movement = np.max(np.abs(current - previous) / np.maximum(previous, 1))
            checks.append((len(history), movement))
            previous = current
            last_check = len(history)

    print("\nFinal proposals use the same completed-project history. "
          "Their outcomes are held back for the stability check.")
    for position in range(len(panel)):
        print_decision(model, panel.iloc[[position]], features, typical, high)

    report_changes(checks, len(panel))


if __name__ == "__main__":
    main()
