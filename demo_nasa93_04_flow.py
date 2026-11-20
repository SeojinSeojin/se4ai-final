"""Replay NASA software proposals with decisions and an estimate stability check."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
GOALS = ["Kloc+", "Effort-", "Defects-"]
STABILITY_LIMIT = 0.10
REQUIRED_UPDATES = 3


def read_projects():
    projects = pd.read_csv(DATA, skipinitialspace=True, dtype=str)
    for name in projects:
        values = projects[name].str.strip().replace("?", np.nan)
        projects[name] = pd.to_numeric(values) if name[0].isupper() else values
    return projects.sort_values("YearX", kind="stable").reset_index(drop=True)


def fit_estimator(history, features):
    numeric = [name for name in features if name[0].isupper()]
    symbolic = [name for name in features if name[0].islower()]
    preprocessing = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), numeric),
        ("symbolic", make_pipeline(
            SimpleImputer(strategy="constant", fill_value="missing"),
            OneHotEncoder(handle_unknown="ignore"),
        ), symbolic),
    ])
    estimator = make_pipeline(
        preprocessing, RandomForestRegressor(n_estimators=200, random_state=93)
    )
    labeled = history.dropna(subset=GOALS)
    # Log targets keep a very large project from dominating the fit.
    return estimator.fit(labeled[features], np.log1p(labeled[GOALS]))


def burdens(estimates):
    # A larger delivery earns more room in the budget and defect allowance.
    return estimates[:, 1:] / np.maximum(estimates[:, :1], 1)


def decision(rates, lower, upper):
    labels = np.array(["staff-months", "defects"])
    if (rates > upper).any():
        return "REJECT", "high " + " and ".join(labels[rates > upper]) + " per thousand lines"
    if (rates > lower).any():
        return "QUESTION", "review " + " and ".join(labels[rates > lower]) + " per thousand lines"
    return "APPROVE", "both estimates are within the approval limits for this size"


def main():
    projects = read_projects()
    features = [name for name in projects if not name.endswith(("X", "+", "-"))]
    initial = projects[projects["YearX"] <= 1978]
    reference = initial.iloc[::3]
    history = initial.drop(reference.index)
    thresholds = burdens(history[GOALS].dropna().to_numpy())
    lower, upper = np.quantile(thresholds, [0.5, 0.8], axis=0)
    estimator = fit_estimator(history, features)
    previous = np.expm1(estimator.predict(reference[features]))

    print("NASA software budget desk | Historical proposal replay")
    print(f"Started with {len(initial)} projects through 1978, including "
          f"{len(reference)} held aside to check estimate stability.")
    print("Each proposal gets a decision on arrival using prior-year records. "
          "The replay assumes outcomes become available after each year.")
    print("The demo uses predicted delivery size to set the staff-month and defect allowances.")
    print(f"Per thousand lines, approve when both estimates are at or below "
          f"{lower[0]:.1f} staff-months and {lower[1]:.1f} defects.")
    print(f"Reject if either exceeds {upper[0]:.1f} staff-months or "
          f"{upper[1]:.1f} defects. Question the rest.")
    print("These example limits use the starting training projects' median and 80th percentile.")
    print()

    checks = []
    streak = 0
    stable_at = None
    for year, batch in projects[projects["YearX"] > 1978].groupby("YearX"):
        estimates = np.expm1(estimator.predict(batch[features]))
        for project_id, (size, effort, defects), rates in zip(
            batch["idX"], estimates, burdens(estimates)
        ):
            action, reason = decision(rates, lower, upper)
            print(f"{year} | Proposal {project_id:>2} | {action} | "
                  f"{effort:,.0f} staff-months, {defects:,.0f} defects, "
                  f"{size:,.1f} thousand lines. {reason.capitalize()}.")

        history = pd.concat([history, batch])
        estimator = fit_estimator(history, features)
        current = np.expm1(estimator.predict(reference[features]))
        change = np.abs(current - previous) / np.maximum(np.abs(previous), 1.0)
        largest = change.max(axis=0)
        fitted_count = len(history.dropna(subset=GOALS))
        checks.append((year, fitted_count, largest))
        previous = current

        if (largest <= STABILITY_LIMIT).all():
            streak += 1
            if streak == REQUIRED_UPDATES:
                stable_at = year, fitted_count
        else:
            streak = 0
            stable_at = None

    print("\nWhen are there enough completed projects?")
    print(f"Call estimates steady once the same {len(reference)} held-out proposals "
          f"each move by at most {STABILITY_LIMIT:.0%} on all three estimates for "
          f"{REQUIRED_UPDATES} updates in a row. Changes use a one-unit denominator floor.")
    print("Year | Completed projects used for training | Largest change in size, effort, defects")
    for year, count, largest in checks:
        changes = ", ".join(f"{value:.1%}" for value in largest)
        print(f"{year} | {count:>2} | {changes}")
    if stable_at is not None:
        year, count = stable_at
        print(f"The estimates met the stability rule after {count} completed training "
              f"projects in {year} and stayed within the limit through the end of the replay.")
    else:
        print(f"The estimates had yet to settle by the end of the replay, after "
              f"{checks[-1][1]} completed training projects. "
              f"The last run within the limit lasted {streak} update(s).")


if __name__ == "__main__":
    main()
