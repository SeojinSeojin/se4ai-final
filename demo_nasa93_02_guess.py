"""Estimate effort and defects for a proposal with no project details yet."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor


def historical_estimate(projects, column):
    outcomes = pd.to_numeric(projects[column].str.strip().replace("?", np.nan))
    outcomes = outcomes.dropna()

    # No predictors are available for the proposed project.
    baseline = DummyRegressor(strategy="median")
    baseline.fit(np.zeros((len(outcomes), 1)), outcomes)
    median = baseline.predict([[0]])[0]
    lower, upper = outcomes.quantile([0.25, 0.75])
    return median, lower, upper, len(outcomes)


def main():
    data_path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    projects = pd.read_csv(data_path, dtype=str, skipinitialspace=True)
    effort, effort_low, effort_high, effort_count = historical_estimate(
        projects, "Effort-"
    )
    defects, defects_low, defects_high, defects_count = historical_estimate(
        projects, "Defects-"
    )

    print("With no details about the new project, use these NASA projects as a starting point.")
    print(
        f"Budget about {effort:,.0f} staff-months for a typical project. "
        f"The middle half of {effort_count} past effort totals fell between "
        f"{effort_low:,.0f} and {effort_high:,.0f} staff-months."
    )
    print(
        f"QA should plan for about {defects:,.0f} defects. "
        f"The middle half of {defects_count} past defect totals fell between "
        f"{defects_low:,.0f} and {defects_high:,.0f} defects."
    )
    print("Tester headcount also depends on the test schedule and workload per tester.")


if __name__ == "__main__":
    main()
