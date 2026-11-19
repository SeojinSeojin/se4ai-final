"""Give initial planning estimates when the proposed project has no profile."""

from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor


DATA_PATH = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
PLANNING_PERCENTILE = 0.8


def forecast(outcomes, quantile):
    """Fit a historical quantile using rows with a known outcome."""
    known = outcomes.dropna()
    # The proposal has no known predictors, so every project gets the same estimate.
    model = DummyRegressor(strategy="quantile", quantile=quantile)
    model.fit(np.zeros((len(known), 1)), known)
    return ceil(model.predict([[0]])[0]), len(known)


def main():
    history = pd.read_csv(DATA_PATH, skipinitialspace=True, na_values="?")
    typical_effort, _ = forecast(history["Effort-"], 0.5)
    budget, effort_count = forecast(history["Effort-"], PLANNING_PERCENTILE)
    defects, defect_count = forecast(history["Defects-"], 0.5)
    qa_capacity, _ = forecast(history["Defects-"], PLANNING_PERCENTILE)

    print(
        "These are preliminary estimates. With no project details, the forecast "
        "assumes the proposal is comparable to the projects in the NASA93 data."
    )
    print(
        f"Budget about {budget:,} staff-months. The typical project used "
        f"{typical_effort:,} staff-months, and about 80% of the {effort_count} "
        "historical projects were at or below the suggested budget."
    )
    print(
        f"QA should expect about {defects:,} defects as a typical workload. "
        f"For extra capacity, plan for up to about {qa_capacity:,} defects, "
        f"the level at or below which about 80% of the {defect_count} projects fell."
    )
    print(
        "To turn that workload into a tester count, use your team's defect "
        "handling rate and the time available for testing."
    )


if __name__ == "__main__":
    main()
