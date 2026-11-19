"""Estimate effort and defects for a proposal with no project details yet."""

from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"


def estimate(projects, target):
    """Fit a median baseline using every available outcome for this target."""
    outcomes = projects[target].dropna()
    # With no proposal inputs, each project gets the same historical estimate.
    inputs = np.zeros((len(outcomes), 1))
    model = DummyRegressor(strategy="median").fit(inputs, outcomes)
    typical = model.predict([[0]])[0]
    lower, upper = outcomes.quantile([0.25, 0.75])
    return ceil(typical), lower, upper, len(outcomes)


def main():
    projects = pd.read_csv(DATA, sep=r"\s*,\s*", engine="python", na_values="?")
    effort, effort_low, effort_high, effort_count = estimate(projects, "Effort-")
    defects, defects_low, defects_high, defect_count = estimate(projects, "Defects-")

    print("No size estimate or project ratings were supplied. These planning figures")
    print("use the median of past NASA projects, rounded up to whole units.")
    print()
    print(f"Budget: Start with {effort:,} staff-months.")
    print(f"  The middle half of {effort_count} past effort totals ran from "
          f"{effort_low:,.1f} to {effort_high:,.1f} staff-months.")
    print(f"QA: Plan for about {defects:,} defects.")
    print(f"  The middle half of {defect_count} past defect counts ran from about "
          f"{defects_low:,.0f} to {defects_high:,.0f} defects.")
    print("  To turn that estimate into tester headcount, use your team's")
    print("  defect-handling capacity per tester over the planned QA window.")


if __name__ == "__main__":
    main()
