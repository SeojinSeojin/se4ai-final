"""Check whether analyst capability and schedule pressure track NASA93 outcomes."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.utils import resample

from demo_nasa93_01_remember import DEFECTS, EFFORT, SIZE


def compare(projects, rating, selected, target, groups, outcome):
    history = projects.dropna(subset=[rating, SIZE, target])
    group = history[rating].eq(selected).to_numpy()
    inputs = np.column_stack([group, np.log(history[SIZE])])
    outcomes = np.log(history[target])

    def difference(x, y):
        return 100 * np.expm1(LinearRegression().fit(x, y).coef_[0])

    estimate = difference(inputs, outcomes)
    rng = np.random.RandomState(42)
    draws = [
        difference(*resample(inputs, outcomes, stratify=group, random_state=rng))
        for _ in range(4000)
    ]
    low, high = np.quantile(draws, [0.025, 0.975])
    if low > 0 or high < 0:
        direction = "higher" if estimate > 0 else "lower"
        print(f"At the same delivered code size, {outcome} were {direction} "
              "in the first group.")
    else:
        print(f"At the same delivered code size, there was no clear difference "
              f"in {outcome}.")
    print(f"Compared {group.sum()} projects with {groups[0]} and "
          f"{(~group).sum()} with {groups[1]}.")
    print(f"Estimated difference in {outcome} for the first group: {estimate:+.1f}% "
          f"(95% confidence interval {low:+.1f}% to {high:+.1f}%).")


def main():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    projects = pd.read_csv(path, skipinitialspace=True, na_values="?")
    for rating in ("acap", "sced"):
        projects[rating] = projects[rating].str.strip().replace("?", np.nan)

    print("Do projects with top-rated analysts take fewer staff-months?")
    compare(projects, "acap", "vh", EFFORT,
            ("very high analyst ratings", "high or nominal analyst ratings"),
            "staff-months")

    print("\nDo projects on compressed schedules have more defects?")
    # In COCOMO, low SCED means a shorter required schedule than nominal.
    schedule = projects[projects["sced"].isin(["l", "n"])]
    compare(schedule, "sced", "l", DEFECTS,
            ("compressed schedules", "nominal schedules"), "defect counts")

    print("\nThe confidence intervals come from resampling historical projects. "
          "These comparisons account for delivered size. Other differences, such "
          "as project complexity, could explain the results, so the data alone "
          "cannot establish what a staffing or schedule change would cause.")


if __name__ == "__main__":
    main()
