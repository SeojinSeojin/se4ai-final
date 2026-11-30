"""Quantify two associations in the NASA93 project records."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.utils import resample

from demo_nasa93_01_remember import load_customers


def compare(projects, target, focus, question, groups, lower, higher, unclear):
    known = projects.dropna(subset=[target, "Kloc+", "acap", "sced", "cplx", "rely"])
    ratings = known[["acap", "sced"]].assign(
        acap=known["acap"].eq("vh"), sced=known["sced"].eq("l")
    )
    inputs = ratings.assign(size=np.log(known["Kloc+"])).join(
        pd.get_dummies(known[["cplx", "rely"]], drop_first=True, dtype=float)
    )
    column = inputs.columns.get_loc(focus)
    x, y = inputs.to_numpy(dtype=float), np.log(known[target].to_numpy())
    model = LinearRegression()
    estimate = model.fit(x, y).coef_[column]

    random = np.random.RandomState(42)
    draws = []
    for _ in range(4000):
        rows = resample(np.arange(len(y)), stratify=x[:, column], random_state=random)
        draws.append(model.fit(x[rows], y[rows]).coef_[column])
    # Two 97.5% intervals allow for the two comparisons at an overall 5% level.
    low, high = np.percentile(draws, [1.25, 98.75])
    change, lo, hi = 100 * np.expm1([estimate, low, high])
    first = int(ratings[focus].sum())

    print(f"\n{question}")
    print(lower if high < 0 else higher if low > 0 else unclear)
    print(f"Compared {groups[0]} ({first} records) with {groups[1]} "
          f"({len(known) - first} records).")
    print(f"Adjusted difference: {change:+.1f}% "
          f"(97.5% confidence interval {lo:+.0f}% to {hi:+.0f}%).")


def main():
    projects = load_customers("nasa93dem.csv")
    for name in ("acap", "sced", "cplx", "rely"):
        projects[name] = projects[name].str.strip().replace("?", np.nan)

    print("NASA93 budget and quality checks")
    print("Both comparisons account for delivered code size, complexity and required")
    print("reliability. Each also accounts for the rating used in the other comparison.")
    compare(
        projects, "Effort-", "acap", "1. Do top-rated analysts need fewer staff-months?",
        ("very-high-rated analysts", "high- or nominal-rated analysts"),
        "Projects with top-rated analysts used fewer staff-months after adjustment.",
        "Projects with top-rated analysts used more staff-months after adjustment.",
        "The records give no clear evidence that top-rated analysts used less effort.",
    )
    # COCOMO II uses a low SCED rating for a compressed required schedule.
    compare(
        projects, "Defects-", "sced", "2. Does squeezing the schedule produce more bugs?",
        ("compressed schedules", "nominal schedules"),
        "Compressed schedules were associated with fewer expected defects.",
        "Compressed schedules were associated with more expected defects.",
        "The records give no clear evidence of a difference in expected defects.",
    )
    print("JPL experts supplied expected defect counts. Actual bugs at release")
    print("would need to be measured to answer the quality question directly.")
    print("\nThese historical comparisons cannot establish cause and effect.")


if __name__ == "__main__":
    main()
