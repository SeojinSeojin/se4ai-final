"""Estimate two adjusted associations in the NASA93 demonstration data."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
BOOTSTRAPS = 4000


def read_moot():
    data = pd.read_csv(DATA, dtype=str)
    for column in data:
        values = data[column].str.strip().replace("?", np.nan)
        data[column] = pd.to_numeric(values) if column[0].isupper() else values
    return data


def estimate(data, outcome, exposure, comparison, controls):
    rows = data.dropna(subset=[outcome, exposure, "Kloc+", *controls])
    rows = rows.loc[(rows[outcome] > 0) & (rows["Kloc+"] > 0)]
    exposed = rows[exposure].eq(comparison).to_numpy()
    categories = pd.get_dummies(rows[controls], drop_first=True, dtype=float)
    features = np.column_stack(
        [exposed, np.log(rows["Kloc+"]), categories.to_numpy()]
    )
    response = np.log(rows[outcome].to_numpy())

    model = LinearRegression()
    effect = model.fit(features, response).coef_[0]
    # Keep rows sharing a recorded project ID together when resampling.
    # A missing ID, if present, is treated as its own group.
    ids = rows["idX"].astype(object).where(rows["idX"].notna(), rows.index.map(str))
    groups = list(rows.groupby(ids, sort=False).indices.values())
    rng = np.random.default_rng(93)
    draws = []
    for _ in range(BOOTSTRAPS):
        sample = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        if np.unique(exposed[sample]).size == 2:
            draws.append(model.fit(features[sample], response[sample]).coef_[0])

    low, high = np.quantile(draws, [0.025, 0.975])
    return np.expm1([effect, low, high]) * 100, int(exposed.sum()), len(rows)


def change(percent):
    return f"{abs(percent):.0f}% {'higher' if percent > 0 else 'lower'}"


def report(question, outcome_label, group, baseline, estimate_result, expected_sign, conclusion):
    (effect, low, high), count, total = estimate_result
    print(f"\n{question}")
    print(f"  Compared {count} {group} projects with {total - count} {baseline} projects.")
    print(f"  Estimated {outcome_label}: {change(effect)}.")
    print(f"  95% bootstrap interval: {change(low)} to {change(high)}.")
    if (expected_sign < 0 and high < 0) or (expected_sign > 0 and low > 0):
        print(f"  {conclusion}")
    elif low > 0 or high < 0:
        print("  The data point in the opposite direction from the claim.")
    else:
        print("  The data leave room for both an increase and a decrease.")


def main():
    data = read_moot()
    # Use the top observed analyst rating and the nominal schedule as benchmarks.
    analyst = estimate(data, "Effort-", "acap", "vh", ["cplx", "pcap", "sced"])
    schedule = estimate(data, "Defects-", "sced", "l", ["cplx", "acap", "pcap"])

    print("NASA93 demonstration data")
    print("Both comparisons account for code size, software complexity, and programmer capability.")
    print("The effort comparison also accounts for schedule rating, and the defect")
    print("comparison accounts for analyst rating.")
    report(
        "Do projects with top-rated analysts use less effort?",
        "effort in staff-months", "very-high-rated analyst", "high- or nominal-rated analyst",
        analyst, -1, "Projects with top-rated analysts tended to use less effort.",
    )
    report(
        "Do projects with compressed schedules have more defects?",
        "defect count at the same code size", "compressed-schedule", "nominal-schedule",
        schedule, 1, "Projects with compressed schedules tended to have more defects.",
    )
    print("\nThese comparisons show associations in this dataset. They cannot establish")
    print("what would happen if you changed staffing or shortened a project's schedule.")


if __name__ == "__main__":
    main()
