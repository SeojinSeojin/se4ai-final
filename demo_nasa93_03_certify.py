"""Estimate two adjusted associations in the NASA93-dem project records."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
# Definitions: USC COCOMO II Model Definition Manual, sections 2.3.3 and 2.3.5.
# Dataset provenance: https://openscience.us/repo/effort/cocomo/nasa93.html
BOOTSTRAPS = 3000


def read_projects():
    projects = pd.read_csv(DATA, dtype=str)
    for name in projects:
        values = projects[name].str.strip().replace("?", np.nan)
        projects[name] = pd.to_numeric(values) if name[0].isupper() else values
    return projects.drop(columns=[name for name in projects if name.endswith("X")])


def compare(projects, outcome, rating, exposed, reference, controls, rng):
    """Fit a log-outcome model and resample projects for a 95% interval."""
    columns = [outcome, "Kloc+", rating, *controls]
    sample = projects.loc[projects[rating].isin([exposed, *reference]), columns].dropna()
    sample = sample.loc[(sample[outcome] > 0) & (sample["Kloc+"] > 0)]
    group = sample[rating].eq(exposed).to_numpy()
    ratings = pd.get_dummies(sample[controls], drop_first=True, dtype=float)
    design = np.column_stack([group, np.log(sample["Kloc+"]), ratings])
    log_outcome = np.log(sample[outcome].to_numpy())
    model = LinearRegression()

    def effect(x, y):
        return model.fit(x, y).coef_[0]

    estimate = effect(design, log_outcome)
    # Resample within rating groups to retain both sides of the comparison.
    exposed_rows = np.flatnonzero(group)
    reference_rows = np.flatnonzero(~group)
    draws = []
    for _ in range(BOOTSTRAPS):
        rows = np.concatenate([
            rng.choice(exposed_rows, len(exposed_rows), replace=True),
            rng.choice(reference_rows, len(reference_rows), replace=True),
        ])
        draws.append(effect(design[rows], log_outcome[rows]))
    lower, upper = np.percentile(draws, [2.5, 97.5])
    return 100 * np.expm1([estimate, lower, upper]), len(exposed_rows), len(reference_rows)


def report(result, groups, measure, lower_conclusion, higher_conclusion):
    (estimate, lower, upper), exposed_count, reference_count = result
    if upper < 0:
        print(lower_conclusion)
    elif lower > 0:
        print(higher_conclusion)
    else:
        print("The data leave room for both an increase and a decrease.")
    print(f"  {exposed_count} vs {reference_count} projects ({groups}).")
    print(f"  Estimated change in {measure}: {estimate:+.0f}% "
          f"(95% uncertainty interval {lower:+.0f}% to {upper:+.0f}%).")


def main():
    projects = read_projects()
    rng = np.random.default_rng(93)
    # Log size adjusts for scale. The rating controls account for complexity,
    # required reliability, programmer capability, and the other rating of interest.
    common_controls = ["cplx", "rely", "pcap"]
    effort = compare(projects, "Effort-", "acap", "vh", ["h", "n"],
                     [*common_controls, "sced"], rng)
    # At a fixed size, the percentage change in defect count is also the
    # percentage change in defects per thousand lines.
    defects = compare(projects, "Defects-", "sced", "l", ["n"],
                      [*common_controls, "acap"], rng)

    print(f"NASA93-dem contains {len(projects)} historical software projects.")
    print("The comparisons account for code size, complexity, required reliability,")
    print("programmer capability, and the other rating (schedule or analyst capability).")

    print("\nDo top-rated analysts use fewer staff-months?")
    report(effort, "very high vs high or nominal analyst capability", "staff-months",
           "Yes. Projects with top-rated analysts tended to use less effort.",
           "Projects with top-rated analysts tended to use more effort.")

    print("\nDoes squeezing the schedule lead to buggier software?")
    report(defects, "compressed vs nominal schedule", "expected defects at the same size",
           "Compressed schedules were associated with fewer expected defects.",
           "Compressed schedules were associated with more expected defects.")
    print("  The dataset archive says these are expert estimates of expected defects.")
    print("  Actual defect counts would be needed to answer what shipped.")
    print("\nThese are historical associations. The comparisons cannot establish what")
    print("would happen if Morgan changed staffing or schedule on a new project.")


if __name__ == "__main__":
    main()
