"""Estimate two adjusted associations in the NASA93dem project records."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.linear_model import LinearRegression


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
CONTROLS = ["cplx", "rely", "pcap", "pmat"]


def load_projects():
    projects = pd.read_csv(DATA, dtype=str)
    projects.columns = projects.columns.str.strip()
    projects = projects.loc[:, ~projects.columns.str.endswith("X")]
    for name in projects:
        values = projects[name].str.strip().replace("?", np.nan)
        projects[name] = pd.to_numeric(values) if name[0].isupper() else values
    return projects


def compare(projects, outcome, rating, exposed, reference, other_rating):
    columns = [outcome, "Kloc+", rating, other_rating, *CONTROLS]
    rows = projects.loc[projects[rating].isin([exposed, *reference]), columns].dropna()
    rows = rows.loc[(rows["Kloc+"] > 0) & (rows[outcome] > 0)]
    group = rows[rating].eq(exposed).to_numpy(dtype=float)
    print(f"  Projects compared: {int(group.sum())} vs. {int(len(group) - group.sum())}.")
    if np.unique(group).size < 2:
        print("  Both groups need usable project records for a comparison.")
        return None

    # Treat ratings as categories so that adjacent ratings need not have equal effects.
    controls = pd.get_dummies(rows[[other_rating, *CONTROLS]], drop_first=True, dtype=float)
    design = np.column_stack((np.ones(len(rows)), group, np.log(rows["Kloc+"]), controls))
    model = LinearRegression(fit_intercept=False).fit(design, np.log(rows[outcome]))
    dof = len(rows) - model.rank_
    if dof <= 0 or model.rank_ != design.shape[1]:
        print("  Too little independent information for an adjusted comparison.")
        return None

    # HC3 uncertainty allows project-to-project variation to differ with project size.
    inverse = np.linalg.pinv(design)
    leverage = np.einsum("ij,ji->i", design, inverse)
    if np.any(np.isclose(leverage, 1)):
        print("  Some project ratings are too rare for a reliable uncertainty estimate.")
        return None
    residuals = np.log(rows[outcome]) - model.predict(design)
    standard_error = np.linalg.norm(inverse[1] * residuals / (1 - leverage))
    estimate = model.coef_[1]
    margin = t.ppf(0.975, dof) * standard_error
    change, low, high = 100 * np.expm1([estimate, estimate - margin, estimate + margin])
    print(f"  Adjusted difference: {change:+.1f}% (95% interval {low:+.1f}% to {high:+.1f}%).")
    return low, high


def main():
    projects = load_projects()
    print(f"NASA93dem | {len(projects)} project records")
    print("Comparisons account for code size, complexity, reliability requirements,")
    print("programmer capability, process maturity, and the other rating in question.")
    print("Percentages compare typical outcomes on a proportional scale.\n")

    print("Do projects with top-rated analysts need less effort?")
    print("  Very high analyst capability vs. high or nominal. Effort is in staff-months.")
    effort = compare(projects, "Effort-", "acap", "vh", ("h", "n"), "sced")
    if effort is not None:
        low, high = effort
        if high < 0:
            print("  Yes, top-rated teams used less effort in this comparison.")
        elif low > 0:
            print("  Top-rated teams used more effort in this comparison.")
        else:
            print("  The evidence is inconclusive. The interval includes savings and extra effort.")

    print("\nDoes squeezing the schedule lead to more defects?")
    print("  Compressed required schedule (low) vs. nominal, using the file's defect counts.")
    defects = compare(projects, "Defects-", "sced", "l", ("n",), "acap")
    if defects is not None:
        low, high = defects
        if low > 0:
            print("  Compressed schedules are associated with more defects in this file.")
        elif high < 0:
            print("  Compressed schedules are associated with fewer defects in this file.")
        else:
            print("  The evidence is inconclusive. The interval includes fewer and more defects.")
    # The original archive describes actual effort as its outcome.
    # https://zenodo.org/records/268419
    print("  The original NASA93 archive documents actual effort. The provenance of")
    print("  the benchmark's defect counts as measured release defects is unverified.")
    print("\nThese historical comparisons cannot establish what a staffing or schedule change would cause.")


if __name__ == "__main__":
    main()
