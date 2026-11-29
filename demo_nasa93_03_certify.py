"""Assess two project-planning claims using the NASA93dem records."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
PROVENANCE = (
    "https://citeseerx.ist.psu.edu/document"
    "?doi=1fe37253b10eb6cb2522e24ed5a3484ac0211dd1&repid=rep1&type=pdf"
)


def compare(data, outcome, rating, selected, reference, controls):
    """Fit a log-outcome regression and bootstrap projects within each group."""
    columns = [outcome, rating, "Kloc+", *controls]
    rows = data.loc[data[rating].isin([selected, *reference]), columns].dropna()
    exposed = rows[rating].eq(selected).to_numpy()
    groups = [np.flatnonzero(exposed), np.flatnonzero(~exposed)]

    # Treat adjustment ratings as categories. Code size is an adjustment
    # variable even though MOOT also marks it as a maximization objective.
    indicators = pd.get_dummies(rows[controls], drop_first=True, dtype=float)
    predictors = np.column_stack((exposed, np.log(rows["Kloc+"]), indicators))
    log_outcome = np.log(rows[outcome].to_numpy())

    model = LinearRegression()
    estimate = model.fit(predictors, log_outcome).coef_[0]
    rng = np.random.default_rng(93)
    bootstrap = np.empty(4000)
    for i in range(len(bootstrap)):
        sample = np.concatenate([
            rng.choice(group, len(group), replace=True) for group in groups
        ])
        bootstrap[i] = model.fit(predictors[sample], log_outcome[sample]).coef_[0]

    low, high = np.quantile(bootstrap, [0.025, 0.975])
    return [len(group) for group in groups], 100 * np.expm1([estimate, low, high])


def difference(percent):
    direction = "higher" if percent >= 0 else "lower"
    return f"{abs(percent):.1f}% {direction}"


def report(groups, result, labels, outcome):
    estimate, low, high = result
    print(f"  Compared {groups[0]} {labels[0]} with {groups[1]} {labels[1]}.")
    print(f"  Adjusted {outcome} was {difference(estimate)} in the first group.")
    print(f"  95% bootstrap range: {difference(low)} to {difference(high)}.")


def main():
    data = pd.read_csv(DATA, skipinitialspace=True, na_values="?",
        usecols=lambda name: not name.endswith("X")
    )
    common_controls = ["cplx", "rely", "pcap"]

    print("1. Do projects with top-rated analysts take less effort?")
    groups, result = compare(
        data, "Effort-", "acap", "vh", ["h", "n"], [*common_controls, "sced"]
    )
    report(groups, result, ("very-high-rated projects", "high- or nominal-rated projects"),
           "effort in staff-months")
    if result[2] < 0:
        print("  The records support a link between top analyst ratings and lower effort.")
    elif result[1] > 0:
        print("  The records point toward higher effort for the top-rated group.")
    else:
        print("  The range includes no difference, so the records give no clear answer.")
    print("  Analyst ratings were observational, so the staffing savings are uncertain.")

    print("\n2. Does squeezing the schedule produce buggier software?")
    groups, result = compare(
        data, "Defects-", "sced", "l", ["n"], [*common_controls, "acap"]
    )
    report(groups, result, ("compressed-schedule projects", "nominal-schedule projects"),
           "estimated defect count")
    print("  COQUALMO generated these counts. Whether compression increases bugs in")
    print("  shipped software remains unresolved by these records.")
    print(f"  Dataset provenance: {PROVENANCE}")

    print("\nBoth comparisons adjust for code size, complexity, required reliability, and")
    print("programmer capability. The effort comparison also adjusts for schedule rating,")
    print("and the defect comparison also adjusts for analyst rating. Percent differences")
    print("compare geometric means. The ranges reflect sampling uncertainty across projects.")


if __name__ == "__main__":
    main()
