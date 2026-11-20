"""Compare analyst capability and schedule pressure in the NASA93 demo data."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.linear_model import LinearRegression

DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE = "Kloc+"
RATING = {name: level for level, name in enumerate(("vl", "l", "n", "h", "vh", "xh"))}
PROVENANCE = (
    "https://citeseerx.ist.psu.edu/document?doi=1fe37253b10eb6cb2522e24ed5a3484ac0211dd1"
    "&repid=rep1&type=pdf"
)


def load_projects():
    """Read MOOT fields, preserving symbolic ratings as categories."""
    projects = pd.read_csv(DATA, dtype=str).rename(columns=str.strip)
    projects = projects.loc[:, ~projects.columns.str.endswith("X")].copy()
    for name in projects:
        values = projects[name].str.strip().replace("?", np.nan)
        projects[name] = pd.to_numeric(values) if name[0].isupper() else values
    return projects


def compare(projects, outcome, driver, target, reference, controls):
    """Estimate an adjusted percentage difference with an HC3 interval."""
    columns = [outcome, SIZE, driver, "cplx", "rely", *controls]
    rows = projects.loc[projects[driver].isin([target, *reference]), columns].dropna()
    rows = rows.loc[(rows[SIZE] > 0) & (rows[outcome] > 0)]
    sizes = rows.groupby(rows[driver].eq(target))[SIZE].agg(["min", "max"])
    if len(sizes) != 2:
        print("There are too few usable projects to compare the two groups.")
        return None

    # Compare projects within the size range represented in both groups.
    rows = rows.loc[rows[SIZE].between(sizes["min"].max(), sizes["max"].min())]
    exposed = rows[driver].eq(target)
    print(f"Compared {exposed.sum()} versus {(~exposed).sum()} projects "
          "within the shared software-size range.")
    if exposed.nunique() < 2:
        print("The groups have insufficient overlap in software size.")
        return None

    # Use ordered rating steps for complexity and reliability to avoid fitting
    # separate effects for levels represented by only one project.
    ratings = rows[["cplx", "rely"]].apply(lambda column: column.map(RATING))
    categories = pd.get_dummies(rows[list(controls)], drop_first=True, dtype=float)
    design = np.column_stack(
        [np.ones(len(rows)), exposed, np.log(rows[SIZE]), ratings, categories]
    )
    response = np.log(rows[outcome].to_numpy())
    rank = np.linalg.matrix_rank(design)
    if rank < design.shape[1] or len(rows) <= rank:
        print("There are too few independent comparisons for this adjustment.")
        return None

    model = LinearRegression(fit_intercept=False).fit(design, response)
    # HC3 allows unequal residual variance and downweights high-leverage evidence.
    inverse = np.linalg.pinv(design)
    leverage = np.einsum("ij,ji->i", design, inverse)
    if np.any(np.isclose(leverage, 1)):
        print("Some project profiles have too little replication to estimate uncertainty.")
        return None
    residuals = response - model.predict(design)
    standard_error = np.linalg.norm(inverse[1] * residuals / (1 - leverage))
    coefficient = model.coef_[1]
    margin = t.ppf(0.975, len(rows) - rank) * standard_error
    estimate, low, high = 100 * np.expm1(
        [coefficient, coefficient - margin, coefficient + margin]
    )
    return estimate, low, high


def describe(result, outcome):
    estimate, low, high = result
    direction = "lower" if estimate < 0 else "higher"
    print(f"The adjusted estimate is {abs(estimate):.1f}% {direction} {outcome} "
          f"(95% confidence interval {low:+.1f}% to {high:+.1f}%).")


def main():
    projects = load_projects()
    print("1. Do top-rated analysts need less effort?")
    print("Very-high analyst capability versus high or nominal, accounting for "
          "software size, complexity, reliability requirements, and schedule rating.")
    effort = compare(projects, "Effort-", "acap", "vh", ("h", "n"),
                     ("sced",))
    if effort is not None:
        describe(effort, "effort in staff-months")
        if effort[2] < 0:
            print("The records support a link with lower effort after those adjustments.")
        elif effort[1] > 0:
            print("The records point toward higher effort after those adjustments.")
        else:
            print("The range includes no difference. These projects leave the effort "
                  "savings uncertain.")
    print("Staffing was observational, so the comparison cannot establish what a "
          "staffing change would save on a new project.")

    print("\n2. Does squeezing the schedule produce buggier software?")
    print("Compressed versus nominal schedule, accounting for software size, "
          "complexity, reliability requirements, and analyst capability.")
    defects = compare(projects, "Defects-", "sced", "l", ("n",),
                      ("acap",))
    if defects is not None:
        describe(defects, "modeled defects")
        if defects[1] <= 0 <= defects[2]:
            print("Even the modeled comparison leaves the direction uncertain.")
    print("The defect counts were generated by COQUALMO. This dataset cannot establish "
          "whether schedule compression increases bugs in shipped software.")
    print(f"Data provenance (section 4 of Case-Based Reasoning vs Parametric Models)\n{PROVENANCE}")


if __name__ == "__main__":
    main()
