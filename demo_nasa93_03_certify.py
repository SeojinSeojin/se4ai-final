"""Check two project-planning claims against the NASA93dem records."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.linear_model import LinearRegression


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE = "Kloc+"
EFFORT = "Effort-"
DEFECTS = "Defects-"
CONTROLS = ["cplx", "rely"]


def load_projects():
    projects = pd.read_csv(DATA, dtype=str)
    projects.columns = projects.columns.str.strip()
    projects = projects.loc[:, ~projects.columns.str.endswith("X")].copy()
    for column in projects:
        values = projects[column].str.strip().replace({"?": np.nan, "": np.nan})
        projects[column] = pd.to_numeric(values) if column[0].isupper() else values
    return projects


def report(projects, outcome, exposure, reference, other_rating, expected_sign,
           group, comparison, measure):
    rows = projects.dropna(subset=[outcome, SIZE, exposure, other_rating, *CONTROLS])
    rows = rows.loc[(rows[SIZE] > 0) & (rows[outcome] > 0)]
    exposed = rows[exposure].eq(reference)
    print(f"Compared {exposed.sum()} {group} with {(~exposed).sum()} {comparison}.")
    if exposed.nunique() < 2:
        print("The file has too few rating groups to estimate a difference.")
        return

    ratings = pd.get_dummies(rows[[*CONTROLS, other_rating]], drop_first=True)
    design = np.column_stack([
        exposed.to_numpy(dtype=float), np.log(rows[SIZE]), ratings.to_numpy(dtype=float)
    ])
    response = np.log(rows[outcome].to_numpy())
    if outcome == DEFECTS:
        response -= np.log(rows[SIZE])
    model = LinearRegression().fit(design, response)

    # HC3 standard errors allow residual variance to differ across projects.
    matrix = np.column_stack([np.ones(len(rows)), design])
    inverse = np.linalg.pinv(matrix)
    leverage = np.einsum("ij,ji->i", matrix, inverse)
    degrees = len(rows) - np.linalg.matrix_rank(matrix)
    if degrees <= 0 or np.any(np.isclose(leverage, 1)):
        print("There is too little overlap across project ratings to quantify uncertainty.")
        return
    residuals = response - model.predict(design)
    standard_error = np.linalg.norm(inverse[1] * residuals / (1 - leverage))
    estimate = model.coef_[0]

    # Two 97.5% intervals give at least 95% joint coverage by Bonferroni.
    margin = t.ppf(0.9875, degrees) * standard_error
    change, low, high = 100 * np.expm1([estimate, estimate - margin, estimate + margin])
    if low > 0 or high < 0:
        if estimate * expected_sign > 0:
            print("The records support the expected link.")
        else:
            print("The difference in these records goes in the opposite direction.")
    else:
        print("The records do not show a clear difference.")
    print(f"Estimated difference in {measure} for {group}: {change:+.1f}% "
          f"(97.5% uncertainty interval {low:+.1f}% to {high:+.1f}%).")


def main():
    projects = load_projects()
    print(f"NASA93dem project review ({len(projects)} records)")
    print("The comparisons account for code size, complexity, reliability requirements, "
          "and the other rating (schedule or analyst capability).\n")
    print("Do projects with top-rated analysts take fewer staff-months?")
    report(projects, EFFORT, "acap", "vh", "sced", -1,
           "projects rated very high", "projects rated below very high", "staff-months")

    print("\nAre projects with squeezed schedules buggier?")
    print("A low required-schedule rating means a compressed schedule. "
          "The comparison group here has nominal schedules.")
    report(projects[projects["sced"].isin(["l", "n"])], DEFECTS, "sced", "l", "acap", 1,
           "compressed projects", "nominal-schedule projects",
           "defects per thousand lines")

    print("\nThe ratings come from project records. These comparisons cannot tell "
          "you what would happen if you changed a project's staffing or deadline. "
          "The CSV also leaves open how the defect counts were obtained.")


if __name__ == "__main__":
    main()
