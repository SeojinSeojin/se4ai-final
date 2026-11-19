"""Check whether analyst and schedule ratings are linked to project outcomes."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.utils import resample

from demo_nasa93_01_remember import BUGS, DATA, EFFORT, RATINGS, SIZE


def report(projects, rating, level, outcome, question, groups, unit):
    records = projects[[rating, SIZE, outcome]].dropna()
    records = records[(records[SIZE] > 0) & (records[outcome] > 0)]
    in_group = records[rating].eq(level).to_numpy()
    inputs = np.column_stack([np.log(records[SIZE]), in_group])
    results = np.log(records[outcome]).to_numpy()

    def difference(x, y):
        coefficient = LinearRegression().fit(x, y).coef_[1]
        return 100 * np.expm1(coefficient)

    estimate = difference(inputs, results)
    rng = np.random.RandomState(42)
    samples = [
        difference(*resample(inputs, results, stratify=in_group, random_state=rng))
        for _ in range(4000)
    ]
    # Bonferroni-adjust the two intervals for 95% joint confidence.
    low, high = np.quantile(samples, [0.0125, 0.9875])
    print(question)
    if high < 0:
        print(f"  The records show lower {unit} for {groups[0]} at the same code size.")
    elif low > 0:
        print(f"  The records show higher {unit} for {groups[0]} at the same code size.")
    else:
        print(f"  The records give no clear evidence of a difference in {unit} at the same code size.")
    count = in_group.sum()
    print(f"  Compared {count} records for {groups[0]} with "
          f"{len(records) - count} for {groups[1]}.")
    print(f"  Estimated difference {estimate:+.0f}% "
          f"(uncertainty range {low:+.0f}% to {high:+.0f}%).")


def main():
    projects = pd.read_csv(DATA, na_values="?", skipinitialspace=True)
    for rating in ["acap", "sced"]:
        projects[rating] = projects[rating].str.strip().replace("?", np.nan)
    report(projects, "acap", "vh", EFFORT,
           "Do projects with top-rated analysts take less effort?",
           (f"projects with {RATINGS['vh']}-rated analysts", "all other analyst ratings"),
           "staff-months")
    print()
    report(projects, "sced", "l", BUGS,
           "Do projects with squeezed schedules have more defects?",
           ("projects with low schedule allowance", "projects with nominal schedule allowance"),
           "recorded defect counts")
    print("\nThe ranges account for asking both questions and use 95% joint confidence.")
    print("The comparisons account for code size. Other project differences could help")
    print("explain the results, so these records alone cannot establish cause and effect.")


if __name__ == "__main__":
    main()
