"""Check whether analyst ratings and schedule compression track delivery outcomes."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.utils import resample

from demo_nasa93_01_remember import DATA, MEASURES, RATINGS


def compare(projects, outcome, rating, level, reference, control, control_level, direction):
    size = "Kloc+"
    rows = projects.dropna(subset=[size, rating, control, outcome])
    rows = rows.loc[rows[rating].isin([level, reference]) &
                    rows[size].gt(0) & rows[outcome].gt(0)]
    exposed = rows[rating].eq(level)
    features = np.column_stack([
        exposed, np.log(rows[size]), rows[control].eq(control_level),
    ])
    response = np.log(rows[outcome])

    # Keep records with the same project ID together in each bootstrap draw.
    groups = list(rows.groupby("idX", dropna=False).indices.values())
    rng = np.random.RandomState(42)
    model = LinearRegression()
    estimate = model.fit(features, response).coef_[0]
    draws = []
    while len(draws) < 3000:
        indices = np.concatenate([groups[i] for i in resample(
            np.arange(len(groups)), random_state=rng
        )])
        if np.unique(features[indices, 0]).size == 2:
            draws.append(model.fit(features[indices], response.iloc[indices]).coef_[0])
    gap, low, high = np.expm1([estimate, *np.quantile(draws, [.025, .975])])

    print(f"  Compared {exposed.sum()} {RATINGS[level]} and "
          f"{(~exposed).sum()} {RATINGS[reference]} rating records.")
    print(f"  Estimated gap in {MEASURES[outcome].lower()}: {gap:+.0%} "
          f"(95% uncertainty range {low:+.0%} to {high:+.0%}).")
    if low <= 0 <= high:
        print(f"  The data leave room for both higher and lower {MEASURES[outcome].lower()}.")
    elif (high < 0 and direction < 0) or (low > 0 and direction > 0):
        print("  The data support the proposed association.")
    else:
        print("  The data point in the opposite direction.")


def main():
    projects = pd.read_csv(DATA, skipinitialspace=True, na_values="?")
    print("Do projects with top-rated analysts take fewer staff-months?")
    print("  Comparing very high with high analyst ratings at similar code size and schedule rating.")
    compare(projects, "Effort-", "acap", "vh", "h", "sced", "l", -1)
    print("  Other project differences could still explain the effort gap.")

    print("\nDo compressed schedules produce buggier software?")
    print("  Comparing compressed (low schedule rating) with nominal schedules at similar")
    print("  code size, accounting for whether the analyst rating is very high.")
    compare(projects, "Defects-", "sced", "l", "n", "acap", "vh", 1)
    print("  These figures are expert estimates of expected defects. Establishing what")
    print("  happened in shipped software would require measured defect counts.")
    print("  Data documentation: https://openscience.us/repo/effort/cocomo/nasa93.html")


if __name__ == "__main__":
    main()
