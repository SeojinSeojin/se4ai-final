"""Check two claims about effort and defects in historical NASA projects."""

import numpy as np
from sklearn.linear_model import LinearRegression

from demo_nasa93_01_remember import GOALS, load_customers


def check_claim(projects, rating, level, target, expected_sign):
    size = GOALS[0]
    known = projects[[rating, size, "cplx", target]].dropna()
    group = known[rating].eq(level)
    complexity = known["cplx"].str.get_dummies().iloc[:, 1:]
    features = np.column_stack([group, np.log(known[size]), complexity])
    outcome = np.log(known[target]).to_numpy()
    model = LinearRegression()

    def estimate(rows):
        model.fit(features[rows], outcome[rows])
        return 100 * np.expm1(model.coef_[0])

    rows = np.arange(len(known))
    effect = estimate(rows)
    # Resample projects within rating groups to keep both groups represented.
    rng = np.random.default_rng(42)
    selected, comparison = rows[group], rows[~group]
    draws = [
        estimate(np.concatenate([rng.choice(part, len(part)) for part in
                                 (selected, comparison)]))
        for _ in range(3000)
    ]
    low, high = np.percentile(draws, [2.5, 97.5])

    if min(low * expected_sign, high * expected_sign) > 0:
        print("Yes, the historical comparison supports that pattern.")
    elif max(low * expected_sign, high * expected_sign) < 0:
        print("The historical comparison points in the opposite direction.")
    else:
        print("The historical comparison is inconclusive.")
    print(f"Compared {len(selected)} projects in the first group with "
          f"{len(comparison)} in the second.")
    print(f"At comparable software size and rated complexity, the estimated difference "
          f"was {effect:+.0f}% (95% bootstrap interval {low:+.0f}% to {high:+.0f}%).")


def main():
    projects = load_customers("nasa93dem.csv")
    for rating in ("acap", "sced", "cplx"):
        projects[rating] = projects[rating].str.strip().replace({"?": np.nan, "": np.nan})
    _, effort, defects = GOALS

    print("1. Do projects with top-rated analysts use fewer staff-months?")
    print("Comparing very high analyst capability with high or nominal capability.")
    check_claim(projects, "acap", "vh", effort, -1)

    print("\n2. Do compressed schedules come with more defects?")
    print("Comparing low schedule ratings (compressed) with nominal schedules.")
    check_claim(projects, "sced", "l", defects, 1)
    print("\nThese comparisons show historical associations. Other differences between "
          "projects could explain the results.")
    print("The CSV gives defect counts without saying how they were obtained or "
          "whether they were found after release.")


if __name__ == "__main__":
    main()
