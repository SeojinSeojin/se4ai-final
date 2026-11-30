"""Compare NASA project outcomes at the same software size."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from demo_nasa93_01_remember import NASA_DATA, load_customers


def compare(projects, rating, levels, target, question, groups, outcome):
    data = projects[[rating, "Kloc", target]].copy()
    data[rating] = data[rating].str.strip()
    data[["Kloc", target]] = data[["Kloc", target]].apply(pd.to_numeric, errors="coerce")
    data = data.loc[data[rating].isin(levels) & data["Kloc"].gt(0) & data[target].gt(0)]
    exposed = data[rating].eq(levels[0]).to_numpy()
    first, rest = (np.flatnonzero(mask) for mask in (exposed, ~exposed))
    print(f"\n{question}")
    print(f"  Compared {len(first)} {groups[0]} with {len(rest)} {groups[1]}.")
    if min(len(first), len(rest)) < 2:
        print("  Too few usable projects to estimate a difference.")
        return

    # Fit a common size curve with a multiplicative difference between groups.
    features = np.column_stack((exposed, np.log(data["Kloc"])))
    response = np.log(data[target].to_numpy())

    def gap(rows):
        model = LinearRegression().fit(features[rows], response[rows])
        return 100 * np.expm1(model.coef_[0])

    estimate = gap(np.arange(len(data)))
    rng = np.random.default_rng(42)
    sampled = [
        gap(np.concatenate((rng.choice(first, len(first)), rng.choice(rest, len(rest)))))
        for _ in range(5000)
    ]
    # Bonferroni intervals give about 95% joint coverage for the two comparisons.
    low, high = np.percentile(sampled, [1.25, 98.75])
    if low <= 0 <= high:
        print(f"  At the same code size, the data give no clear difference in {outcome}.")
    else:
        direction = "higher" if low > 0 else "lower"
        print(f"  At the same code size, the first group had {direction} {outcome}.")
    print(f"  Estimated difference {estimate:+.1f}% "
          f"(uncertainty range {low:+.1f}% to {high:+.1f}%).")


def main():
    projects = load_customers(NASA_DATA)
    compare(projects, "acap", ("vh", "h", "n"), "Effort",
            "Do projects with top-rated analysts need less effort?",
            ("projects with very high analyst capability", "with high or nominal capability"),
            "effort in staff-months")
    compare(projects, "sced", ("l", "n"), "Defects",
            "Do projects on compressed schedules have more defects?",
            ("projects rated compressed", "rated nominal"),
            "defect counts")
    print("\nThe ranges come from resampling projects within each group and give about")
    print("95% confidence across both comparisons. The analysis adjusts for code size.")
    print("Other project differences could explain the results. The CSV also does")
    print("not establish whether its defect figures are counts from shipped software.")


if __name__ == "__main__":
    main()
