"""Check whether analyst capability and schedule compression predict NASA93 outcomes."""

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.utils import resample

from demo_marketing_01_remember import load_customers


def compare(projects, rating, levels, target, groups, units, claim):
    history = projects.dropna(subset=["Kloc", rating, target])
    history = history.loc[history[rating].isin(levels)]
    exposed = history[rating].eq(levels[0]).to_numpy()
    features = np.column_stack((np.log(history["Kloc"]), exposed))
    outcome = np.log(history[target])
    model = LinearRegression()
    effect = model.fit(features, outcome).coef_[1]

    # Resample whole projects within groups to preserve the comparison sizes.
    rng = np.random.RandomState(42)
    estimates = []
    for _ in range(5000):
        sample, values = resample(features, outcome, stratify=exposed, random_state=rng)
        estimates.append(model.fit(sample, values).coef_[1])
    # Bonferroni adjustment for the two questions gives 97.5% intervals.
    low, high = np.percentile(estimates, [1.25, 98.75])
    change, lower, upper = 100 * np.expm1([effect, low, high])

    for mask, name in zip((exposed, ~exposed), groups):
        print(f"  {name} ({mask.sum()} projects) had a median of "
              f"{history.loc[mask, target].median():,.1f} {units}.")
    print(f"  At the same code size, the estimated difference was {change:+.0f}% "
          f"(uncertainty range {lower:+.0f}% to {upper:+.0f}%).")
    if low <= 0 <= high:
        print(f"  The data are inconclusive about whether {claim}.")
    else:
        direction = "higher" if effect > 0 else "lower"
        print(f"  The size-adjusted comparison points to {direction} {units} for "
              f"projects in the first group.")


def main():
    projects = load_customers("nasa93dem.csv")
    for rating in ("acap", "sced"):
        projects[rating] = projects[rating].str.strip().replace("?", np.nan)

    print("Do projects with top-rated analysts take less effort?")
    compare(projects, "acap", ("vh", "h", "n"), "Effort",
            ("Very high analyst rating", "High or nominal analyst rating"),
            "staff-months", "top-rated analysts need less effort")

    print("\nDo projects on tighter schedules have more defects?")
    compare(projects, "sced", ("l", "n"), "Defects",
            ("Compressed schedule", "Nominal schedule"),
            "defects in the dataset", "compressed schedules have more defects")
    print("  The CSV does not establish whether its defect counts were observed after release.")

    print("\nThe ranges account for checking both questions. The comparisons adjust for "
          "code size. Differences in project complexity or staffing could still explain "
          "the results.")


if __name__ == "__main__":
    main()
