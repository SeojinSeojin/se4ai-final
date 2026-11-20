"""Compare effort overruns against a historical benchmark and profile defect density."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_predict

from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT, SIZE
from demo_nasa93_02_guess import proposal_drivers


RATINGS = {
    "prec": "familiarity with this kind of project", "flex": "development flexibility",
    "resl": "architecture and risk resolution", "team": "team cohesion",
    "pmat": "process maturity", "rely": "required reliability",
    "data": "database size rating", "cplx": "product complexity",
    "ruse": "required reusability", "docu": "documentation requirements",
    "time": "execution-time constraints", "stor": "memory constraints",
    "pvol": "platform volatility", "acap": "analyst capability",
    "pcap": "programmer capability", "pcon": "staff continuity",
    "apex": "application experience", "plex": "platform experience",
    "ltex": "language and tool experience", "tool": "use of software tools",
    "site": "multisite development", "sced": "schedule rating",
}
LEVELS = {
    "vl": "very low", "l": "low", "n": "nominal",
    "h": "high", "vh": "very high", "xh": "extra high",
}


def show_ratings(high, comparison, drivers):
    """Report the largest positive prevalence gaps, one level per rating."""
    gaps = []
    for driver in drivers:
        high_ratings = high[driver].dropna()
        comparison_ratings = comparison[driver].dropna()
        if comparison_ratings.empty:
            continue
        candidates = []
        for level, count in high_ratings.value_counts().items():
            high_share = count / len(high_ratings)
            comparison_share = comparison_ratings.eq(level).mean()
            if count >= 3 and high_share > comparison_share:
                candidates.append((high_share - comparison_share, level, count))
        if candidates:
            gap, level, count = max(candidates)
            gaps.append((gap, driver, level, count, len(high_ratings),
                         comparison_ratings.eq(level).sum(), len(comparison_ratings)))

    print("Ratings most overrepresented in the first group (among known ratings):")
    for _, driver, level, count, total, other_count, other_total in sorted(
        gaps, reverse=True
    )[:3]:
        print(f"  {RATINGS[driver].capitalize()}, {LEVELS[level]}: "
              f"{count}/{total} ({count / total:.0%}) vs "
              f"{other_count}/{other_total} ({other_count / other_total:.0%}).")
    if not gaps:
        print("  No qualifying rating differences.")


def main():
    projects = pd.read_csv(DATA, skipinitialspace=True, na_values="?")
    drivers = proposal_drivers(projects)
    sized = projects.loc[projects[SIZE].gt(0)]

    print("1. What did the projects with the biggest effort overruns have in common?")
    effort = sized.loc[sized[EFFORT].gt(0)]
    folds = KFold(n_splits=5, shuffle=True, random_state=42)
    expected = np.exp(cross_val_predict(
        LinearRegression(), np.log(effort[[SIZE]]), np.log(effort[EFFORT]), cv=folds
    ))
    overrun = effort[EFFORT] / expected - 1
    cutoff = overrun.quantile(0.75)
    worst = overrun.ge(cutoff) & overrun.gt(0)
    within = overrun.le(0)
    print("Approved budgets are absent. The benchmark is typical historical staff effort")
    print("for the delivered code size, estimated using other projects in five rotating splits.")
    print(f"The largest overruns ({worst.sum()} of {len(effort)} projects) used at least "
          f"{cutoff:.0%} more staff-months than the benchmark.")
    print(f"{within.sum()} projects met or beat their benchmark and serve as the comparison.")
    show_ratings(effort.loc[worst], effort.loc[within], drivers)

    print("\n2. What distinguishes projects with far more defects per 1,000 lines?")
    quality = sized.dropna(subset=[DEFECTS])
    density = quality[DEFECTS] / quality[SIZE]
    lower, upper = density.quantile([0.25, 0.75])
    high_density = density.ge(upper)
    low_density = density.le(lower)
    print(f"The highest quarter ({high_density.sum()} of {len(quality)}) had "
          f"a median of {density[high_density].median():.1f} expected defects per 1,000 lines.")
    print(f"The lowest quarter ({low_density.sum()} projects) had a median of "
          f"{density[low_density].median():.1f} per 1,000 lines.")
    show_ratings(quality.loc[high_density], quality.loc[low_density], drivers)
    print("JPL experts supplied the expected defect counts. Actual bugs at release are unknown.")
    print("Source: https://openscience.us/repo/effort/cocomo/nasa93.html")
    print("\nThese are historical associations. Ratings can move together, so the")
    print("comparisons cannot establish what caused extra effort or higher defect density.")


if __name__ == "__main__":
    main()
