"""Describe effort overruns against a historical benchmark and defect density."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.model_selection import KFold, LeaveOneOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
DRIVERS = {
    "pmat": "process maturity",
    "rely": "required reliability",
    "data": "database size rating",
    "cplx": "software complexity",
    "time": "execution time constraint",
    "stor": "storage constraint",
    "pvol": "platform volatility",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "software tool support",
    "sced": "schedule pressure rating",
}
RATINGS = {
    "vl": "very low", "l": "low", "n": "nominal",
    "h": "high", "vh": "very high", "xh": "extra high",
}


def read_projects():
    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    projects = pd.read_csv(path, dtype=str).apply(lambda column: column.str.strip())
    projects = projects.replace("?", np.nan)
    for name in projects:
        if name[0].isupper() and not name.endswith("X"):
            projects[name] = pd.to_numeric(projects[name])
    return projects


def print_profile(high, comparison, drivers):
    contrasts = []
    for name in drivers:
        high_counts = high[name].value_counts()
        other_counts = comparison[name].value_counts()
        # Compare project shares among projects with a known rating.
        for rating, count in high_counts.items():
            if count < 3 or comparison[name].count() == 0:
                continue
            other_count = other_counts.get(rating, 0)
            gap = count / high[name].count() - other_count / comparison[name].count()
            if gap > 0:
                contrasts.append((gap, name, rating, count, other_count))

    shown = set()
    for _, name, rating, count, other_count in sorted(contrasts, reverse=True):
        if name in shown:
            continue
        shown.add(name)
        label = f"{RATINGS.get(rating, rating).capitalize()} {DRIVERS.get(name, name)}"
        high_known = high[name].count()
        other_known = comparison[name].count()
        print(f"  {label}: {count}/{high_known} ({count / high_known:.0%}) vs "
              f"{other_count}/{other_known} ({other_count / other_known:.0%}).")
        if len(shown) == 5:
            break


def report_effort(projects, drivers):
    effort = projects.loc[(projects[SIZE] > 0) & (projects[EFFORT] > 0)].copy()
    log_size = np.log(effort[[SIZE]])
    expected = np.exp(cross_val_predict(
        HuberRegressor(), log_size, np.log(effort[EFFORT]), cv=LeaveOneOut()
    ))
    effort["effort_ratio"] = effort[EFFORT] / expected
    worst = effort.nlargest((len(effort) + 3) // 4, "effort_ratio")
    worst = worst.loc[worst["effort_ratio"] > 1]
    on_budget = effort.loc[effort["effort_ratio"] <= 1]

    print("1. What do the biggest effort overruns have in common?")
    print("The file has no approved budgets. For each project, I estimated a")
    print("staff-month benchmark from the size and effort of the other projects.")
    print("I ranked overruns by percentage above that benchmark.")
    print(f"The worst group ({len(worst)} projects) used a median "
          f"{worst['effort_ratio'].median():.2f} times its benchmark. "
          f"{len(on_budget)} projects met or beat theirs.")
    print("The largest rating differences, worst group vs. at or below benchmark:")
    print_profile(worst, on_budget, drivers)


def report_defects(projects, drivers):
    quality = projects.loc[(projects[SIZE] > 0) & (projects[DEFECTS] >= 0)].copy()
    density = quality[DEFECTS] / quality[SIZE]
    group_size = (len(quality) + 3) // 4
    high = density.nlargest(group_size)
    low = density.nsmallest(group_size)

    print("\n2. What is associated with more bugs per thousand lines?")
    print(f"The highest-density {len(high)} projects had a median of "
          f"{high.median():.1f} defects per thousand lines, compared with "
          f"{low.median():.1f} in the lowest-density {len(low)}.")
    print("The largest rating differences, high-density vs. low-density projects:")
    print_profile(quality.loc[high.index], quality.loc[low.index], drivers)

    features = quality[drivers].fillna("missing").assign(log_size=np.log(quality[SIZE]))
    target = np.log1p(density)
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    size_only = cross_val_predict(Ridge(alpha=5), features[["log_size"]], target, cv=cv)
    encoding = ColumnTransformer(
        [("ratings", OneHotEncoder(handle_unknown="ignore", sparse_output=False), drivers)],
        remainder="passthrough",
    )
    with_ratings = cross_val_predict(
        make_pipeline(encoding, Ridge(alpha=5)), features, target, cv=cv
    )
    size_error = np.abs(np.expm1(size_only) - density).median()
    ratings_error = np.abs(np.expm1(with_ratings) - density).median()
    print(f"On held-out projects, the median prediction miss was {size_error:.1f} "
          f"defects per thousand lines using size alone and {ratings_error:.1f} "
          "using size and the ratings together.")
    print("The dataset uses modeled defect counts, so these patterns describe the")
    print("estimates. Actual shipment bug counts would be needed to verify them.")
    print("The rating comparisons show associations and cannot establish causes.")


def main():
    projects = read_projects()
    drivers = [
        name for name in projects
        if name[0].islower() and not name.endswith(("+", "-", "X"))
        and projects[name].nunique() > 1
    ]
    report_effort(projects, drivers)
    report_defects(projects, drivers)


if __name__ == "__main__":
    main()
