"""Describe unusually high effort and defect density in the NASA93 records."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

SIZE = "Kloc+"
EFFORT = "Effort-"
DEFECTS = "Defects-"
RATINGS = {
    "vl": "very low", "l": "low", "n": "nominal",
    "h": "high", "vh": "very high", "xh": "extra high",
}
DRIVERS = {
    "pmat": "Process maturity",
    "rely": "Required reliability",
    "data": "Database size rating",
    "cplx": "Product complexity",
    "time": "Run-time constraint",
    "stor": "Memory constraint",
    "pvol": "Platform volatility",
    "acap": "Analyst capability",
    "pcap": "Programmer capability",
    "apex": "Application experience",
    "plex": "Platform experience",
    "ltex": "Language and tool experience",
    "tool": "Use of software tools",
    "sced": "Schedule constraint",
}


def load_projects():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    projects = pd.read_csv(path, dtype=str).apply(lambda col: col.str.strip())
    projects = projects.replace({"?": np.nan, "": np.nan})
    for column in projects:
        if column[0].isupper():
            projects[column] = pd.to_numeric(projects[column], errors="coerce")

    drivers = [
        column for column in projects
        if not column.endswith(("X", "+", "-")) and projects[column].nunique() > 1
    ]
    return projects, drivers


def validation_folds(projects, drivers):
    # Hold identical driver profiles out together.
    profiles = pd.util.hash_pandas_object(projects[drivers], index=False)
    return list(GroupKFold(n_splits=5).split(projects, groups=profiles))


def print_rating_gaps(high, reference, drivers):
    gaps = []
    for driver in drivers:
        high_share = high[driver].value_counts(normalize=True)
        reference_share = reference[driver].value_counts(normalize=True)
        candidates = [
            (share - reference_share.get(rating, 0), rating, share)
            for rating, share in high_share.items()
            if (high[driver] == rating).sum() >= 5
        ]
        if candidates:
            gap, rating, share = max(candidates)
            if gap > 0:
                gaps.append((gap, driver, rating, share, reference_share.get(rating, 0)))

    for _, driver, rating, high_share, reference_share in sorted(gaps, reverse=True)[:4]:
        print(
            f"  • {DRIVERS.get(driver, driver)} rated {RATINGS.get(rating, rating)} "
            f"({high_share:.0%} vs {reference_share:.0%})."
        )


def report_effort(projects, drivers):
    sample = projects.loc[(projects[SIZE] > 0) & (projects[EFFORT] > 0)].copy()
    log_size = np.log(sample[[SIZE]])
    expected = cross_val_predict(
        LinearRegression(), log_size, np.log(sample[EFFORT]),
        cv=validation_folds(sample, drivers),
    )
    sample["effort_ratio"] = sample[EFFORT] / np.exp(expected)
    high = sample.nlargest(len(sample) // 4, "effort_ratio")
    typical = sample.loc[sample["effort_ratio"].between(0.8, 1.2)]
    typical = typical.loc[~typical.index.isin(high.index)]

    print("\n1. What do the most over-budget projects have in common?")
    print(
        "The records contain actual staff-months but no approved budgets. I used "
        "typical effort at the same code size as a stand-in, estimated from other "
        "projects for each comparison."
    )
    print(
        f"The highest-effort quarter relative to size ({len(high)} of {len(sample)} projects) "
        f"used a median of {high['effort_ratio'].median():.1f}× the size-based estimate. "
        f"The comparison group contains {len(typical)} projects within 20% of their estimate."
    )
    if not typical.empty:
        print("Ratings most overrepresented in the high-effort group (high vs near estimate):")
        print_rating_gaps(high, typical, drivers)


def report_defects(projects, drivers):
    sample = projects.loc[(projects[SIZE] > 0) & (projects[DEFECTS] >= 0)].copy()
    sample["density"] = sample[DEFECTS] / sample[SIZE]
    count = len(sample) // 4
    ordered = sample.sort_values("density", kind="stable")
    low, high = ordered.head(count), ordered.tail(count)
    print("\n2. Why do some projects have far more bugs per thousand lines?")
    print(
        f"The highest-density quarter had a median of {high['density'].median():.1f} "
        f"recorded defects per thousand lines, versus {low['density'].median():.1f} "
        f"in the lowest quarter ({count} projects in each)."
    )
    print("Ratings most overrepresented in the high-density group (high vs low):")
    print_rating_gaps(high, low, drivers)

    # Compare predictions on the same held-out projects, with and without ratings.
    features = sample[drivers + [SIZE]].copy()
    features[SIZE] = np.log(features[SIZE])
    target = np.log1p(sample["density"])
    folds = validation_folds(sample, drivers)
    symbolic = [column for column in drivers if not column[0].isupper()]
    numeric = [column for column in drivers if column[0].isupper()]
    ratings = make_pipeline(
        SimpleImputer(strategy="constant", fill_value="missing"),
        OneHotEncoder(handle_unknown="ignore"),
    )
    preprocess = ColumnTransformer([
        ("ratings", ratings, symbolic),
        ("numeric", SimpleImputer(strategy="median"), numeric),
        ("size", "passthrough", [SIZE]),
    ], sparse_threshold=0)
    with_ratings = make_pipeline(preprocess, Ridge(alpha=3))
    size_only = cross_val_predict(Ridge(alpha=3), features[[SIZE]], target, cv=folds)
    combined = cross_val_predict(with_ratings, features, target, cv=folds)
    size_error = mean_absolute_error(sample["density"], np.expm1(size_only).clip(min=0))
    combined_error = mean_absolute_error(sample["density"], np.expm1(combined).clip(min=0))
    print(
        f"On held-out projects, size alone missed by {size_error:.1f} defects per thousand "
        f"lines on average. Size plus the project ratings missed by {combined_error:.1f}."
    )
    if combined_error < size_error:
        print("The ratings helped predict defect density beyond what size alone explained.")
    else:
        print("The ratings did not improve predictions over size alone in this check.")
    print(
        "The group comparisons show which ratings travel with high effort or high "
        "defect density. The records cannot establish what caused either outcome "
        "or when the defects were found."
    )


def main():
    projects, drivers = load_projects()
    report_effort(projects, drivers)
    report_defects(projects, drivers)


if __name__ == "__main__":
    main()
