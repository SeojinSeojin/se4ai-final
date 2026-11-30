"""Describe excess effort and defect density in the NASA93 DEM projects."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE = "Kloc+"
EFFORT = "Effort-"
DEFECTS = "Defects-"
DRIVERS = {
    "pmat": "process maturity",
    "rely": "required software reliability",
    "data": "database size relative to program size",
    "cplx": "software complexity",
    "time": "execution time constraint",
    "stor": "memory constraint",
    "pvol": "platform volatility",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "use of software tools",
    "sced": "required development schedule rating",
}
RATINGS = {
    "vl": "very low", "l": "low", "n": "nominal", "h": "high",
    "vh": "very high", "xh": "extra high",
}


def read_projects():
    projects = pd.read_csv(DATA, dtype="string").apply(lambda col: col.str.strip())
    projects = projects.replace({"?": np.nan, "": np.nan})
    for name in projects.columns:
        if name[0].isupper():
            projects[name] = pd.to_numeric(projects[name], errors="raise").astype(float)
        else:
            projects[name] = projects[name].astype(object).fillna(np.nan)
    return projects


def describe_profiles(projects, high, reference):
    """Rank rating levels by the difference in prevalence between groups."""
    profiles = []
    for name, label in DRIVERS.items():
        candidates = []
        for rating in projects[name].dropna().unique():
            high_count = int(high[name].eq(rating).sum())
            ref_count = int(reference[name].eq(rating).sum())
            gap = high_count / len(high) - ref_count / len(reference)
            if high_count >= 5 and gap > 0:
                candidates.append((gap, label, rating, high_count, ref_count))
        if candidates:
            profiles.append(max(candidates))
    for _, label, rating, high_count, ref_count in sorted(profiles, reverse=True)[:4]:
        print(f"  - {RATINGS.get(rating, rating).capitalize()} {label} was recorded in "
              f"{high_count} of {len(high)} versus {ref_count} of {len(reference)}.")


def report_effort(projects):
    data = projects.loc[projects[SIZE].gt(0) & projects[EFFORT].gt(0)].copy()
    log_size = np.log(data[[SIZE]])
    log_expected = cross_val_predict(
        LinearRegression(), log_size, np.log(data[EFFORT]),
        cv=KFold(n_splits=5, shuffle=True, random_state=93),
    )
    effort_ratio = data[EFFORT] / np.exp(log_expected)
    quarter = len(data) // 4
    high = data.loc[effort_ratio.nlargest(quarter).index]
    near = data.loc[np.log(effort_ratio).abs().nsmallest(quarter).index]
    print("\n1. What do the projects with the biggest apparent effort overruns have in common?")
    print("  The file has no approved budgets. The comparison uses the typical staff-months")
    print("  for a project of the same code size, estimated from other projects.")
    print(f"  Of {len(data)} projects with usable effort and size, the {quarter} furthest")
    print(f"  above that benchmark used a median {effort_ratio.loc[high.index].median():.2f} times")
    print(f"  expected effort. The {quarter} closest to expected effort were the comparison group.")
    describe_profiles(data, high, near)


def report_defects(projects):
    data = projects.loc[projects[SIZE].gt(0) & projects[DEFECTS].ge(0)].copy()
    density = data[DEFECTS] / data[SIZE]
    quarter = len(data) // 4
    high = data.loc[density.nlargest(quarter).index]
    low = data.loc[density.nsmallest(quarter).index]

    print("\n2. Why do some projects have far more defects per thousand lines?")
    print(f"  The highest and lowest quarters ({quarter} projects each) had medians of")
    print(f"  {density.loc[high.index].median():.1f} and {density.loc[low.index].median():.1f}")
    print("  recorded defects per thousand lines, respectively. Ratings most overrepresented")
    print("  in the high-defect quarter were:")
    describe_profiles(data, high, low)

    ratings = list(DRIVERS)
    features = data[[SIZE, *ratings]].copy()
    features[SIZE] = np.log(features[SIZE])
    encode_ratings = make_pipeline(
        SimpleImputer(strategy="constant", fill_value="missing"),
        OneHotEncoder(handle_unknown="ignore"),
    )
    model = make_pipeline(
        ColumnTransformer([
            ("ratings", encode_ratings, ratings),
            ("size", "passthrough", [SIZE]),
        ]),
        Ridge(alpha=5.0),
    )
    size_predictions = np.empty(len(data))
    full_predictions = np.empty(len(data))
    fold_importances = []
    splits = KFold(n_splits=5, shuffle=True, random_state=93)
    for train, test in splits.split(features):
        x_train, x_test = features.iloc[train], features.iloc[test]
        y_train, y_test = density.iloc[train], density.iloc[test]
        baseline = LinearRegression().fit(x_train[[SIZE]], y_train)
        size_predictions[test] = baseline.predict(x_test[[SIZE]])
        model.fit(x_train, y_train)
        full_predictions[test] = model.predict(x_test)
        importance = permutation_importance(
            model, x_test, y_test, scoring="neg_mean_absolute_error",
            n_repeats=20, random_state=93,
        )
        fold_importances.append(importance.importances_mean)

    size_error = mean_absolute_error(density, size_predictions)
    full_error = mean_absolute_error(density, full_predictions)
    print(f"  On held-out projects, typical prediction error (mean absolute error) was")
    print(f"  {size_error:.1f} defects per thousand lines with size alone and {full_error:.1f}")
    print("  with size and project ratings.")
    importance = pd.Series(np.mean(fold_importances, axis=0), index=features.columns)
    strongest = importance.drop(SIZE).nlargest(3)
    if full_error < size_error and strongest.iloc[0] > 0:
        labels = ", ".join(DRIVERS[name] for name in strongest.index if strongest[name] > 0)
        print(f"  The ratings that helped prediction most were {labels}.")
    elif full_error >= size_error:
        print("  The ratings did not improve on the size-only prediction in this check.")
    print("  These historical patterns identify associations. The file does not establish")
    print("  what caused the differences or when in the release cycle defects were recorded.")


def main():
    projects = read_projects()
    print(f"NASA93 DEM effort and defect review ({len(projects)} project records)")
    report_effort(projects)
    report_defects(projects)


if __name__ == "__main__":
    main()
