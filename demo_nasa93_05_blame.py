"""Compare unusually effort-heavy projects and projects with high defect density."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA = Path(__file__).with_name("data") / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
LABELS = {
    "pmat": "process maturity",
    "rely": "required reliability",
    "data": "database size relative to program size",
    "cplx": "product complexity",
    "time": "execution-time constraint",
    "stor": "memory constraint",
    "pvol": "platform volatility",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "use of software tools",
    "sced": "schedule rating",
}
RATINGS = {
    "vl": "very low", "l": "low", "n": "nominal",
    "h": "high", "vh": "very high", "xh": "extra high",
}


def load_projects():
    raw = pd.read_csv(DATA, dtype=str)
    for name in raw:
        values = raw[name].str.strip().replace({"?": np.nan, "": np.nan})
        raw[name] = pd.to_numeric(values, errors="coerce") if name[0].isupper() else values
    inputs = [name for name in raw if not name.endswith(("+", "-", "X"))]
    return raw, inputs


def show_differences(projects, inputs, high, comparison):
    differences = []
    for name in inputs:
        if name not in LABELS:
            continue
        first = projects.loc[high, name].dropna()
        second = projects.loc[comparison, name].dropna()
        if first.empty or second.empty:
            continue
        for level, count in first.value_counts().items():
            other = int(second.eq(level).sum())
            gap = count / len(first) - other / len(second)
            if count >= 5 and gap > 0:
                differences.append((gap, name, level, count, len(first), other, len(second)))

    shown = set()
    for _, name, level, count, total, other, other_total in sorted(differences, reverse=True):
        if name in shown:
            continue
        print(f"  {LABELS[name].capitalize()}, {RATINGS.get(level, level)}: "
              f"{count}/{total} ({count / total:.0%}) vs "
              f"{other}/{other_total} ({other / other_total:.0%}).")
        shown.add(name)
        if len(shown) == 4:
            break
    if not shown:
        print("  No rating was more common in the high group and present in at least five of its projects.")


def explain_effort(raw, inputs):
    projects = raw.loc[raw[SIZE].gt(0) & raw[EFFORT].gt(0)].copy()
    size = np.log(projects[[SIZE]])
    model = make_pipeline(StandardScaler(), HuberRegressor())
    folds = KFold(n_splits=5, shuffle=True, random_state=42)
    typical = np.exp(cross_val_predict(model, size, np.log(projects[EFFORT]), cv=folds))
    ratio = projects[EFFORT] / typical
    group_size = len(projects) // 4
    high = ratio.nlargest(group_size).index
    comparison = (ratio.drop(high) - 1).abs().nsmallest(group_size).index

    print("1. What do the most over-budget projects have in common?")
    print(f"The file has actual staff-months for {len(projects)} usable projects and no "
          "approved budgets. The comparison uses typical staff-months for a project "
          "of the same size as a stand-in. Each estimate comes from a model fitted "
          "on other projects.")
    print(f"The {group_size} projects furthest above typical used "
          f"{ratio.loc[high].min():.2f}–{ratio.loc[high].max():.2f} times their size-based "
          f"estimate. The {group_size} closest to typical used "
          f"{ratio.loc[comparison].min():.2f}–{ratio.loc[comparison].max():.2f} times theirs.")
    print("Ratings most overrepresented in the high-effort group (high effort vs near typical):")
    show_differences(projects, inputs, high, comparison)


def defect_predictions(features, target, numeric, symbolic, folds):
    preprocess = ColumnTransformer([
        ("numbers", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("ratings", make_pipeline(SimpleImputer(strategy="constant", fill_value="missing"),
                                  OneHotEncoder(handle_unknown="ignore")), symbolic),
    ])
    model = make_pipeline(preprocess, Ridge(alpha=10))
    return np.expm1(cross_val_predict(model, features, np.log1p(target), cv=folds)).clip(0)


def explain_defects(raw, inputs):
    projects = raw.loc[raw[SIZE].gt(0) & raw[DEFECTS].ge(0)].copy()
    density = projects[DEFECTS] / projects[SIZE]
    group_size = len(projects) // 4
    high = density.nlargest(group_size).index
    low = density.nsmallest(group_size).index

    features = projects[[SIZE, *inputs]].copy()
    features[SIZE] = np.log(features[SIZE])
    numeric = [SIZE, *[name for name in inputs if name[0].isupper()]]
    symbolic = [name for name in inputs if not name[0].isupper()]
    folds = KFold(n_splits=5, shuffle=True, random_state=42)
    size_only = defect_predictions(features, density, [SIZE], [], folds)
    with_ratings = defect_predictions(features, density, numeric, symbolic, folds)
    size_error = np.abs(density - size_only).mean()
    rating_error = np.abs(density - with_ratings).mean()

    print("\n2. Why do some projects have far more bugs per thousand lines?")
    print(f"Across {len(projects)} projects, the highest-density quarter had a median of "
          f"{density.loc[high].median():.1f} recorded defects per thousand lines, compared "
          f"with {density.loc[low].median():.1f} in the lowest-density quarter "
          f"({group_size} projects in each group).")
    print("Ratings most overrepresented in the high-density group (high vs low):")
    show_differences(projects, inputs, high, low)
    print(f"On held-out projects, predictions missed by {size_error:.1f} defects per thousand "
          f"lines on average using size alone and by {rating_error:.1f} using size and the "
          "project ratings together.")
    print("The group comparisons show which ratings travel with higher effort or defect "
          "density. Ratings can occur together, so these comparisons cannot establish "
          "what caused either outcome. The file also gives no timing for when defects "
          "were found, so the counts cannot isolate bugs present at shipment.")


def main():
    projects, inputs = load_projects()
    explain_effort(projects, inputs)
    explain_defects(projects, inputs)


if __name__ == "__main__":
    main()
