"""Compare unusually effort-heavy projects and explain recorded defect density."""

import numpy as np
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold, cross_val_predict

from demo_nasa93_01_remember import BUGS, DRIVERS, EFFORT, RATINGS, SIZE
from demo_nasa93_02_guess import load_projects, make_estimator


def rating_gap(high, reference, field):
    """Find the known rating with the largest excess share in the high group."""
    high_share = high[field].value_counts(normalize=True).drop("unknown", errors="ignore")
    reference_share = reference[field].value_counts(normalize=True)
    gaps = high_share - reference_share.reindex(high_share.index, fill_value=0)
    if gaps.empty or gaps.max() <= 0:
        return 0, ""
    rating = gaps.idxmax()
    return gaps[rating], (
        f"{DRIVERS[field].capitalize()} rated {RATINGS.get(rating, rating)} "
        f"({high_share[rating]:.0%} vs. {reference_share.get(rating, 0):.0%})"
    )


def report_effort(projects, ratings):
    records = projects.loc[projects[EFFORT].gt(0)]
    log_size = np.log(records[[SIZE]])
    expected = np.exp(cross_val_predict(
        LinearRegression(), log_size, np.log(records[EFFORT]),
        groups=records["idX"], cv=GroupKFold(5),
    ))
    ratio = records[EFFORT] / expected
    high = records.loc[ratio.ge(ratio.quantile(0.75))]
    near = records.loc[ratio.between(0.8, 1.2)]
    print("What do the most over-budget projects have in common?")
    print("  The file has no approved budgets. I used typical staff-months for the same")
    print("  code size as a stand-in, estimated from other projects.")
    print(f"  The {len(high)} projects in the highest quarter used at least "
          f"{ratio.loc[high.index].min():.1f}× their benchmark.")
    print(f"  Compared with {len(near)} projects within 20% of their benchmark, "
          "these ratings were more common:")
    clues = sorted((rating_gap(high, near, field) for field in ratings), reverse=True)
    for gap, description in clues[:3]:
        if gap > 0:
            print(f"    {description}")
    print("  These are historical differences. The benchmark accounts for code size.")


def report_defects(projects, inputs):
    records = projects.loc[projects[BUGS].ge(0)]
    features = records[inputs]
    density = records[BUGS] / records[SIZE]
    high = records.loc[density.ge(density.quantile(0.75))]
    low = records.loc[density.le(density.quantile(0.25))]
    print("\nWhy do some projects have far more bugs per thousand lines?")
    print(f"  The highest quarter had a median of {density.loc[high.index].median():.1f} "
          f"recorded defects per thousand lines, vs. "
          f"{density.loc[low.index].median():.1f} in the lowest quarter "
          f"({len(high)} vs. {len(low)} projects).")

    errors, baseline_errors, importances = [], [], []
    for train, test in GroupKFold(5).split(features, groups=records["idX"]):
        model = make_estimator(inputs).fit(features.iloc[train], density.iloc[train])
        held_out = density.iloc[test]
        errors.extend(abs(held_out - model.predict(features.iloc[test])))
        baseline_errors.extend(abs(held_out - density.iloc[train].median()))
        importance = permutation_importance(
            model, features.iloc[test], held_out, scoring="neg_mean_absolute_error",
            n_repeats=8, random_state=42,
        )
        importances.append(importance.importances_mean * len(test))

    error, baseline_error = np.mean(errors), np.mean(baseline_errors)
    print(f"  On held-out projects, using size and ratings missed by {error:.1f} defects "
          f"per thousand lines on average, vs. {baseline_error:.1f} using a typical rate.")
    if error < baseline_error:
        print("  The most useful clues for predicting defect rates were "
              "(high-rate vs. low-rate projects):")
        ranked = sorted(zip(np.sum(importances, axis=0), inputs), reverse=True)
        for importance, field in ranked[:3]:
            if importance <= 0:
                continue
            if field == SIZE:
                print(f"    Median code size was {high[SIZE].median():g} vs. "
                      f"{low[SIZE].median():g} thousand lines.")
            else:
                _, description = rating_gap(high, low, field)
                print(f"    {description or DRIVERS[field].capitalize()}")
    print("  The file reports defect counts without saying when the defects were found.")
    print("  The patterns can flag quality risk, but the records cannot establish causes.")


def main():
    projects, inputs = load_projects()
    projects = projects.loc[projects[SIZE].gt(0)]
    ratings = [field for field in inputs[1:] if projects[field].nunique() > 1]
    report_effort(projects, ratings)
    report_defects(projects, [SIZE, *ratings])


if __name__ == "__main__":
    main()
