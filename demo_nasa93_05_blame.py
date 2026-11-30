"""Compare NASA93 projects with unusually high effort or expected defect density."""

import numpy as np
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, cross_val_predict

from demo_nasa93_01_remember import LEVELS, RATING_NAMES
from demo_nasa93_02_guess import effort_defect_model, load_customers, planning_ratings

RATINGS = {
    **RATING_NAMES,
    "time": "execution time constraint", "pvol": "platform volatility",
    "plex": "platform experience", "ltex": "language and tool experience",
    "tool": "use of software tools",
}


def ranking_score(model, ratings, labels):
    return roc_auc_score(labels, model.predict(ratings))


def describe(projects, measure, high, reference, high_name, reference_name, unit):
    included = high | reference
    ratings = planning_ratings(projects.loc[included])
    labels = high.loc[included]
    splits = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    checks, scores = [], []
    for train, test in splits.split(ratings, labels, projects.loc[included, "idX"]):
        model = effort_defect_model(ratings).fit(ratings.iloc[train], labels.iloc[train])
        x, y = ratings.iloc[test], labels.iloc[test]
        scores.append(ranking_score(model, x, y))
        checks.append(permutation_importance(
            model, x, y, scoring=ranking_score, n_repeats=10, random_state=42,
        ))

    print(f"Compared {high.sum()} {high_name} ({measure[high].median():.1f}{unit}) "
          f"with {reference.sum()} {reference_name} ({measure[reference].median():.1f}{unit}). "
          "Values in parentheses are group medians.")
    print(f"The ratings model ranked a randomly paired high and comparison project "
          f"correctly about {np.mean(scores):.0%} of the time on held-out records "
          "(50% is chance).")
    print("Ratings that helped distinguish the groups in held-out records:")
    importance = np.mean([check.importances_mean for check in checks], axis=0)
    for index in importance.argsort()[::-1][:3]:
        if importance[index] <= 0:
            break
        field = ratings.columns[index]
        high_share = ratings.loc[labels, field].value_counts(normalize=True)
        reference_share = ratings.loc[~labels, field].value_counts(normalize=True)
        gap = high_share.subtract(reference_share, fill_value=0)
        level = gap.idxmax()
        print(f"  {LEVELS.get(level, level).capitalize()} {RATINGS.get(field, field)} "
              f"({high_share.get(level, 0):.0%} of {high_name} vs "
              f"{reference_share.get(level, 0):.0%} of {reference_name} with a known rating).")


def main():
    projects = load_customers("nasa93dem.csv")
    sized = projects.loc[projects["Kloc+"].gt(0)]

    print("1. What do the most over-budget projects have in common?")
    print("The records have no approved budgets. Compare actual effort with a "
          "size-based benchmark learned from other project records.")
    effort = sized.loc[sized["Effort-"].gt(0)]
    predicted = cross_val_predict(
        LinearRegression(), np.log(effort[["Kloc+"]]), np.log(effort["Effort-"]),
        groups=effort["idX"], cv=GroupKFold(n_splits=5),
    )
    overrun = 100 * (effort["Effort-"] / np.exp(predicted) - 1)
    cutoff = max(0, overrun.quantile(.75))
    print(f"The largest overruns were at least {cutoff:.1f}% above benchmark. "
          "The comparison group came in at or below benchmark.")
    describe(effort, overrun, overrun.ge(cutoff) & overrun.gt(0), overrun.le(0),
             "largest overruns", "on/below benchmark", "% vs benchmark")

    print("\n2. Why do some projects have many more bugs per thousand lines?")
    print("The defect counts are expert estimates. These records can show which "
          "ratings accompany higher expected defect density. Shipped bug counts "
          "would be needed to assess release quality.")
    defects = sized.dropna(subset=["Defects-"])
    density = defects["Defects-"] / defects["Kloc+"]
    cutoff = density.quantile(.75)
    print(f"The highest-density quarter starts at {cutoff:.1f} expected defects "
          "per thousand lines.")
    describe(defects, density, density.ge(cutoff), density.lt(cutoff),
             "high-density projects", "other projects", " defects per thousand lines")
    print("\nThese historical patterns show associations. The ratings often occur "
          "together, so the comparisons cannot establish what caused higher effort "
          "or higher expected defect density.")


if __name__ == "__main__":
    main()
