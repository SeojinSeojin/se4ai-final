"""Compare unusually costly projects and projects with high expected defect density."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import get_scorer
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from demo_nasa93_01_remember import DATA, DRIVERS, RATINGS
from demo_nasa93_04_flow import SIZE, OUTCOMES

EFFORT, DEFECTS = OUTCOMES


def explain(rows, high):
    features = rows[list(DRIVERS)]
    model = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore"),
        RandomForestClassifier(n_estimators=100, min_samples_leaf=3, random_state=42),
    )
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    scores, importance = [], []
    score = get_scorer("roc_auc")
    for train, test in folds.split(features, high, groups=rows["idX"]):
        model.fit(features.iloc[train], high.iloc[train])
        scores.append(score(model, features.iloc[test], high.iloc[test]))
        importance.append(permutation_importance(
            model, features.iloc[test], high.iloc[test], scoring=score, n_repeats=5, random_state=42,
        ).importances_mean)

    print(f"  On held-out records, the model ranked a high-group record above a comparison record"
          f" {np.mean(scores):.0%} of the time on average (chance is 50%).")
    print("  Ratings that helped distinguish the groups, with shares in the high group first:")
    shown = 0
    for gain, field in sorted(zip(np.mean(importance, axis=0), features), reverse=True):
        if gain <= 0 or shown == 3:
            break
        known = features[field].dropna()
        shares = pd.crosstab(known, high, normalize="columns")
        rating = (shares[True] - shares[False]).idxmax()
        print(f"    {DRIVERS[field]} rated {RATINGS.get(rating, rating)} "
              f"in {shares.at[rating, True]:.0%} versus {shares.at[rating, False]:.0%}.")
        shown += 1
    if not shown:
        print("    No rating improved classification when checked on held-out groups.")


def main():
    projects = pd.read_csv(DATA, skipinitialspace=True, na_values="?")
    projects = projects.loc[projects[SIZE].gt(0)]
    costs = projects.loc[projects[EFFORT].gt(0)]
    expected = np.exp(cross_val_predict(
        LinearRegression(), np.log(costs[[SIZE]]), np.log(costs[EFFORT]),
        groups=costs["idX"], cv=GroupKFold(n_splits=5),
    ))
    ratio = costs[EFFORT] / expected
    worst = ratio.ge(ratio.quantile(.75)) & ratio.gt(1)
    comparison = ratio.le(1)

    print("What do the projects furthest over their effort benchmark have in common?")
    print("  The file has no approved budgets. The benchmark is typical staff-months for")
    print("  the delivered code size, estimated from other projects.")
    print(f"  The highest quarter by relative overrun used at least {ratio[worst].min():.2f} times "
          f"their benchmark ({worst.sum()} records).")
    print(f"  The comparison group met or beat its benchmark ({comparison.sum()} records).")
    selected = worst | comparison
    explain(costs.loc[selected], worst.loc[selected])

    quality = projects.dropna(subset=[DEFECTS])
    density = quality[DEFECTS] / quality[SIZE]
    high = density.ge(density.quantile(.75))
    print("\nWhy do some projects have far more expected defects per thousand lines?")
    print(f"  The high-density group had at least {density[high].min():.1f} expected defects "
          f"per thousand lines ({high.sum()} records versus {(~high).sum()} others).")
    print(f"  Median density was {density[high].median():.1f} versus {density[~high].median():.1f}.")
    explain(quality, high)
    print("  These figures estimate expected defects. The ratings show associations,")
    print("  and the file cannot establish what caused bugs in shipped software.")


if __name__ == "__main__":
    main()
