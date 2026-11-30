"""Profile unusually costly and defect-dense NASA software projects."""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from demo_nasa93_01_remember import DATA, DEFECTS, DRIVERS, EFFORT, RATINGS, SIZE


def print_profile(records, flagged):
    """Rank ratings by how much they help distinguish held-out records."""
    ratings = records[list(DRIVERS)]
    model = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore"),
        LogisticRegression(),
    )
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    scores, importances = [], []
    for train, test in folds.split(ratings, flagged, records["idX"]):
        model.fit(ratings.iloc[train], flagged.iloc[train])
        scores.append(roc_auc_score(flagged.iloc[test], model.predict_proba(ratings.iloc[test])[:, 1]))
        result = permutation_importance(
            model, ratings.iloc[test], flagged.iloc[test],
            scoring="roc_auc", n_repeats=5, random_state=42,
        )
        importances.append(result.importances_mean)

    score = np.mean(scores)
    print("  On held-out records, the ratings ranked a randomly chosen flagged record")
    print(f"  above a comparison record {score:.0%} of the time on average (chance is 50%).")
    importance = pd.Series(np.mean(importances, axis=0), index=ratings.columns)
    strongest = importance[importance.gt(0)].nlargest(3)
    if score <= 0.5 or strongest.empty:
        print("  The ratings did not reliably distinguish the groups in this check.")
        return

    print("  Ratings that helped most, with shares among records with a known rating.")
    for field in strongest.index:
        first = ratings.loc[flagged, field].value_counts(normalize=True)
        second = ratings.loc[~flagged, field].value_counts(normalize=True)
        shares = pd.concat([first, second], axis=1).fillna(0)
        level = (shares.iloc[:, 0] - shares.iloc[:, 1]).abs().idxmax()
        high, reference = shares.loc[level]
        print(f"    {DRIVERS[field].capitalize()}, {RATINGS.get(level, level)} "
              f"— {high:.0%} vs. {reference:.0%}.")


def main():
    projects = pd.read_csv(DATA, skipinitialspace=True, na_values="?")
    sized = projects.loc[projects[SIZE].gt(0)]
    effort = sized.loc[sized[EFFORT].gt(0)]
    log_expected = cross_val_predict(
        LinearRegression(), np.log(effort[[SIZE]]), np.log(effort[EFFORT]),
        groups=effort["idX"], cv=GroupKFold(n_splits=5),
    )
    ratio = effort[EFFORT] / np.exp(log_expected)
    cutoff = ratio.quantile(0.75)
    high = ratio.ge(cutoff) & ratio.gt(1)
    within = ratio.le(1)

    print("What do the projects furthest over budget have in common?")
    print("  Approved budgets are unavailable. We use typical staff-months for the same")
    print("  delivered code size as a benchmark, estimated from other project IDs.")
    print(f"  Of {len(effort)} records, {high.sum()} had effort ratios in the top quarter")
    print(f"  (at least {cutoff:.2f} times expected). We compared them with {within.sum()} at or")
    print("  below expected effort, leaving out the smaller overruns.")
    print(f"  Median actual effort was {ratio[high].median():.2f} times expected versus "
          f"{ratio[within].median():.2f} times expected.")
    included = high | within
    print_profile(effort.loc[included], high.loc[included])

    bugs = sized.loc[sized[DEFECTS].ge(0)]
    density = bugs[DEFECTS] / bugs[SIZE]
    threshold = density.quantile(0.75)
    dense = density.ge(threshold)
    print("\nWhy do some projects record far more bugs per thousand lines?")
    print(f"  Of {len(bugs)} records, {dense.sum()} were in the top quarter "
          f"({threshold:.1f} or more defects per thousand lines).")
    print(f"  They had a median of {density[dense].median():.1f} defects per thousand lines "
          f"versus {density[~dense].median():.1f} for the other {(~dense).sum()}.")
    print_profile(bugs, dense)
    print("\nThese patterns show which ratings tend to go together with higher effort or defect rates.")
    print("The records cannot establish causes or identify which defects reached users.")


if __name__ == "__main__":
    main()
