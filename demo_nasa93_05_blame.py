"""Find historical warning signs for high effort and high defect density."""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from demo_marketing_01_remember import load_customers


RATINGS = {
    "prec": "Familiarity with this kind of project",
    "flex": "Development flexibility",
    "resl": "Architecture and risk resolution",
    "team": "Team cohesion",
    "pmat": "Process maturity",
    "rely": "Required software reliability",
    "data": "Database size relative to code size",
    "cplx": "Product complexity",
    "ruse": "Required reuse",
    "docu": "Documentation requirements",
    "time": "Execution time constraint",
    "stor": "Memory constraint",
    "pvol": "Platform volatility",
    "acap": "Analyst capability",
    "pcap": "Programmer capability",
    "pcon": "Staff continuity",
    "apex": "Application experience",
    "plex": "Platform experience",
    "ltex": "Language and tool experience",
    "tool": "Software tool support",
    "site": "Multisite development support",
    "sced": "Required development schedule",
}
LEVELS = {
    "vl": "very low", "l": "low", "n": "nominal", "h": "high",
    "vh": "very high", "xh": "extra high",
}


def show_clues(projects, flagged):
    features = projects[[*RATINGS, "Kloc"]]
    preprocessing = ColumnTransformer([
        ("ratings", make_pipeline(
            SimpleImputer(strategy="constant", fill_value="unknown"),
            OneHotEncoder(handle_unknown="ignore"),
        ), list(RATINGS)),
        ("size", make_pipeline(SimpleImputer(), StandardScaler()), ["Kloc"]),
    ])
    model = make_pipeline(preprocessing, LogisticRegression())
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
                 .split(features, flagged))
    checks = cross_validate(model, features, flagged, cv=folds, scoring="roc_auc",
                            return_estimator=True)
    print(f"On held-out projects, the ratings and code size ranked a flagged project "
          f"above a comparison project about {checks['test_score'].mean():.0%} of "
          "the time. Chance is 50%.")

    drops = np.array([
        permutation_importance(fitted, features.iloc[test], flagged.iloc[test],
                               scoring="roc_auc", n_repeats=20, random_state=42)
        .importances_mean
        for fitted, (_, test) in zip(checks["estimator"], folds)
    ])
    importance = dict(zip(features.columns, drops.mean(axis=0)))
    print("The strongest clues, ranked by how much shuffling each field hurt "
          "the held-out ranking. Group comparisons below are descriptive.")
    for column in sorted(importance, key=importance.get, reverse=True)[:3]:
        if importance[column] <= 0:
            break
        if column == "Kloc":
            print(f"  Code size at the median was {features.loc[flagged, column].median():g} "
                  f"vs {features.loc[~flagged, column].median():g} thousand lines.")
            continue
        known = features[column].dropna()
        levels = known.value_counts()
        levels = levels[levels >= 5].index
        first = known[flagged].value_counts(normalize=True).reindex(levels, fill_value=0)
        second = known[~flagged].value_counts(normalize=True).reindex(levels, fill_value=0)
        if len(levels):
            level = (first - second).abs().idxmax()
            print(f"  {RATINGS[column]} was {LEVELS.get(level, level)} in "
                  f"{first[level]:.0%} vs {second[level]:.0%} of projects with a rating.")


def main():
    projects = load_customers("nasa93dem.csv")
    projects[list(RATINGS)] = projects[list(RATINGS)].apply(
        lambda values: values.str.strip().replace("?", np.nan)
    )
    projects = projects.loc[projects["Kloc"].gt(0)]

    print("WHAT DO THE BIGGEST STAFFING OVERRUNS HAVE IN COMMON?")
    effort = projects.dropna(subset=["Effort"])
    # Use the same size-only effort model as the planning demo, predicting each
    # historical project from other projects so it cannot set its own baseline.
    baseline = DecisionTreeRegressor(
        criterion="absolute_error", max_leaf_nodes=4, min_samples_leaf=10, random_state=42,
    )
    folds = KFold(n_splits=5, shuffle=True, random_state=42)
    expected = np.ceil(cross_val_predict(baseline, effort[["Kloc"]], effort["Effort"], cv=folds))
    above_expected = effort["Effort"] / expected - 1
    worst = above_expected.gt(0) & above_expected.ge(above_expected.quantile(0.75))
    within = above_expected.le(0)
    print("The file has no approved budgets. I used the staff-months predicted from "
          "other projects' code sizes as a stand-in for each budget.")
    print(f"The {worst.sum()} largest overruns by percentage used "
          f"{above_expected[worst].median():.0%} more staff time than expected at the median. "
          f"They are compared with {within.sum()} projects at or below their estimates "
          "in the order shown below. Smaller overruns are omitted.")
    show_clues(effort.loc[worst | within], worst.loc[worst | within])

    print("\nWHY DO SOME PROJECTS HAVE MANY MORE BUGS PER THOUSAND LINES?")
    quality = projects.dropna(subset=["Defects"])
    density = quality["Defects"] / quality["Kloc"]
    high = density.ge(density.quantile(0.75))
    print(f"The highest-density quarter ({high.sum()} projects) had a median of "
          f"{density[high].median():.1f} recorded defects per thousand lines, "
          f"compared with {density[~high].median():.1f} for the other {(~high).sum()}.")
    show_clues(quality, high)
    print("\nThe file leaves the timing of defect counts unspecified. "
          "These historical associations can flag projects for review. "
          "They leave the causes of overruns and defects uncertain.")


if __name__ == "__main__":
    main()
