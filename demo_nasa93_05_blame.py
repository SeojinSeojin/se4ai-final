"""Compare effort overruns against a historical benchmark and explain defect density."""

import numpy as np
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_predict

from demo_nasa93_01_remember import DEFECTS, EFFORT, PROFILE_FIELDS, RATINGS, SIZE
from demo_nasa93_02_guess import load_projects, make_estimator


LABELS = {
    **PROFILE_FIELDS,
    "prec": "familiarity with similar projects", "flex": "development flexibility",
    "resl": "architecture and risk resolution", "team": "team cohesion",
    "ruse": "required reuse", "docu": "documentation requirements",
    "pvol": "platform volatility", "pcap": "programmer capability",
    "pcon": "personnel continuity", "ltex": "language and tool experience",
    "tool": "software tool support", "site": "multisite coordination",
    "sced": "required schedule length",
}


def observed(projects, outcome):
    return projects.loc[projects[SIZE].gt(0)].dropna(subset=[outcome])


def size_baseline(history, outcome, folds):
    return np.exp(cross_val_predict(
        LinearRegression(), np.log(history[[SIZE]]), np.log(outcome), cv=folds
    ))


def rating_gap(column, group, comparison):
    first = group[column].value_counts() / len(group)
    second = comparison[column].value_counts() / len(comparison)
    gap = first.sub(second, fill_value=0)
    rating = gap.idxmax()
    return gap[rating], (
        f"{RATINGS[rating].capitalize()} {LABELS[column]} "
        f"({first.get(rating, 0):.0%} versus {second.get(rating, 0):.0%})"
    )


def explain_effort(projects, ratings, folds):
    history = observed(projects, EFFORT)
    baseline = size_baseline(history, history[EFFORT], folds)
    ratio = history[EFFORT] / baseline
    on_budget = history.loc[ratio.le(1)]
    worst = history.loc[ratio.gt(1) & ratio.ge(ratio.quantile(0.75))]

    print("1. What did the biggest effort overruns have in common?")
    print("The file has no approved budgets. For each project, we estimated staff-months "
          "from delivered code size using other projects. We use that estimate as a "
          "budget benchmark.")
    print(f"Of {len(history)} projects, {len(worst)} were in the quarter with the largest "
          f"relative overruns. They used a median of {ratio.loc[worst.index].median():.1f} "
          f"times the benchmark. {len(on_budget)} came in at or below the benchmark.")
    print("The biggest rating differences between those groups were:")
    gaps = [rating_gap(column, worst, on_budget) for column in ratings]
    for _, description in sorted(gaps, reverse=True)[:3]:
        print(f"  {description}")


def explain_defects(projects, ratings, folds):
    history = observed(projects, DEFECTS)
    density = history[DEFECTS] / history[SIZE]
    features = [SIZE, *ratings]
    inputs = history[features]
    model = make_estimator(ratings)
    predictions = cross_val_predict(model, inputs, density, cv=folds).clip(min=0)
    baseline = cross_val_predict(make_estimator([]), inputs[[SIZE]], density, cv=folds).clip(min=0)

    def score(estimator, rows, actual):
        predicted = estimator.predict(rows).clip(min=0)
        return -np.abs(np.log1p(actual) - np.log1p(predicted)).mean()

    importance = np.zeros(len(features))
    for train, check in folds.split(inputs):
        model.fit(inputs.iloc[train], density.iloc[train])
        result = permutation_importance(
            model, inputs.iloc[check], density.iloc[check],
            scoring=score, n_repeats=10, random_state=42,
        )
        importance += result.importances_mean * len(check)

    high = history.loc[density.ge(density.quantile(0.75))]
    low = history.loc[density.le(density.quantile(0.25))]
    print("\n2. What was associated with more bugs per thousand lines?")
    print(f"The highest-density quarter ({len(high)} projects) had a median of "
          f"{density.loc[high.index].median():.1f} recorded defects per thousand lines, "
          f"versus {density.loc[low.index].median():.1f} in the lowest quarter "
          f"({len(low)} projects).")
    for name, estimates in [("code size and ratings", predictions), ("code size alone", baseline)]:
        error = np.abs(density - estimates).median()
        print(f"Using {name}, the median prediction miss on held-out projects was "
              f"{error:.1f} defects per thousand lines.")
    print("Ratings that most helped predict defect density on held-out projects, "
          "with observed shares in the highest and lowest quarters:")
    ranked = np.argsort(-importance)
    for index in [i for i in ranked if features[i] != SIZE and importance[i] > 0][:3]:
        _, description = rating_gap(features[index], high, low)
        print(f"  {description}")
    print("These patterns show associations in recorded defects. The data cannot establish "
          "what caused the differences or how many defects were present at shipment.")


def main():
    projects, ratings = load_projects()
    folds = KFold(n_splits=5, shuffle=True, random_state=42)
    explain_effort(projects, ratings, folds)
    explain_defects(projects, ratings, folds)


if __name__ == "__main__":
    main()
