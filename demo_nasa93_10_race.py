"""Compare NASA effort estimates and staffing shortlists on held-out projects."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import PoissonRegressor, Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from demo_nasa93_01_remember import LEVELS, NASA_DATA, OUTCOMES, load_customers
from demo_nasa93_07_choose import EFFORT, SIZE, TARGETS, balanced_rank, forecasts


def race(projects):
    profiles = projects.drop(columns=TARGETS)
    outcomes = projects[TARGETS]
    size_only = outcomes.astype(float)
    with_ratings = size_only.copy()
    ratings = profiles.columns.drop(SIZE).tolist()
    rating_order = {level: i for i, level in enumerate(LEVELS) if level != "Unknown"}
    people = profiles[["acap", "pcap"]].apply(lambda col: col.map(rating_order))
    top_people = people.fillna(-1).mean(axis=1)
    shortlists = {"Project advice": [], "Top-rated people": []}

    for train, test in KFold(n_splits=5, shuffle=True, random_state=42).split(projects):
        history, check = profiles.iloc[train], profiles.iloc[test]
        recorded = outcomes.iloc[train]
        size_only.loc[check.index] = np.column_stack([
            PoissonRegressor(alpha=0, max_iter=1000)
            .fit(np.log(history[[SIZE]]), recorded[target])
            .predict(np.log(check[[SIZE]]))
            for target in TARGETS
        ])

        encoder = ColumnTransformer([
            ("size", FunctionTransformer(np.log), [SIZE]),
            ("ratings", OneHotEncoder(handle_unknown="ignore"), ratings),
        ])
        model = Ridge(alpha=1).fit(encoder.fit_transform(history), np.log1p(recorded))
        predicted = forecasts(model, encoder, check)
        with_ratings.loc[check.index] = predicted

        expected = size_only.loc[check.index]
        # Size is already accounted for in the ratios, so give it a constant rank.
        advice = balanced_rank(check.assign(Kloc=1), predicted / expected)
        slots = max(1, len(check) // 4)
        for label, ranking in [("Project advice", advice),
                               ("Top-rated people", top_people.loc[check.index])]:
            selected = ranking.nlargest(slots).index
            shortlists[label].append(outcomes.loc[selected] / expected.loc[selected])

    print("Does the effort estimate beat code size alone?")
    actual = outcomes[EFFORT]
    size_error = mean_absolute_error(actual, size_only[EFFORT])
    ratings_error = mean_absolute_error(actual, with_ratings[EFFORT])
    answer = "Yes" if ratings_error < size_error else "No"
    print(f"  {answer} on these {len(projects)} historical projects, each checked against "
          "models trained on other projects.")
    print(f"  Average miss was {size_error:,.1f} staff-months with code size alone "
          f"and {ratings_error:,.1f} with size and project ratings.")

    print("\nIs the advice better than picking the top-rated people?")
    results = {label: pd.concat(parts) for label, parts in shortlists.items()}
    print(f"  Each rule shortlisted {len(results['Project advice'])} held-out projects, "
          "about a quarter of each test group.")
    print("  The people rule averaged analyst and programmer capability ratings,"
          " with ties broken by CSV order.")
    print("  The advice gave predicted effort and defects equal weight after adjusting for size.")
    print("  Actual outcomes below are percentages of what the size-only rule expected "
          "for each project. Lower is better.")
    for label, rows in results.items():
        effort, defects = rows.mean()
        print(f"  {label} averaged {effort:.1%} of expected effort "
              f"and {defects:.1%} of expected defects.")
    wins = results["Project advice"].mean().lt(results["Top-rated people"].mean())
    if wins.all():
        print("  Yes in this historical comparison. The advice picked projects that did better on both measures.")
    elif wins.any():
        better = "effort" if wins[EFFORT] else "defects"
        print(f"  Mixed result. The advice did better on {better} only.")
    else:
        print("  No in this historical comparison. The advice improved neither measure.")
    print("  Each project had one recorded setup, so the archive cannot show what "
          "would happen if Morgan reassigned staff.")


def main():
    projects = load_customers(NASA_DATA)
    projects[OUTCOMES] = projects[OUTCOMES].apply(pd.to_numeric, errors="coerce")
    projects = projects.dropna(subset=OUTCOMES)
    projects = projects.loc[projects[SIZE].gt(0) & projects[TARGETS].ge(0).all(axis=1)]
    ratings = projects.columns.difference(OUTCOMES)
    projects[ratings] = projects[ratings].apply(
        lambda col: col.str.strip().replace("?", np.nan).fillna("Unknown")
    )
    race(projects)


if __name__ == "__main__":
    main()
