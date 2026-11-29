"""Compare NASA93 estimates and staffing advice against simple rules."""

import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold

from demo_nasa93_01_remember import DEFECTS, EFFORT, RATINGS, SIZE
from demo_nasa93_02_guess import load_projects, make_estimator
from demo_nasa93_07_choose import OUTCOMES, balanced_choice, estimates


def main():
    projects, ratings = load_projects()
    history = projects.dropna(subset=[SIZE, *OUTCOMES])
    history = history.loc[history[SIZE].gt(0)]
    features = [SIZE, *ratings]
    capability = history[["acap", "pcap"]].replace(
        {rating: rank for rank, rating in enumerate(RATINGS, start=1)}
    ).fillna(0).sum(axis=1)
    folds = KFold(n_splits=5, shuffle=True, random_state=42)
    predictions, size_only = [], []
    advised, top_rated, size_gaps = [], [], []

    for train_rows, test_rows in folds.split(history):
        train, test = history.iloc[train_rows], history.iloc[test_rows]
        model = make_estimator(ratings).fit(train[features], train[OUTCOMES])
        scores = estimates(model, test[features])
        predictions.append(scores[EFFORT])
        rate = (train[EFFORT] / train[SIZE]).median()
        size_only.append(test[SIZE] * rate)

        # Compare one choice per adjacent-size pair of held-out projects.
        ordered = test[SIZE].sort_values(kind="stable")
        for start in range(0, len(ordered) - 1, 2):
            pair = ordered.iloc[start:start + 2]
            advised.append(balanced_choice(scores.loc[pair.index]))
            top_rated.append(capability.loc[pair.index].sort_index().idxmax())
            size_gaps.append(pair.iloc[1] / pair.iloc[0] - 1)

    actual = history[EFFORT]
    model_error = mean_absolute_error(actual, pd.concat(predictions).reindex(actual.index))
    size_error = mean_absolute_error(actual, pd.concat(size_only).reindex(actual.index))
    verdict = "Yes" if model_error < size_error else "No"
    print("1. Does the effort estimate beat the code-size rule of thumb?")
    print(f"{verdict}. Across {len(history)} past projects, the average miss was "
          f"{model_error:,.1f} staff-months with project ratings and code size, "
          f"versus {size_error:,.1f} with code size alone.")
    print("Each estimate used four of five groups to learn and the remaining group to "
          "check. The size-only rule multiplied code size by the typical staff-months "
          "per thousand lines in the learning group. The archive records delivered size.")

    model_results = history.loc[advised, [SIZE, *OUTCOMES]].mean()
    staff_results = history.loc[top_rated, [SIZE, *OUTCOMES]].mean()
    lower = model_results[OUTCOMES].lt(staff_results[OUTCOMES])
    verdict = ("Yes, on both measures" if lower.all() else
               "The results are mixed" if lower.any() else "No")
    print("\n2. Is the advice better than picking the top-rated people?")
    print(f"{verdict} in this archive comparison. Across {len(advised)} pairs, "
          f"the advice picked projects averaging {model_results[EFFORT]:,.1f} "
          f"staff-months and {model_results[DEFECTS]:,.0f} recorded defects. "
          f"Picking the higher-rated staff gave {staff_results[EFFORT]:,.1f} "
          f"staff-months and {staff_results[DEFECTS]:,.0f} defects.")
    print("Within each held-out group we paired neighboring projects by code size. "
          f"The larger project was typically {pd.Series(size_gaps).median():.0%} larger. "
          f"The two approaches chose {sum(a == b for a, b in zip(advised, top_rated))} "
          "of the same projects.")
    print(f"The advice picked projects averaging {model_results[SIZE]:,.1f} thousand "
          f"lines of code, versus {staff_results[SIZE]:,.1f} for the staffing rule.")
    print("The advice favors low predicted effort and defects equally in proportional "
          "terms. The staffing rule gives analyst and programmer capability equal weight "
          "and breaks ties by archive order.")
    print("This comparison picks among projects as they were actually staffed. "
          "The effect of assigning different people to the same project remains unknown.")


if __name__ == "__main__":
    main()
