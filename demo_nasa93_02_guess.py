"""Estimate effort and defects from the proposed project's planned size."""

import argparse
import math

from sklearn.metrics import median_absolute_error
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.tree import DecisionTreeRegressor

from demo_marketing_01_remember import load_customers


def size_model():
    return DecisionTreeRegressor(
        criterion="absolute_error", max_leaf_nodes=4, min_samples_leaf=10,
        random_state=42,
    )


def estimate(projects, target, size):
    history = projects.dropna(subset=["Kloc", target])
    sizes = history[["Kloc"]].to_numpy()
    outcomes = history[target]
    model = size_model()
    folds = KFold(n_splits=5, shuffle=True, random_state=42)
    held_out = cross_val_predict(model, sizes, outcomes, cv=folds)
    error = median_absolute_error(outcomes, held_out)
    model.fit(sizes, outcomes)
    return math.ceil(model.predict([[size]])[0]), error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kloc", nargs="?", type=float, help="planned size in thousands of lines")
    args = parser.parse_args()
    projects = load_customers("nasa93dem.csv")
    size = args.kloc
    if size is None:
        size = projects["Kloc"].median()
        print(f"No project size was supplied. Using {size:g} thousand lines of code, "
              "the median size in NASA93, as a planning assumption.")
    elif not math.isfinite(size) or not projects["Kloc"].min() <= size <= projects["Kloc"].max():
        low, high = projects["Kloc"].agg(["min", "max"])
        parser.error(f"planned size must be within the historical range of {low:g} to {high:g} thousand lines")
    else:
        print(f"Planning estimate for {size:g} thousand lines of code.")

    effort, effort_error = estimate(projects, "Effort", size)
    defects, defect_error = estimate(projects, "Defects", size)
    print(f"Budget about {effort:,} staff-months.")
    print(f"QA should plan for about {defects:,} defects.")
    print(f"Across held-out historical projects, the median miss was "
          f"{effort_error:,.0f} staff-months for effort and {defect_error:,.0f} defects for QA.")
    print("To turn the defect estimate into a tester count, use your team's "
          "defect-handling rate and the time available for testing.")


if __name__ == "__main__":
    main()
