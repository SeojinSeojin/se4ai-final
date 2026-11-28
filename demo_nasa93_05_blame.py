"""Explain size-adjusted effort and defect density in the MOOT NASA93 data."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold, LeaveOneOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor

DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"

RATINGS = {
    "pmat": "process maturity",
    "rely": "required reliability",
    "data": "database size rating",
    "cplx": "product complexity",
    "time": "execution-time constraint",
    "stor": "memory constraint",
    "pvol": "platform volatility",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "software tool support",
    "sced": "schedule rating",
}
LEVELS = {
    "vl": "very low", "l": "low", "n": "nominal", "h": "high",
    "vh": "very high", "xh": "extra high", "?": "missing",
}


def load_projects():
    projects = pd.read_csv(DATA, dtype=str)
    for name in projects:
        values = projects[name].str.strip().replace("?", np.nan)
        projects[name] = pd.to_numeric(values) if name[0].isupper() else values
    return projects


def effort_targets(train, test=None):
    """Return log effort relative to a size-only benchmark fit to peers."""
    log_size = np.log(train[[SIZE]])
    log_effort = np.log(train[EFFORT])
    benchmark = LinearRegression()
    expected = cross_val_predict(benchmark, log_size, log_effort, cv=LeaveOneOut())
    train_gap = log_effort.to_numpy() - expected
    if test is None:
        return train_gap
    benchmark.fit(log_size, log_effort)
    test_gap = np.log(test[EFFORT]).to_numpy() - benchmark.predict(np.log(test[[SIZE]]))
    return train_gap, test_gap


def defect_targets(projects):
    return (projects[DEFECTS] / projects[SIZE]).to_numpy()


def profile_model():
    return make_pipeline(
        OneHotEncoder(handle_unknown="ignore"),
        DecisionTreeRegressor(max_depth=2, min_samples_leaf=10, random_state=0),
    )


def held_out_errors(projects, ratings, targets):
    """Test both models on the same projects with training-only benchmarks."""
    actual, predicted, baseline = [], [], []
    for train, test in KFold(5, shuffle=True, random_state=42).split(projects):
        y_train, y_test = targets(projects.iloc[train], projects.iloc[test])
        actual.extend(y_test)
        model = profile_model().fit(ratings.iloc[train], y_train)
        predicted.extend(model.predict(ratings.iloc[test]))
        reference = DummyRegressor(strategy="median").fit(ratings.iloc[train], y_train)
        baseline.extend(reference.predict(ratings.iloc[test]))
    return mean_absolute_error(actual, predicted), mean_absolute_error(actual, baseline)


def describe_profiles(ratings, target, summarize):
    model = profile_model().fit(ratings, target)
    encoder, estimator = model.steps[0][1], model.steps[1][1]
    features = [
        (RATINGS.get(name, name), LEVELS.get(level, level))
        for name, categories in zip(ratings.columns, encoder.categories_)
        for level in categories
    ]
    tree = estimator.tree_
    leaves = estimator.apply(encoder.transform(ratings))
    profiles = []

    def visit(node, conditions):
        if tree.children_left[node] == tree.children_right[node]:
            group = target[leaves == node]
            profiles.append((np.median(group), conditions, group))
            return
        name, level = features[tree.feature[node]]
        visit(tree.children_left[node], conditions + [f"{name} rated other than {level}"])
        visit(tree.children_right[node], conditions + [f"{name} rated {level}"])

    visit(0, [])
    for _, conditions, group in sorted(profiles, key=lambda profile: -profile[0]):
        label = " and ".join(conditions) or "All projects"
        print(f"  - {label.capitalize()} ({len(group)} projects). {summarize(group)}")


def main():
    projects = load_projects()
    # Only project ratings enter the trees. Size sets the effort benchmark
    # and the defect denominator. Goal and ignored columns stay out of the trees.
    rating_names = [
        name for name in projects
        if not name[0].isupper() and not name.endswith(("X", "+", "-"))
        and projects[name].nunique(dropna=False) > 1
    ]
    ratings = projects[rating_names].fillna("?")

    print("1. What do the most over-budget projects have in common?")
    print("   The file has no approved budgets. I use expected staff-months at the")
    print("   same software size as a benchmark, estimated from all other projects.")
    effort_rows = projects[SIZE].gt(0) & projects[EFFORT].gt(0)
    effort_projects = projects.loc[effort_rows]
    effort_ratings = ratings.loc[effort_rows]
    gap = effort_targets(effort_projects)
    severe = np.quantile(gap, 0.75)
    print(f"   The largest gaps start at {np.exp(severe):.2f} times expected effort")
    print(f"   ({sum(gap >= severe)} of {len(gap)} projects). {sum(gap <= 0)} projects")
    print("   met or beat the benchmark. The ratings group the projects as follows.")

    def effort_summary(group):
        return (
            f"{sum(group >= severe)}/{len(group)} had a top-quarter gap, "
            f"{sum(group <= 0)}/{len(group)} met or beat the benchmark. "
            f"Median effort was {np.exp(np.median(group)):.2f} times expected."
        )

    describe_profiles(effort_ratings, gap, effort_summary)
    error, baseline = held_out_errors(effort_projects, effort_ratings, effort_targets)
    print(f"   On held-out projects, the average prediction error was a factor of")
    print(f"   {np.exp(error):.2f} with ratings and {np.exp(baseline):.2f} without them.")
    if error >= baseline:
        print("   Treat these effort profiles as descriptive. They did not improve prediction.")

    print("\n2. Why do some projects show far more bugs per thousand lines?")
    defect_rows = projects[SIZE].gt(0) & projects[DEFECTS].ge(0)
    defect_projects = projects.loc[defect_rows]
    defect_ratings = ratings.loc[defect_rows]
    density = defect_targets(defect_projects)
    lower, upper = np.quantile(density, [0.25, 0.75])
    print(f"   Across {len(density)} projects, the bottom quarter had {lower:.1f} or fewer")
    print(f"   defects per thousand lines and the top quarter had {upper:.1f} or more.")

    def defect_summary(group):
        return (
            f"Median {np.median(group):.1f} defects per thousand lines. "
            f"{sum(group >= upper)}/{len(group)} were in the top quarter."
        )

    describe_profiles(defect_ratings, density, defect_summary)
    error, baseline = held_out_errors(
        defect_projects, defect_ratings,
        lambda train, test: (defect_targets(train), defect_targets(test)),
    )
    print(f"   On held-out projects, predictions missed by {error:.1f} defects per")
    print(f"   thousand lines on average with ratings and {baseline:.1f} without them.")
    print("   The ratings show associations in this dataset. The file does not verify")
    print("   that these counts were observed after release or establish what caused them.")


if __name__ == "__main__":
    main()
