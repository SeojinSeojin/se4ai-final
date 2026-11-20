"""Compare size-adjusted effort and recorded defect density in NASA93."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
LABELS = {
    "pmat": "process maturity",
    "rely": "required reliability",
    "data": "database size rating",
    "cplx": "product complexity",
    "time": "execution-time constraint",
    "stor": "storage constraint",
    "pvol": "platform volatility",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "software tool support",
    "sced": "schedule rating",
}
RATINGS = {
    "vl": "very low", "l": "low", "n": "nominal",
    "h": "high", "vh": "very high", "xh": "extra high",
    "missing": "missing",
}


def read_projects():
    projects = pd.read_csv(DATA, dtype=str, skipinitialspace=True)
    for name in projects:
        values = projects[name].str.strip().replace("?", np.nan)
        projects[name] = pd.to_numeric(values) if name[0].isupper() else values
    return projects


def report_effort(projects, ratings, folds):
    rows = projects.loc[projects[SIZE].gt(0) & projects[EFFORT].gt(0)]
    predicted = np.exp(cross_val_predict(
        LinearRegression(), np.log(rows[[SIZE]]), np.log(rows[EFFORT]), cv=folds
    ))
    ratio = rows[EFFORT] / predicted
    above = ratio.loc[ratio.gt(1)].sort_values(ascending=False)
    highest = above.head(int(np.ceil(len(rows) / 4)))
    within = ratio.loc[ratio.le(1)]

    print("1. What do projects far above expected effort have in common?")
    print("   The file has no approved budgets. Expected staff-months come from a")
    print("   size-only model trained on other projects for each prediction.")
    print(f"   The {len(highest)} biggest relative overruns used a median of "
          f"{highest.median():.1f} times expected effort.")
    print(f"   {len(within)} projects at or below expectation form the comparison group.")
    print("   Largest rating differences (share of projects in each group):")

    gaps = []
    for name in ratings:
        high_share = rows.loc[highest.index, name].value_counts() / len(highest)
        within_share = rows.loc[within.index, name].value_counts() / len(within)
        gap = high_share.subtract(within_share, fill_value=0)
        if gap.max() > 0:
            level = gap.idxmax()
            gaps.append((gap[level], name, level, high_share.get(level, 0),
                         within_share.get(level, 0)))
    for _, name, level, high, typical in sorted(gaps, reverse=True)[:4]:
        print(f"   - {LABELS.get(name, name).capitalize()} rated "
              f"{RATINGS.get(level, level)}: {high:.0%} vs {typical:.0%}.")
    print("   These are historical patterns against the size benchmark.")


def report_defects(projects, ratings, folds):
    rows = projects.loc[projects[SIZE].gt(0) & projects[DEFECTS].ge(0)]
    density = rows[DEFECTS] / rows[SIZE]
    inputs = rows[[SIZE, *ratings]]
    model = make_pipeline(
        ColumnTransformer([
            ("size", SimpleImputer(strategy="median"), [SIZE]),
            ("ratings", make_pipeline(
                SimpleImputer(strategy="constant", fill_value="missing"),
                OneHotEncoder(handle_unknown="ignore"),
            ), ratings),
        ]),
        DecisionTreeRegressor(max_depth=2, min_samples_leaf=10, random_state=42),
    )
    predicted = cross_val_predict(model, inputs, density, cv=folds)
    baseline = cross_val_predict(DummyRegressor(strategy="median"), inputs, density, cv=folds)
    error = np.abs(density - predicted).mean()
    baseline_error = np.abs(density - baseline).mean()
    lower, upper = density.quantile([0.25, 0.75])

    print("\n2. Why do some projects have far more bugs per thousand lines?")
    print(f"   The middle half of the {len(rows)} projects recorded "
          f"{lower:.1f} to {upper:.1f} defects per thousand lines.")
    print("   The file gives defect counts without identifying which defects shipped.")
    print(f"   On held-out projects the model missed by {error:.1f} defects per")
    print(f"   thousand lines on average, versus {baseline_error:.1f} using the "
          "historical median.")
    if error >= baseline_error:
        print("   The model did not improve on the median, so treat its groups as exploratory.")

    model.fit(inputs, density)
    transform, regressor = model.steps[0][1], model.steps[1][1]
    encoder = transform.named_transformers_["ratings"].named_steps["onehotencoder"]
    columns = [(SIZE, None)] + [
        (name, level) for name, levels in zip(ratings, encoder.categories_) for level in levels
    ]
    tree = regressor.tree_

    def describe(node, conditions):
        feature = tree.feature[node]
        if tree.children_left[node] == tree.children_right[node]:
            group = " and ".join(conditions) or "all projects"
            print(f"   - {group}: {tree.value[node].item():.1f} defects per "
                  f"thousand lines ({tree.n_node_samples[node]} projects).")
            return

        name, level = columns[feature]
        if name == SIZE:
            limit = tree.threshold[node]
            left, right = f"at most {limit:.1f} thousand lines", f"over {limit:.1f} thousand lines"
        else:
            label, rating = LABELS.get(name, name), RATINGS.get(level, level)
            left, right = f"{label} other than {rating}", f"{rating} {label}"
        describe(tree.children_left[node], [*conditions, left])
        describe(tree.children_right[node], [*conditions, right])

    print("   Average defect density in the groups the model found:")
    describe(0, [])
    print("   The ratings flag associations. The records alone cannot establish causes.")


def main():
    projects = read_projects()
    ratings = [
        name for name in projects
        if not name[0].isupper() and not name.endswith(("+", "-", "X"))
        and projects[name].nunique() > 1
    ]
    folds = KFold(n_splits=5, shuffle=True, random_state=42)
    report_effort(projects, ratings, folds)
    report_defects(projects, ratings, folds)


if __name__ == "__main__":
    main()
