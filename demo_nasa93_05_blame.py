"""Compare effort against a size benchmark and explain recorded defect density."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
LABELS = {
    "prec": "similarity to past projects", "flex": "development flexibility",
    "resl": "architecture and risk resolution", "team": "team cohesion",
    "pmat": "process maturity", "rely": "required reliability",
    "data": "database size", "cplx": "product complexity",
    "ruse": "required reusability", "docu": "documentation",
    "time": "execution-time constraint", "stor": "memory constraint",
    "pvol": "platform volatility", "acap": "analyst capability",
    "pcap": "programmer capability", "pcon": "personnel continuity",
    "apex": "application experience", "plex": "platform experience",
    "ltex": "language and tool experience", "tool": "use of software tools",
    "site": "multisite development", "sced": "required development schedule",
}
RATINGS = dict(vl="very low", l="low", n="nominal", h="high",
               vh="very high", xh="extra high", missing="unrecorded")


def load_data():
    data = pd.read_csv(DATA, dtype=str, skipinitialspace=True)
    for column in data:
        values = data[column].str.strip().replace({"?": np.nan, "": np.nan})
        data[column] = pd.to_numeric(values) if column[0].isupper() else values
    return data


def fit_profile(features, outcome, tree, folds, score):
    numeric = [name for name in features if name[0].isupper()]
    symbolic = [name for name in features if not name[0].isupper()]
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    preprocessor = ColumnTransformer([
        ("numbers", SimpleImputer(strategy="median"), numeric),
        ("ratings", make_pipeline(
            SimpleImputer(strategy="constant", fill_value="missing"), encoder
        ), symbolic),
    ])
    model = make_pipeline(preprocessor, tree)
    validation = cross_val_score(model, features, outcome, cv=folds, scoring=score)
    return model.fit(features, outcome), validation.mean()


def describe_leaves(model, features):
    preprocessor, tree = model.steps[0][1], model.steps[1][1]
    transformed = preprocessor.transform(features)
    columns = preprocessor.get_feature_names_out()
    structure = tree.tree_
    membership = tree.apply(transformed)

    def walk(node, conditions):
        left, right = structure.children_left[node], structure.children_right[node]
        if left == right:
            yield " and ".join(conditions) or "All projects", membership == node
            return

        kind, name = columns[structure.feature[node]].split("__", 1)
        if kind == "ratings":
            field, rating = name.split("_", 1)
            label = LABELS.get(field, field)
            value = RATINGS.get(rating, rating)
            tests = (f"{label} differs from {value}", f"{label} is {value}")
        else:
            label = "code size in thousands of lines" if name == "Kloc+" else name
            threshold = structure.threshold[node]
            tests = (f"{label} is at most {threshold:g}", f"{label} exceeds {threshold:g}")
        yield from walk(left, [*conditions, tests[0]])
        yield from walk(right, [*conditions, tests[1]])

    return list(walk(0, []))


def explain_effort(data, drivers):
    projects = data.loc[(data["Kloc+"] > 0) & (data["Effort-"] > 0)]
    size = np.log(projects[["Kloc+"]])
    log_effort = np.log(projects["Effort-"])
    expected = np.exp(cross_val_predict(
        LinearRegression(), size, log_effort,
        cv=KFold(5, shuffle=True, random_state=93),
    ))
    ratio = projects["Effort-"] / expected
    count = len(projects) // 4
    high = ratio.nlargest(count).index
    near = np.log(ratio.drop(high)).abs().nsmallest(count).index
    comparison = high.append(near)
    features = projects.loc[comparison, drivers]
    outcome = features.index.isin(high)
    model, accuracy = fit_profile(
        features, outcome, DecisionTreeClassifier(max_depth=2, min_samples_leaf=7,
                                                   random_state=93),
        StratifiedKFold(5, shuffle=True, random_state=93), "balanced_accuracy",
    )

    print("1. What do the projects with the biggest effort overruns have in common?")
    print(f"   Approved budgets are unavailable. For each of {len(projects)} projects, "
          "we estimated typical staff-months from code size using other projects.")
    print(f"   The {count} largest overruns used a median {ratio.loc[high].median():.2f} "
          f"times expected effort. The {count} closest to the benchmark used "
          f"{ratio.loc[near].median():.2f} times expected effort at the median.")
    leaves = describe_leaves(model, features)
    for rule, members in sorted(leaves, key=lambda leaf: -outcome[leaf[1]].mean()):
        overruns = outcome[members].sum()
        print(f"   - {rule.capitalize()}: {overruns} big overruns and "
              f"{members.sum() - overruns} near-benchmark projects.")
    print(f"   On held-out projects, these ratings distinguished the two groups with "
          f"{accuracy:.0%} balanced accuracy (50% chance benchmark).")


def explain_defects(data, drivers):
    projects = data.loc[(data["Kloc+"] > 0) & (data["Defects-"] >= 0)]
    density = projects["Defects-"] / projects["Kloc+"]
    features = projects[[*drivers, "Kloc+"]]
    folds = KFold(5, shuffle=True, random_state=93)
    model, score = fit_profile(
        features, density, DecisionTreeRegressor(max_depth=2, min_samples_leaf=8,
                                                 random_state=93),
        folds, "neg_mean_absolute_error",
    )
    baseline = -cross_val_score(DummyRegressor(strategy="median"), features,
                                density, cv=folds, scoring="neg_mean_absolute_error").mean()

    print("\n2. Why do some projects have far more bugs per thousand lines?")
    print(f"   Among {len(projects)} projects, the middle half had "
          f"{density.quantile(.25):.1f} to {density.quantile(.75):.1f} recorded defects "
          "per thousand lines. The CSV does not say when the defects were found.")
    leaves = describe_leaves(model, features)
    for rule, members in sorted(leaves, key=lambda leaf: -density[leaf[1]].mean()):
        print(f"   - {rule.capitalize()}: {density[members].mean():.1f} defects per "
              f"thousand lines on average across {members.sum()} projects.")
    print(f"   On held-out projects, predictions missed by {-score:.1f} defects per "
          f"thousand lines on average, versus {baseline:.1f} using the historical median.")
    print("   These patterns show which ratings go with higher or lower defect density. "
          "They cannot establish what caused the difference.")


def main():
    data = load_data()
    drivers = [name for name in data if not name.endswith(("+", "-", "X"))]
    explain_effort(data, drivers)
    explain_defects(data, drivers)


if __name__ == "__main__":
    main()
