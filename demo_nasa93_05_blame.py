"""Explain unusually high staffing and modeled defect density in NASA93dem."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import balanced_accuracy_score, mean_absolute_error
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
RATINGS = {
    "prec": "experience with similar projects", "flex": "development flexibility",
    "resl": "architecture and risk resolution", "team": "team cohesion",
    "pmat": "process maturity", "rely": "required reliability",
    "data": "database size", "cplx": "product complexity",
    "ruse": "required reuse", "docu": "documentation needs",
    "time": "execution-time constraints", "stor": "memory constraints",
    "pvol": "platform volatility", "acap": "analyst capability",
    "pcap": "programmer capability", "pcon": "staff continuity",
    "apex": "application experience", "plex": "platform experience",
    "ltex": "language and tool experience", "tool": "software tool support",
    "site": "multisite development support", "sced": "schedule rating",
}
LEVELS = {
    "vl": "very low", "l": "low", "n": "nominal", "h": "high",
    "vh": "very high", "xh": "extra high", "missing": "missing",
}


def read_projects():
    projects = pd.read_csv(DATA, dtype=str, keep_default_na=False)
    projects.columns = projects.columns.str.strip()
    projects = projects.loc[:, ~projects.columns.str.endswith("X")]
    for name in projects:
        projects[name] = projects[name].str.strip().replace({"?": np.nan, "": np.nan})
        if name[0].isupper():
            projects[name] = pd.to_numeric(projects[name])
    return projects


def tree_model(features, estimator):
    numeric = [name for name in features if name[0].isupper()]
    symbolic = [name for name in features if name not in numeric]
    return make_pipeline(
        ColumnTransformer([
            ("numeric", SimpleImputer(strategy="median"), numeric),
            ("symbolic", make_pipeline(
                SimpleImputer(strategy="constant", fill_value="missing"),
                OneHotEncoder(handle_unknown="ignore"),
            ), symbolic),
        ], verbose_feature_names_out=False),
        estimator,
    )


def leaf_profiles(model, features):
    """Yield plain-language split conditions and the rows in each fitted leaf."""
    transform, estimator = model.steps[0][1], model.steps[1][1]
    names = transform.get_feature_names_out()
    tree = estimator.tree_
    membership = estimator.apply(transform.transform(features))

    def walk(node, conditions):
        left = tree.children_left[node]
        if left == -1:
            yield " and ".join(conditions) or "All projects", membership == node
            return
        name = names[tree.feature[node]]
        label = RATINGS.get(name, name)
        if name[0].isupper():
            threshold = tree.threshold[node]
            low, high = f"{label} at most {threshold:.3g}", f"{label} above {threshold:.3g}"
        else:
            rating, level = name.rsplit("_", 1)
            label = RATINGS.get(rating, rating)
            value = LEVELS.get(level, level)
            low, high = f"{label} other than {value}", f"{label} rated {value}"
        yield from walk(left, [*conditions, low])
        yield from walk(tree.children_right[node], [*conditions, high])

    yield from walk(0, [])


def explain_effort(projects, features, groups):
    print("\n1. What did the projects with the biggest staffing overruns have in common?")
    usable = projects[SIZE].gt(0) & projects[EFFORT].gt(0)
    sample, ratings, profiles = projects.loc[usable], features.loc[usable], groups[usable]
    expected = np.exp(cross_val_predict(
        LinearRegression(), np.log(sample[[SIZE]]), np.log(sample[EFFORT]),
        groups=profiles, cv=LeaveOneGroupOut(),
    ))
    ratio = sample[EFFORT].to_numpy() / expected
    cutoff = np.quantile(ratio, 0.75)
    worst, within = ratio >= cutoff, ratio <= 1
    selected = worst | within
    ratings, profiles = ratings.loc[selected], profiles[selected]
    labels = worst[selected]

    print("   The file has no approved budgets. I used typical staffing for a project")
    print("   of the same code size as a stand-in, estimated from other rating profiles.")
    print(f"   The top quarter used at least {cutoff:.2f} times the size-based baseline.")
    print(f"   Compared {worst.sum()} biggest overruns (median {np.median(ratio[worst]):.2f}×)")
    print(f"   with {within.sum()} at or below baseline (median {np.median(ratio[within]):.2f}×).")
    print(f"   The comparison leaves out {(~selected).sum()} projects with smaller overruns.")

    model = tree_model(ratings, DecisionTreeClassifier(
        max_depth=2, min_samples_leaf=8, class_weight="balanced", random_state=42,
    ))
    predictions = cross_val_predict(model, ratings, labels, groups=profiles, cv=GroupKFold(5))
    score = balanced_accuracy_score(labels, predictions)
    model.fit(ratings, labels)
    leaves = sorted(leaf_profiles(model, ratings), key=lambda leaf: -labels[leaf[1]].mean())
    description, rows = leaves[0]
    print(f"   The strongest pattern was {description}. It appeared in")
    print(f"   {labels[rows].sum()} of {worst.sum()} large overruns and "
          f"{(~labels[rows]).sum()} of {within.sum()} projects at or below baseline.")
    print("   Project profiles, ordered by share with a large staffing overrun")
    for description, rows in leaves:
        print(f"   - {description.capitalize()}. {labels[rows].sum()} large overruns, "
              f"{(~labels[rows]).sum()} at or below baseline.")
    print(f"   Holding out groups with identical ratings, the rules averaged {score:.0%}")
    print("   accuracy across the two groups. Guessing one group gives 50%.")


def explain_defects(projects, features, groups):
    print("\n2. Why are some projects much buggier per thousand lines?")
    usable = projects[SIZE].gt(0) & projects[DEFECTS].ge(0)
    ratings, profiles = features.loc[usable], groups[usable]
    density = (projects.loc[usable, DEFECTS] / projects.loc[usable, SIZE]).to_numpy()
    print("   This file contains COQUALMO-generated defect counts. The patterns explain")
    print("   differences in modeled defect density. Actual shipped bugs are unmeasured.")
    print(f"   Across {len(density)} projects the median was {np.median(density):.1f} "
          f"modeled defects per 1,000 lines (range {density.min():.1f}–{density.max():.1f}).")

    model = tree_model(ratings, DecisionTreeRegressor(
        max_depth=2, min_samples_leaf=8, criterion="absolute_error", random_state=42,
    ))
    predictions = np.empty(len(density))
    baseline = np.empty(len(density))
    for train, test in GroupKFold(5).split(ratings, density, profiles):
        model.fit(ratings.iloc[train], density[train])
        predictions[test] = model.predict(ratings.iloc[test])
        baseline[test] = np.median(density[train])

    model.fit(ratings, density)
    print("   Typical modeled defect density by project profile")
    leaves = sorted(leaf_profiles(model, ratings), key=lambda leaf: -np.median(density[leaf[1]]))
    for description, rows in leaves:
        print(f"   - {description.capitalize()}. Median {np.median(density[rows]):.1f} "
              f"defects per 1,000 lines across {rows.sum()} projects.")
    error = mean_absolute_error(density, predictions)
    baseline_error = mean_absolute_error(density, baseline)
    print(f"   On held-out rating profiles the rules missed by {error:.1f} defects per")
    print(f"   1,000 lines on average. Using the training median missed by {baseline_error:.1f}.")
    if error >= baseline_error:
        print("   The profiles describe this sample. They performed worse than a single")
        print("   typical defect rate on projects with unfamiliar rating combinations.")


def main():
    projects = read_projects()
    features = projects.loc[:, ~projects.columns.str.endswith(("+", "-"))]
    groups = features.groupby(list(features.columns), dropna=False).ngroup().to_numpy()
    print(f"NASA93dem | {len(projects)} software projects")
    explain_effort(projects, features, groups)
    explain_defects(projects, features, groups)
    print("\nUse these associations as review prompts. The data cannot establish causes.")


if __name__ == "__main__":
    main()
