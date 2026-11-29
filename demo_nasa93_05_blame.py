"""Find project profiles associated with excess effort and high defect density."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, LeaveOneOut, StratifiedKFold
from sklearn.model_selection import cross_val_predict, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

DATA = Path(__file__).with_name("data") / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
NAMES = {
    "prec": "familiarity with this kind of project",
    "flex": "development flexibility",
    "resl": "architecture and risk resolution",
    "team": "team cohesion",
    "pmat": "process maturity",
    "rely": "required software reliability",
    "data": "database size relative to code size",
    "cplx": "product complexity",
    "ruse": "required reusability",
    "docu": "documentation match to life-cycle needs",
    "time": "execution time constraint",
    "stor": "storage constraint",
    "pvol": "platform volatility",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "pcon": "personnel continuity",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "use of software tools",
    "site": "multisite development support",
    "sced": "required development schedule",
}
LEVELS = {
    "vl": "very low", "l": "low", "n": "nominal", "h": "high",
    "vh": "very high", "xh": "extra high", "?": "unrecorded",
}


def read_projects():
    projects = pd.read_csv(DATA, dtype=str).apply(lambda col: col.str.strip())
    projects = projects.replace("?", np.nan)
    projects = projects.loc[:, ~projects.columns.str.endswith("X")]
    for column in projects:
        if column[0].isupper():
            projects[column] = pd.to_numeric(projects[column])
        else:
            projects[column] = projects[column].fillna("?")
    return projects


def model_for(features, tree):
    ratings = [name for name in features if name[0].islower()]
    sizes = [SIZE] if SIZE in features else []
    encoding = ColumnTransformer([
        ("rating", OneHotEncoder(handle_unknown="ignore"), ratings),
        ("size", "passthrough", sizes),
    ])
    return make_pipeline(encoding, tree)


def leaf_profiles(model, features):
    """Return the fitted tree's leaf descriptions and matching project masks."""
    encoding, estimator = model.steps[0][1], model.steps[1][1]
    tree = estimator.tree_
    ratings = encoding.transformers_[0][2]
    splits = [
        (NAMES.get(name, name), LEVELS.get(level, level))
        for name, levels in zip(ratings, encoding.named_transformers_["rating"].categories_)
        for level in levels
    ]
    leaves = estimator.apply(encoding.transform(features))

    def walk(node, conditions):
        if tree.children_left[node] == tree.children_right[node]:
            yield " and ".join(conditions) or "all projects", leaves == node
            return
        feature = tree.feature[node]
        if feature == len(splits):
            cutoff = tree.threshold[node]
            left = f"code size at most {cutoff:,.1f} thousand lines"
            right = f"code size above {cutoff:,.1f} thousand lines"
        else:
            name, level = splits[feature]
            left, right = f"{name} other than {level}", f"{name} rated {level}"
        yield from walk(tree.children_left[node], [*conditions, left])
        yield from walk(tree.children_right[node], [*conditions, right])

    return list(walk(0, []))


def explain_effort(projects, ratings):
    rows = projects.loc[(projects[SIZE] > 0) & (projects[EFFORT] > 0)]
    size = np.log(rows[[SIZE]])
    effort = np.log(rows[EFFORT])
    expected = np.exp(cross_val_predict(
        LinearRegression(), size, effort, cv=LeaveOneOut()
    ))
    ratio = rows[EFFORT] / expected
    cutoff = max(1.2, ratio.quantile(0.75))
    severe = ratio >= cutoff
    on_budget = ratio.between(0.8, 1.2) & ~severe
    selected = severe | on_budget
    features, target = rows.loc[selected, ratings], severe[selected]

    print("1. What do the biggest effort overruns have in common?")
    print("   Approved budgets are unavailable. I estimated typical staff-months")
    print("   from code size on a log scale, leaving each project out of its own estimate.")
    print(f"   Among {len(rows)} projects, {severe.sum()} used at least "
          f"{cutoff:.2f} times typical effort (roughly the worst quarter).")
    print(f"   {on_budget.sum()} came within 20% of typical effort. "
          "The comparison uses these two groups.")
    model = model_for(features, DecisionTreeClassifier(
        max_depth=2, min_samples_leaf=7, random_state=93
    ))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=93)
    accuracy = cross_val_score(model, features, target, cv=folds,
                               scoring="balanced_accuracy").mean()
    model.fit(features, target)
    profiles = leaf_profiles(model, features)
    rule, match = max(profiles, key=lambda item: target[item[1]].mean())
    if not match.all():
        print(f"   The profile most concentrated among the biggest overruns was {rule}.")
        print(f"   It covered {target[match].sum()} of {severe.sum()} big overruns "
              f"and {(~target[match]).sum()} of {on_budget.sum()} near-benchmark projects.")
        print(f"   Median effort was {ratio[selected][match].median():.2f} times the benchmark "
              f"in that profile and {ratio[selected][~match].median():.2f} outside it.")
    else:
        print("   The ratings did not produce a distinct overrun profile.")
    print(f"   Across held-out folds the rules averaged {accuracy:.0%} accuracy "
          "with equal weight per group (50% chance baseline).")


def explain_defects(projects, ratings):
    rows = projects.loc[(projects[SIZE] > 0) & (projects[DEFECTS] >= 0)]
    features = rows[[*ratings, SIZE]]
    density = rows[DEFECTS] / rows[SIZE]
    model = model_for(features, DecisionTreeRegressor(
        criterion="absolute_error", max_depth=2, min_samples_leaf=8, random_state=93
    ))
    folds = KFold(n_splits=5, shuffle=True, random_state=93)
    error = -cross_val_score(model, features, density, cv=folds,
                             scoring="neg_mean_absolute_error").mean()
    baseline = -cross_val_score(DummyRegressor(strategy="median"), features,
                                density, cv=folds, scoring="neg_mean_absolute_error").mean()
    model.fit(features, density)
    profiles = leaf_profiles(model, features)

    print("\n2. Why do some projects record far more bugs per thousand lines?")
    print(f"   Across {len(rows)} projects the recorded rate ranged from "
          f"{density.min():.1f} to {density.max():.1f} defects per thousand lines.")
    if len(profiles) > 1:
        ordered = sorted(profiles, key=lambda item: density[item[1]].median())
        for label, (rule, match) in [("Highest", ordered[-1]), ("Lowest", ordered[0])]:
            print(f"   {label}-density profile: {rule}.")
            print(f"   Median {density[match].median():.1f} defects per thousand lines "
                  f"across {match.sum()} projects.")
    else:
        print("   The project characteristics did not produce distinct defect profiles.")
    print(f"   On held-out projects, the average error was {error:.1f} defects per "
          f"thousand lines, versus {baseline:.1f} from using the typical rate alone.")
    print("   These historical patterns are associations. The file does not establish")
    print("   what caused the defects or whether they were found after shipment.")


def main():
    projects = read_projects()
    ratings = [
        name for name in projects if name[0].islower() and not name.endswith(("+", "-"))
        and projects[name].nunique() > 1
    ]
    explain_effort(projects, ratings)
    explain_defects(projects, ratings)


if __name__ == "__main__":
    main()
