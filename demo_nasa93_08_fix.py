"""Demonstrate budget and quality what-if decisions using NASA93 projects."""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder


SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
LEVERS = {
    "pmat": "process maturity",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "software tool support",
}
LEVELS = {
    "vl": "very low", "l": "low", "n": "nominal",
    "h": "high", "vh": "very high", "xh": "extra high",
}
RANK = {level: rank for rank, level in enumerate(LEVELS)}


def load_projects():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    projects = pd.read_csv(path, dtype=str)
    for column in projects:
        values = projects[column].str.strip().replace("?", np.nan)
        projects[column] = pd.to_numeric(values) if column[0].isupper() else values
    projects = projects.dropna(subset=[SIZE, EFFORT, DEFECTS])
    return projects.loc[projects[SIZE] > 0]


def fit_model(history, features, outcome):
    numeric = [column for column in features if column[0].isupper() and column != SIZE]
    symbolic = [column for column in features if column not in numeric and column != SIZE]
    encode = ColumnTransformer([
        ("size", FunctionTransformer(np.log), [SIZE]),
        ("numeric", SimpleImputer(strategy="median"), numeric),
        ("symbolic", make_pipeline(
            SimpleImputer(strategy="constant", fill_value="unknown"),
            OneHotEncoder(handle_unknown="ignore"),
        ), symbolic),
    ])
    model = make_pipeline(encode, Ridge(alpha=2))
    model.fit(history[features], np.log1p(outcome))
    return model


def options_for(case, peers, features):
    # Use ratings seen on comparably sized projects. Unknown current ratings stay fixed.
    levels = []
    for column in LEVERS:
        current = case[column]
        higher = [level for level in LEVELS
                  if current in RANK and RANK[level] > RANK[current]
                  and level in peers[column].values]
        levels.append([current, *higher])

    ratings = pd.DataFrame(product(*levels), columns=list(LEVERS))
    options = pd.DataFrame([case[features].to_dict()] * len(ratings))
    options[list(LEVERS)] = ratings
    changes = pd.DataFrame({
        column: ratings[column].map(RANK).sub(RANK.get(case[column], np.nan)).fillna(0)
        for column in LEVERS
    })
    return options, changes


def recommend(case, history, features, *, quality):
    # Log-size distance treats a doubling and a halving of size symmetrically.
    size_distance = np.log(history[SIZE] / case[SIZE]).abs()
    peers = history.loc[size_distance.nsmallest(20).index]
    effort = fit_model(history, features, history[EFFORT])
    options, changes = options_for(case, peers, features)
    estimates = pd.DataFrame({
        "effort": np.maximum(0, np.expm1(effort.predict(options))),
        "changes": changes.gt(0).sum(axis=1),
        "steps": changes.sum(axis=1),
    })
    if quality:
        density = history[DEFECTS] / history[SIZE]
        target = (peers[DEFECTS] / peers[SIZE]).quantile(0.25)
        model = fit_model(history, features, density)
        estimates["outcome"] = np.maximum(0, np.expm1(model.predict(options)))
        unit = "defects per thousand lines"
        objective = ["steps", "effort", "changes", "outcome"]
        threshold = "Best-team cutoff (lowest-defect quarter of size peers)"
    else:
        target = peers[EFFORT].median()
        estimates["outcome"] = estimates["effort"]
        unit = "staff-months"
        objective = ["changes", "steps", "effort"]
        threshold = "Demo budget (median effort of size peers)"

    print(f"Project {case['idX']}, {case[SIZE]:g} thousand lines of code.")
    print(f"{threshold} = {target:,.1f} {unit}.")
    baseline = estimates.at[0, "outcome"]
    print(f"With current ratings, estimated {baseline:,.1f} {unit}.")
    if baseline <= target:
        print("The estimate already meets the target. No change is needed.")
        return

    feasible = estimates.loc[estimates["outcome"] <= target]
    if feasible.empty:
        print("No tested change reaches the target. The closest option is below.")
        ranking = ["outcome", *[key for key in objective if key != "outcome"]]
        best = estimates.sort_values(ranking, kind="stable").iloc[0]
    else:
        best = feasible.sort_values(objective, kind="stable").iloc[0]
    what_if = options.loc[best.name]
    print(f"Ratings to upgrade = {int(best['changes'])}. "
          f"Total one-level upgrades = {int(best['steps'])}.")
    for column, label in LEVERS.items():
        if changes.at[best.name, column] > 0:
            print(f"  Upgrade {label} from {LEVELS[case[column]]} to {LEVELS[what_if[column]]}.")
    print(f"With these changes, estimated {best['outcome']:,.1f} {unit}.")
    if quality:
        print(f"Estimated project effort goes from {estimates.at[0, 'effort']:,.1f} "
              f"to {best['effort']:,.1f} staff-months.")


def main():
    projects = load_projects()
    features = [column for column in projects if not column.endswith(("+", "-", "X"))]
    # Treat planned source size as fixed and model its relationship on a log scale.
    features.append(SIZE)
    # Use historical problem cases to stand in for the absent live proposal and team.
    # Project 55 is a high-defect example (about 54 defects per thousand lines).
    buggy_index = projects.index[projects["idX"] == "55"].item()
    other = projects.drop(index=buggy_index)
    budget_index = (other[EFFORT] / other[SIZE]).idxmax()
    history = projects.drop(index=[budget_index, buggy_index])

    print("NASA93 budget and quality what-if analysis")
    print("Historical stand-ins are excluded from training and peer benchmarks. "
          "Peers are the 20 closest projects by relative code size.")
    print("Scope and requirements stay fixed. Search covers upgrades to adjustable "
          "ratings using levels found among peers.")
    print()
    print("1. Smallest change to bring the proposal within budget")
    print("Change the fewest ratings, then prefer the fewest rating steps.")
    recommend(projects.loc[budget_index], history, features, quality=False)
    print()
    print("2. Cheapest change to match our best teams on quality")
    print("Each one-level upgrade counts as one unit of change cost. "
          "When costs tie, prefer lower estimated project effort.")
    recommend(projects.loc[buggy_index], history, features, quality=True)
    print()
    print("The estimates reflect associations in historical projects. "
          "Actual improvement and implementation costs are unknown.")


if __name__ == "__main__":
    main()
