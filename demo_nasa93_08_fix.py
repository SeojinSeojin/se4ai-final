"""Find small, scope-preserving changes for two illustrative NASA93 projects."""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


LEVELS = ("vl", "l", "n", "h", "vh", "xh")
LEVEL_NAMES = ("very low", "low", "nominal", "high", "very high", "extra high")
LEVERS = {
    "pmat": "development process maturity",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "software tool support",
}
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"


def read_projects():
    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    projects = pd.read_csv(path, dtype=str).apply(lambda column: column.str.strip())
    projects = projects.replace("?", np.nan)
    for name in projects:
        if name[0].isupper():
            projects[name] = pd.to_numeric(projects[name])
    return projects


def fit_model(history, features, goal):
    numeric = [name for name in features if name[0].isupper()]
    symbolic = [name for name in features if name[0].islower()]
    prepare = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("symbolic", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore"),
        ), symbolic),
    ])
    model = make_pipeline(prepare, Ridge(alpha=5, solver="lsqr"))
    observed = history[goal].notna()
    model.fit(history.loc[observed, features], np.log1p(history.loc[observed, goal]))
    return model


def predict(model, rows):
    return np.maximum(0, np.expm1(model.predict(rows)))


def alternatives(project, history):
    choices = {}
    for name in LEVERS:
        current = project[name]
        if pd.isna(current):
            continue
        start = LEVELS.index(current)
        seen = set(history[name].dropna())
        choices[name] = [(current, 0)] + [
            (value, rank - start)
            for rank, value in enumerate(LEVELS)
            if rank > start and value in seen
        ]

    rows, costs = [], []
    for combination in product(*choices.values()):
        changes = {name: value for name, (value, _) in zip(choices, combination)}
        rows.append({**project.to_dict(), **changes})
        costs.append(sum(cost for _, cost in combination))
    return pd.DataFrame(rows, columns=project.index), np.asarray(costs)


def answer(projects, features, project_id, goal, quantile, title):
    example = projects.index[projects["idX"].eq(str(project_id))].item()
    project = projects.loc[example, features]
    history = projects.drop(index=example)
    peers = history.loc[history[SIZE].gt(0) & history[goal].notna()]
    size_distance = np.log(peers[SIZE] / project[SIZE]).abs()
    peers = peers.loc[size_distance.nsmallest(15).index]
    target = (peers[goal] / peers[SIZE]).quantile(quantile) * project[SIZE]

    model = fit_model(history, features, goal)
    rows, costs = alternatives(project, history)
    estimates = predict(model, rows)
    unit = "staff-months" if goal == EFFORT else "defects"

    print(f"\n{title}")
    print(f"Project {projects.at[example, 'idX']} is the example "
          f"({project[SIZE]:g} thousand lines of code). It recorded "
          f"{projects.at[example, goal]:,.1f} {unit}.")
    print(f"The model estimates {estimates[0]:,.1f} {unit} with the current plan. "
          f"The benchmark is {target:,.1f} {unit}.")
    if estimates[0] <= target:
        print("The current plan already meets the benchmark. No change is needed.")
        return

    feasible = np.flatnonzero(estimates <= target)
    if len(feasible):
        best = min(feasible, key=lambda i: (costs[i], estimates[i]))
        steps = "step" if costs[best] == 1 else "steps"
        print(f"Smallest change that meets the benchmark ({costs[best]} rating {steps})")
    else:
        best = min(range(len(rows)), key=lambda i: (estimates[i], costs[i]))
        print("None of the available changes meets the benchmark. "
              "The lowest estimate comes from the following plan.")
    for name, label in LEVERS.items():
        before, after = project[name], rows.at[best, name]
        if pd.notna(before) and before != after:
            print(f"  Raise {label} from {LEVEL_NAMES[LEVELS.index(before)]} "
                  f"to {LEVEL_NAMES[LEVELS.index(after)]}.")
    print(f"Estimated result is {estimates[best]:,.1f} {unit} at the same project size.")
    if goal == DEFECTS:
        effort_model = fit_model(history, features, EFFORT)
        effort_before, effort_after = predict(effort_model, rows.iloc[[0, best]])
        print(f"Estimated project effort moves from {effort_before:,.1f} "
              f"to {effort_after:,.1f} staff-months.")


def main():
    projects = read_projects()
    inputs = [name for name in projects if not name.endswith(("+", "-", "X"))]
    features = [*inputs, SIZE]
    print("NASA93 examples for budget and quality decisions")
    print("I chose two historical examples that miss their benchmarks and illustrate a feasible change. "
          "Each example is held out when fitting its model.")
    print("The budget benchmark uses the median effort per thousand lines. "
          "The quality benchmark uses the lowest-quarter cutoff for defects per thousand lines. "
          "Each comes from the 15 closest historical projects by size.")
    print("A one-level rating improvement counts as one step. "
          "Steps stand in for change cost because the data has no implementation prices.")
    answer(projects, features, 74, EFFORT, 0.5, "1. What is the smallest change to bring effort in line?")
    answer(projects, features, 48, DEFECTS, 0.25, "2. What is the cheapest change to reach top-team quality?")
    print("\nThese estimates describe patterns in historical projects. "
          "Actual results depend on how the changes are implemented.")


if __name__ == "__main__":
    main()
