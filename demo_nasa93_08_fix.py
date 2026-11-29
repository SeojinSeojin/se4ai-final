"""Find small, model-estimated changes for two illustrative NASA93 cases."""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE = "Kloc+"
EFFORT = "Effort-"
DEFECTS = "Defects-"
LEVELS = ("vl", "l", "n", "h", "vh", "xh")
RATING_NAMES = ("very low", "low", "nominal", "high", "very high", "extra high")
LEVERS = {
    "pmat": "process maturity",
    "tool": "development tool support",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
}


def read_projects():
    projects = pd.read_csv(DATA, dtype=str, skipinitialspace=True)
    for name in projects:
        values = projects[name].str.strip().replace("?", np.nan)
        projects[name] = pd.to_numeric(values) if name[0].isupper() else values
    return projects.dropna(subset=[SIZE, EFFORT, DEFECTS])


def fit_estimator(train, drivers, target):
    numeric = [name for name in drivers if name[0].isupper()]
    symbolic = [name for name in drivers if not name[0].isupper()]
    encoding = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("symbolic", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore"),
        ), symbolic),
    ])
    estimator = TransformedTargetRegressor(
        regressor=make_pipeline(encoding, Ridge(alpha=5.0)),
        func=np.log1p,
        inverse_func=np.expm1,
    )
    return estimator.fit(train[drivers], train[target])


def rank_cases(train, holdout, drivers, model, target, quantile):
    estimates = model.predict(holdout[drivers])
    cases = []
    for (_, project), estimate in zip(holdout.iterrows(), estimates):
        # Compare projects at similar scale, measured by relative size difference.
        distance = (np.log1p(train[SIZE]) - np.log1p(project[SIZE])).abs()
        peers = train.loc[distance.nsmallest(20).index]
        limit = peers[target].quantile(quantile)
        cases.append((estimate / limit, project, estimate, limit))
    return sorted(cases, key=lambda case: case[0], reverse=True)


def find_fix(project, train, drivers, model, limit, rank_by_size):
    options = []
    for name in LEVERS:
        current = project[name]
        choices = [(current, 0)]
        if current in LEVELS:
            start = LEVELS.index(current)
            observed = set(train[name].dropna())
            choices.extend((level, step - start) for step, level in enumerate(LEVELS)
                           if step > start and level in observed)
        options.append(choices)

    scenarios = []
    for combination in product(*options):
        changes = {name: level for name, (level, cost) in zip(LEVERS, combination) if cost}
        if changes:
            steps = sum(cost for _, cost in combination)
            priority = (len(changes), steps) if rank_by_size else (steps, len(changes))
            scenarios.append((priority, changes, steps))

    if not scenarios:
        return None, None

    inputs = pd.DataFrame([{**project[drivers].to_dict(), **changes}
                           for _, changes, _ in scenarios], columns=drivers)
    predictions = model.predict(inputs)
    results = [(priority, float(prediction), changes, steps)
               for (priority, changes, steps), prediction in zip(scenarios, predictions)]
    feasible = [result for result in results if result[1] <= limit]
    best = min(feasible, key=lambda result: (result[0], result[1]), default=None)
    closest = min(results, key=lambda result: (result[1], result[0]))
    return best, closest


def report(title, train, holdout, drivers, target, quantile, benchmark, unit):
    model = fit_estimator(train, drivers, target)
    cases = rank_cases(train, holdout, drivers, model, target, quantile)
    for ratio, project, estimate, limit in cases:
        if ratio <= 1:
            continue
        best, closest = find_fix(project, train, drivers, model, limit, target == EFFORT)
        if best is not None:
            break
    else:
        _, project, estimate, limit = cases[0]
        best, closest = find_fix(project, train, drivers, model, limit, target == EFFORT)
    print(f"\n{title}")
    print(f"Example project {project['idX']} has {project[SIZE]:g} thousand lines of code.")
    print(f"Current estimate is {estimate:,.1f} {unit}. "
          f"The {benchmark} is {limit:,.1f} {unit}.")
    if estimate <= limit:
        print("The current estimate already meets the target. No change is needed.")
        return

    if closest is None:
        print("There are no historically observed upgrades available for these ratings.")
        return
    if best is None:
        print("No tested upgrade reaches the target. The following option comes closest.")
    _, prediction, changes, steps = best or closest
    for name, new in changes.items():
        old_label = RATING_NAMES[LEVELS.index(project[name])]
        new_label = RATING_NAMES[LEVELS.index(new)]
        print(f"  Raise {LEVERS[name]} from {old_label} to {new_label}.")
    step_unit = "step" if steps == 1 else "steps"
    print(f"With this plan, the model estimates {prediction:,.1f} {unit} "
          f"({estimate - prediction:,.1f} fewer). It takes {steps} rating {step_unit}.")


def main():
    projects = read_projects()
    # Planned size is known for the what-if and is held fixed. Other goals and
    # ignored columns stay out of the model.
    drivers = [name for name in projects if not name.endswith(("+", "-", "X"))] + [SIZE]
    split = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_rows, case_rows = next(split.split(projects, groups=projects["idX"]))
    train, holdout = projects.iloc[train_rows], projects.iloc[case_rows]

    print("NASA93 software budget and quality review")
    print("No live proposal, team record, or approved budget was supplied. Each example "
          "uses the held-out project with the largest proportional overage a tested upgrade "
          "can close, or the largest overage if no upgrade closes one.")
    print("Targets use the 20 training projects closest in relative software size.")
    report("What is the smallest change that brings the proposal within budget?",
           train, holdout, drivers, EFFORT, 0.50, "benchmark budget (peer median)", "staff-months")
    report("What is the cheapest change that gets the team to the best teams' level?",
           train, holdout, drivers, DEFECTS, 0.25, "quality target (peer 25th percentile)", "defects")
    print("\nFor budget, smallest means changing the fewest ratings, then taking the fewest "
          "rating steps. For quality, cheapest means the fewest rating steps, since actual "
          "upgrade costs are unavailable.")
    print("Software size and other project inputs are held fixed in each comparison. "
          "The historical estimates show associations. Actual savings and defect reductions "
          "depend on what the upgrades achieve.")


if __name__ == "__main__":
    main()
