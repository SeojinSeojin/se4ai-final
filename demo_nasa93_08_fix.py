"""Find small, historically observed changes to a NASA93 project setup."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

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
RATINGS = dict(zip(
    ("vl", "l", "n", "h", "vh", "xh"),
    ("very low", "low", "nominal", "high", "very high", "extra high"),
))
STEPS = {rating: step for step, rating in enumerate(RATINGS)}


def read_projects():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    data = pd.read_csv(path, dtype=str, keep_default_na=False)
    data.columns = data.columns.str.strip()
    for name in data:
        values = data[name].str.strip().replace("?", np.nan)
        data[name] = pd.to_numeric(values) if name[0].isupper() else values
    inputs = [name for name in data if name[-1] not in "+-X"]
    data = data.dropna(subset=[SIZE, EFFORT, DEFECTS]).reset_index(drop=True)
    # Size is a delivered goal in MOOT, but a fixed scope assumption here.
    features = data[inputs].assign(**{SIZE: np.log1p(data[SIZE])})
    return data, features


def estimator(features):
    numeric = [name for name in features if name[0].isupper()]
    symbolic = [name for name in features if name[0].islower()]
    preprocess = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), numeric),
        ("symbolic", make_pipeline(
            SimpleImputer(strategy="constant", fill_value="missing"),
            OneHotEncoder(handle_unknown="ignore"),
        ), symbolic),
    ])
    return make_pipeline(preprocess, Ridge(alpha=1, solver="lsqr"))


def choose_example(projects, features, predictions, outcome, quantile, exclude):
    examples = []
    for index, project in projects.iterrows():
        if index == exclude or project[list(LEVERS)].isna().any():
            continue
        size = project[SIZE]
        peers = projects.drop(index)
        peers = peers.loc[peers[SIZE].between(size / 2, size * 2)]
        if len(peers) < 10:
            continue
        target = peers[outcome].quantile(quantile)
        baseline = predictions.loc[index, outcome]
        if min(project[outcome], baseline) > target:
            result = search(projects, features, index, outcome, target)
            best = result[-1]
            if best is not None:
                examples.append((best[0], -baseline / target, index, target, len(peers), result))
    # Show a qualifying case with a simple fix. Break ties by proportional overrun.
    return min(examples)[2:] if examples else None


def search(projects, features, index, outcome, target):
    history = projects.drop(index)
    model = estimator(features).fit(
        features.drop(index), np.log1p(history[[EFFORT, DEFECTS]])
    )
    original = features.loc[index]
    setups = history[list(LEVERS)].dropna().drop_duplicates()
    candidates = pd.DataFrame([original] * len(setups)).reset_index(drop=True)
    candidates[list(LEVERS)] = setups.reset_index(drop=True)
    estimates = pd.DataFrame(
        np.expm1(model.predict(candidates)).clip(min=0), columns=[EFFORT, DEFECTS]
    )
    baseline = np.expm1(model.predict(features.loc[[index]])[0]).clip(min=0)
    options = []
    for position, setup in candidates.iterrows():
        changes = [name for name in LEVERS if setup[name] != original[name]]
        if not changes or estimates.loc[position, outcome] > target:
            continue
        steps = sum(abs(STEPS[setup[name]] - STEPS[original[name]]) for name in changes)
        cost = (len(changes), steps) if outcome == EFFORT else (steps, len(changes))
        options.append((cost, estimates.loc[position, outcome], position, changes, steps))
    return original, candidates, estimates, baseline, min(options, default=None)


def report(projects, features, predictions, outcome, quantile, exclude=None):
    example = choose_example(projects, features, predictions, outcome, quantile, exclude)
    if example is None:
        print("No over-target historical example had an observed setup that met the target.")
        return None
    index, target, peer_count, result = example
    project = projects.loc[index]
    original, candidates, estimates, baseline, best = result
    is_budget = outcome == EFFORT
    measure = "staff-months" if is_budget else "defects"
    goal = "Assumed budget ceiling" if is_budget else "Best-team benchmark"
    percentile = "75th percentile" if is_budget else "25th percentile"
    print(f"Historical example {project['idX']}, at {project[SIZE]:g} thousand lines of code.")
    print(f"{goal} is {target:,.1f} {measure}, the {percentile} among")
    print(f"{peer_count} other projects between half and twice this size.")
    print(f"The current setup estimates {baseline[0]:,.1f} staff-months "
          f"and {baseline[1]:,.1f} defects.")

    _, _, position, changes, steps = best
    print("Recommended change" if len(changes) == 1 else "Recommended changes")
    for name in changes:
        before = RATINGS[original[name]]
        after = RATINGS[candidates.loc[position, name]]
        print(f"  Move {LEVERS[name]} from {before} to {after}.")
    effort, defects = estimates.loc[position]
    print(f"The revised setup estimates {effort:,.1f} staff-months "
          f"and {defects:,.1f} defects.")
    settings = "setting" if len(changes) == 1 else "settings"
    levels = "level" if steps == 1 else "levels"
    print(f"This changes {len(changes)} {settings} by {steps} rating {levels} in total.")
    if is_budget:
        print("Smallest means the fewest settings changed, then the fewest rating levels moved.")
    else:
        print("Cheapest means the fewest rating levels moved, then the fewest settings changed.")
        print("Each rating level counts equally because the data has no implementation costs.")
    return index


def main():
    projects, features = read_projects()
    outcomes = [EFFORT, DEFECTS]
    predictions = pd.DataFrame(
        np.expm1(cross_val_predict(
            estimator(features), features, np.log1p(projects[outcomes]), cv=LeaveOneOut()
        )).clip(min=0),
        columns=outcomes,
    )
    print("NASA93 planning examples")
    print("The proposal, team and targets are illustrative because none were supplied.")
    print("For each question, the demo shows an over-target case with the lowest-cost")
    print("qualifying fix under that question's definition of cost.")
    print("The search tries team and process setups seen in other projects, holding")
    print("software size and project requirements fixed. Each example is left out of its model.")
    print("\n1. What is the smallest change that brings the proposal within budget?")
    proposal = report(projects, features, predictions, EFFORT, 0.75)
    print("\n2. What is the cheapest change that brings defects in line with the best teams?")
    report(projects, features, predictions, DEFECTS, 0.25, exclude=proposal)
    print("\nThese are estimates from historical associations. Actual savings and defect")
    print("reductions depend on how the team implements the changes.")


if __name__ == "__main__":
    main()
