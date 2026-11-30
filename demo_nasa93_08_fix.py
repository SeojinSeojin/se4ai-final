"""Estimate small changes using historically observed rating levels to NASA software plans."""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneOut
from sklearn.pipeline import make_pipeline

DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
OUTCOMES = [EFFORT, DEFECTS]
LEVERS = {
    "pmat": "Process maturity",
    "acap": "Analyst capability",
    "pcap": "Programmer capability",
    "apex": "Applications experience",
    "plex": "Platform experience",
    "ltex": "Language and tool experience",
    "tool": "Software tool support",
}
LEVELS = dict(enumerate(("very low", "low", "nominal", "high", "very high", "extra high")))
RATINGS = dict(zip(("vl", "l", "n", "h", "vh", "xh"), LEVELS))


def load_archive():
    archive = pd.read_csv(DATA, dtype=str, keep_default_na=False)
    for name in archive:
        values = archive[name].str.strip().replace({"?": np.nan, "": np.nan})
        archive[name] = pd.to_numeric(values) if name[0].isupper() else values
    archive = archive.dropna(subset=[SIZE, *OUTCOMES])
    return archive.loc[archive[SIZE].gt(0)].reset_index(drop=True)


def predict(model, profiles):
    return pd.DataFrame(
        np.expm1(model.predict(profiles)).clip(min=0),
        index=profiles.index,
        columns=OUTCOMES,
    )


def demo_cases(archive, profiles):
    """Evaluate each example using a model trained on the other projects."""
    results = {goal: [] for goal in OUTCOMES}
    for train, test in LeaveOneOut().split(profiles):
        history = profiles.iloc[train]
        case = profiles.iloc[test]
        if case[list(LEVERS)].isna().any(axis=None):
            continue
        model = make_pipeline(SimpleImputer(strategy="median"), Ridge(alpha=2))
        model.fit(history, np.log1p(archive.iloc[train][OUTCOMES]))

        # Estimate peer outcomes at the example's scope before setting the targets.
        peers = predict(model, history.assign(**{SIZE: case[SIZE].iloc[0]}))
        baseline = predict(model, case).iloc[0]
        for goal, quantile in [(EFFORT, 0.50), (DEFECTS, 0.25)]:
            target = peers[goal].quantile(quantile)
            if baseline[goal] > target > 0:
                results[goal].append((baseline[goal] / target, case, history,
                                      model, baseline, target))
    return results


def show_fix(archive, cases, goal):
    if not cases:
        print("The archive did not produce an example above this target.")
        return

    # Use the median overrun and a lower-quartile defect gap for the examples.
    cases = sorted(cases, key=lambda entry: entry[0])
    _, case, history, model, baseline, target = cases[len(cases) // (2 if goal == EFFORT else 4)]
    scope = archive.loc[case.index[0], SIZE]
    project = archive.loc[case.index[0], "idX"]
    unit = "staff-months" if goal == EFFORT else "defects"
    benchmark = "peer median" if goal == EFFORT else "cutoff for the lowest-defect quarter of peers"
    print(f"Project {project} stands in for this case, at {scope:g} thousand lines of code.")
    print(f"Current estimate is {baseline[goal]:,.1f} {unit}. "
          f"The target is {target:,.1f} {unit}, the {benchmark} at that scope.")

    names = list(LEVERS)
    current = case.iloc[0][names]
    # Each proposed rating must occur in the archive for the same setting.
    options = [
        sorted({current[name], *history.loc[history[name].gt(current[name]), name]})
        for name in names
    ]
    bundles = pd.DataFrame(product(*options), columns=names)
    candidates = pd.DataFrame([case.iloc[0].to_dict()] * len(bundles), index=bundles.index)
    candidates[names] = bundles
    estimates = predict(model, candidates)
    estimates["changes"] = bundles.ne(current).sum(axis=1)
    estimates["steps"] = bundles.sub(current).sum(axis=1)
    order = ["changes", "steps", EFFORT] if goal == EFFORT else ["steps", EFFORT, "changes"]
    feasible = estimates.loc[estimates[goal].le(target)]
    if feasible.empty:
        print(f"None of the {len(bundles)} combinations reaches the target. "
              f"The best estimate is {estimates[goal].min():,.1f} {unit}.")
        return

    winner = feasible.sort_values(order).index[0]
    chosen = bundles.loc[winner]
    for name in chosen.index[chosen.ne(current)]:
        print(f"  {LEVERS[name]} from {LEVELS[current[name]]} to {LEVELS[chosen[name]]}.")
    result = estimates.loc[winner]
    print(f"Estimated effort moves from {baseline[EFFORT]:,.1f} to {result[EFFORT]:,.1f} "
          f"staff-months. Estimated defects move from {baseline[DEFECTS]:,.1f} "
          f"to {result[DEFECTS]:,.1f}.")
    steps = int(result["steps"])
    changes = int(result["changes"])
    print(f"Total rating steps {steps}. Settings changed {changes}. "
          f"This ranks first among {len(feasible)} combinations that meet the target.")


def main():
    archive = load_archive()
    inputs = [name for name in archive if not name.endswith(("+", "-", "X"))]
    profiles = archive[inputs].copy()
    for name in inputs:
        if name[0].islower():
            profiles[name] = profiles[name].map(RATINGS)
    profiles[SIZE] = np.log(archive[SIZE])
    cases = demo_cases(archive, profiles)

    print("NASA software planning examples")
    print("The archive supplies the example projects and planning targets. Each example "
          "uses estimates learned from the other projects.")
    print("Scope and project requirements stay fixed during the search. "
          "With no implementation prices in the archive, one rating step counts as one cost unit.")
    print("The search tries archived rating levels for each setting, including new combinations.")
    print("\n1. Smallest change to bring the proposal within budget")
    print("First minimize the number of settings changed, then the number of rating steps.")
    show_fix(archive, cases[EFFORT], EFFORT)
    print("\n2. Cheapest change to match the lowest-defect teams")
    print("First minimize rating steps, then estimated project effort.")
    show_fix(archive, cases[DEFECTS], DEFECTS)
    print("\nThese estimates reflect historical associations. Actual savings, defect "
          "reductions and implementation costs would need to be checked on the project.")


if __name__ == "__main__":
    main()
