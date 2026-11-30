"""Find small, modeled staffing and process changes for two NASA93 examples."""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE = "Kloc+"
EFFORT = "Effort-"
DEFECTS = "Defects-"
RATINGS = dict(vl="very low", l="low", n="nominal", h="high", vh="very high",
               xh="extra high")
LEVEL = {rating: step for step, rating in enumerate(RATINGS)}
# Illustrative implementation costs per rating step, in relative units.
LEVERS = {
    "pmat": ("Process maturity", 2),
    "acap": ("Analyst capability", 3),
    "pcap": ("Programmer capability", 3),
    "apex": ("Application experience", 2),
    "plex": ("Platform experience", 2),
    "ltex": ("Language and tool experience", 2),
    "tool": ("Tool support", 1),
}


def load_projects():
    projects = pd.read_csv(DATA, dtype=str)
    projects.columns = projects.columns.str.strip()
    for name in projects:
        values = projects[name].str.strip().replace({"?": np.nan, "": np.nan})
        projects[name] = pd.to_numeric(values) if name[0].isupper() else values
    return projects.set_index("idX")


def predict_options(history, project):
    inputs = [name for name in history if not name.endswith(("X", "+", "-"))]
    inputs.append(SIZE)  # Historical code size stands in for fixed planned scope.
    numeric = [name for name in inputs if name[0].isupper()]
    symbolic = [name for name in inputs if name[0].islower()]
    features = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("symbolic", make_pipeline(SimpleImputer(strategy="constant", fill_value="unknown"),
                                   OneHotEncoder(handle_unknown="ignore")), symbolic),
    ])

    choices = []
    for name in LEVERS:
        current = project[name]
        higher = [rating for rating in RATINGS if rating != current
                  and rating in history[name].values
                  and current in LEVEL and LEVEL[rating] > LEVEL[current]]
        choices.append([current, *higher])

    ratings = pd.DataFrame(product(*choices), columns=list(LEVERS))
    scenarios = pd.DataFrame([project.to_dict()] * len(ratings))
    scenarios[list(LEVERS)] = ratings
    estimates = pd.DataFrame(index=ratings.index)
    for outcome in (EFFORT, DEFECTS):
        known = history.dropna(subset=[outcome])
        model = make_pipeline(features, Ridge(alpha=5, solver="lsqr"))
        training = known[inputs].copy()
        training[SIZE] = np.log1p(training[SIZE])
        candidates = scenarios[inputs].copy()
        candidates[SIZE] = np.log1p(candidates[SIZE])
        model.fit(training, np.log1p(known[outcome]))
        estimates[outcome] = np.maximum(0, np.expm1(model.predict(candidates)))

    steps = pd.DataFrame(index=ratings.index)
    cost = pd.Series(0, index=ratings.index)
    for name, (_, weight) in LEVERS.items():
        steps[name] = ratings[name].map(LEVEL).sub(LEVEL.get(project[name], 0)).fillna(0)
        cost += steps[name].astype(int) * weight
    return ratings.join(estimates).assign(
        changed=steps.gt(0).sum(axis=1), steps=steps.sum(axis=1), cost=cost
    )


def show_result(project, options, target, outcome, order):
    baseline = options.iloc[0]
    unit = "staff-months" if outcome == EFFORT else "defects"
    print(f"  Current estimate {baseline[outcome]:,.1f} {unit}. "
          f"Target at most {target:,.1f} {unit}.")
    feasible = options[options[outcome] <= target]
    if feasible.empty:
        print(f"  None of the {len(options) - 1:,} upgrades tested meets the target. "
              f"The lowest estimate is {options[outcome].min():,.1f} {unit}.")
        return

    best = feasible.sort_values(order).iloc[0]
    if best["changed"] == 0:
        print("  The current plan already meets the target.")
        return
    for name, (label, _) in LEVERS.items():
        if pd.notna(project[name]) and best[name] != project[name]:
            print(f"  Raise {label.lower()} from {RATINGS[project[name]]} to {RATINGS[best[name]]}.")
    print(f"  Estimated effort {baseline[EFFORT]:,.1f} → {best[EFFORT]:,.1f} staff-months. "
          f"Estimated defects {baseline[DEFECTS]:,.1f} → {best[DEFECTS]:,.1f}.")
    print(f"  This changes {best['changed']:.0f} rating(s) by {best['steps']:.0f} total "
          f"level(s), at {best['cost']:.0f} relative cost units.")


def main():
    projects = load_projects()
    print("NASA93 budget and quality fixes")
    print("These examples use historical project profiles. Scope and requirements stay fixed.")
    print("The search tries upgrades to ratings seen in other projects, including combinations.")
    print("Per rating level, tool support costs 1 relative unit, process or experience costs 2,")
    print("and analyst or programmer capability costs 3. These are assumed implementation costs.")

    proposal_id, cap = "41", 700
    proposal = projects.loc[proposal_id]
    options = predict_options(projects.drop(proposal_id), proposal)
    print(f"\n1. Smallest budget fix for example proposal {proposal_id} "
          f"({proposal[SIZE]:g} thousand lines of code)")
    print("  Smallest means fewest ratings changed, then fewest rating levels moved.")
    show_result(proposal, options, cap, EFFORT, ["changed", "steps", "cost", EFFORT])

    team_id = "49"
    team = projects.loc[team_id]
    history = projects.drop(team_id)
    peers = history.loc[history["rely"].eq(team["rely"])].dropna(subset=[SIZE, DEFECTS])
    peers = peers.loc[peers[SIZE].gt(0)]
    closest = np.log(peers[SIZE] / team[SIZE]).abs().nsmallest(15).index
    density = peers.loc[closest, DEFECTS] / peers.loc[closest, SIZE]
    quality_target = density.quantile(0.25) * team[SIZE]
    options = predict_options(history, team)
    print(f"\n2. Cheapest quality fix for example team {team_id} "
          f"({team[SIZE]:g} thousand lines of code)")
    print(f"  This example recorded {team[DEFECTS]:,.0f} defects. The target is the cutoff "
          f"for the best quarter by defects per thousand lines among {len(density)} "
          "similarly sized projects with the same required reliability.")
    print("  Cheapest means lowest implementation cost, with ties favoring estimated staff time.")
    show_result(team, options, quality_target, DEFECTS, ["cost", EFFORT, "changed", DEFECTS])

    print("\nThese estimates come from historical associations. Check that the proposed ratings "
          "are achievable and price the changes before committing the budget.")


if __name__ == "__main__":
    main()
