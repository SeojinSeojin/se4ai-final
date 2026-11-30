"""Find low-cost changes to a NASA93 project profile at a fixed software size."""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA = Path(__file__).with_name("data") / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
LEVELS = ("vl", "l", "n", "h", "vh", "xh")
LABELS = ("very low", "low", "nominal", "high", "very high", "extra high")
LEVERS = {
    "pmat": "process maturity",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "software tool support",
}


def load_projects():
    projects = pd.read_csv(DATA, dtype=str, keep_default_na=False)
    for name in projects:
        values = projects[name].str.strip().replace("?", np.nan)
        projects[name] = pd.to_numeric(values) if name[0].isupper() else values
    return projects


def fit_models(history):
    # Kloc is a MOOT goal. Here planned size is known up front and fixed
    # throughout the search, so it can be used to control for project scale.
    features = [
        name for name in history
        if name == SIZE or not name.endswith(("+", "-", "X"))
    ]
    numeric = [name for name in features if name[0].isupper()]
    symbolic = [name for name in features if name[0].islower()]
    inputs = history[features].copy()
    inputs[SIZE] = np.log(inputs[SIZE])
    preprocessing = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("symbolic", make_pipeline(
            SimpleImputer(strategy="constant", fill_value="unknown"),
            OneHotEncoder(handle_unknown="ignore"),
        ), symbolic),
    ])
    model = make_pipeline(preprocessing, Ridge(alpha=5, solver="lsqr"))
    # A joint fit uses the same inputs for two separate log-scale regressions.
    outcomes = np.log(history[EFFORT]), np.log1p(history[DEFECTS] / history[SIZE])
    model.fit(inputs, np.column_stack(outcomes))
    return features, model


def score_options(profile, history, features, model):
    editable = [name for name in LEVERS if profile[name] in LEVELS]
    options = []
    for name in editable:
        current = LEVELS.index(profile[name])
        observed = set(history[name])
        options.append([profile[name]] + [
            level for level in LEVELS[current + 1:] if level in observed
        ])

    candidates = pd.DataFrame(product(*options), columns=editable)
    for name in features:
        if name not in editable:
            candidates[name] = profile[name]

    steps = pd.DataFrame({
        name: candidates[name].map(LEVELS.index) - LEVELS.index(profile[name])
        for name in editable
    }, index=candidates.index)
    candidates["steps"] = steps.sum(axis=1)
    candidates["changes"] = (steps > 0).sum(axis=1)
    inputs = candidates[features].copy()
    inputs[SIZE] = np.log(inputs[SIZE])
    estimates = model.predict(inputs)
    candidates["effort"] = np.exp(estimates[:, 0])
    candidates["density"] = np.maximum(0, np.expm1(estimates[:, 1]))
    return candidates


def describe_change(profile, option):
    for name, description in LEVERS.items():
        if profile[name] in LEVELS and option[name] != profile[name]:
            before = LABELS[LEVELS.index(profile[name])]
            after = LABELS[LEVELS.index(option[name])]
            print(f"  Raise {description} from {before} to {after}.")
    print(f"  Total upgrade steps assumed for this change: {option['steps']}.")


def main():
    data = load_projects().dropna(subset=[SIZE, EFFORT, DEFECTS])
    data = data[(data[SIZE] > 0) & (data[EFFORT] > 0) & (data[DEFECTS] >= 0)]
    # Historical profiles stand in for the two clients' cases.
    proposal_id, team_id = "91", "14"
    budget = 90.0
    profiles = data.set_index("idX")
    history = data[~data["idX"].isin([proposal_id, team_id])]
    features, model = fit_models(history)
    benchmark = (history[DEFECTS] / history[SIZE]).quantile(0.25)

    print("NASA93 project estimates")
    print("Historical project profiles stand in for both cases. Project size is held fixed.")
    print("The search checks all combinations of upgrades to process, staffing and tool ratings.")
    print("Each rating step counts equally because NASA93 gives no intervention prices.")
    print(f"The estimates use {len(history)} other projects and reflect historical associations.")

    proposal = profiles.loc[proposal_id]
    options = score_options(proposal, history, features, model)
    baseline = options.iloc[0]
    print(f"\n1. Bring the proposal within budget (project {proposal_id}, "
          f"{proposal[SIZE]:g} thousand lines of code)")
    print(f"  Estimated effort is {baseline['effort']:.1f} staff-months against an assumed "
          f"{budget:g} staff-month cap.")
    feasible = options[options["effort"] <= budget]
    if baseline["effort"] <= budget:
        print("  The estimate is already within budget.")
    elif feasible.empty:
        print(f"  No upgrade combination meets the cap. Lowest estimate: "
              f"{options['effort'].min():.1f} staff-months.")
    else:
        fix = feasible.sort_values(["changes", "steps", "effort"]).iloc[0]
        describe_change(proposal, fix)
        print(f"  Estimated effort falls to {fix['effort']:.1f} staff-months.")

    team = profiles.loc[team_id]
    options = score_options(team, history, features, model)
    baseline = options.iloc[0]
    print(f"\n2. Match the best teams on defects (project {team_id}, "
          f"{team[SIZE]:g} thousand lines of code)")
    print(f"  Baseline estimate is {baseline['density']:.1f} defects per thousand lines. "
          f"The best historical quarter was at or below {benchmark:.1f}.")
    feasible = options[options["density"] <= benchmark]
    if baseline["density"] <= benchmark:
        print("  The estimate already meets the quality target.")
    elif feasible.empty:
        print(f"  No upgrade combination meets the target. Lowest estimate: "
              f"{options['density'].min():.1f} defects per thousand lines.")
    else:
        fix = feasible.sort_values(["steps", "effort", "changes", "density"]).iloc[0]
        describe_change(team, fix)
        print(f"  Estimated defects fall to {fix['density']:.1f} per thousand lines. "
              f"Estimated project effort moves from {baseline['effort']:.1f} "
              f"to {fix['effort']:.1f} staff-months.")


if __name__ == "__main__":
    main()
