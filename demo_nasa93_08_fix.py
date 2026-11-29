"""Find low-change software plans using historical NASA project outcomes."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
OUTCOMES = [EFFORT, DEFECTS]
LEVERS = {
    "pmat": "process maturity",
    "tool": "software tool support",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
}
RATINGS = dict(zip(
    ("vl", "l", "n", "h", "vh", "xh"),
    ("very low", "low", "nominal", "high", "very high", "extra high"),
))
STEPS = {rating: index for index, rating in enumerate(RATINGS)}


def read_projects():
    projects = pd.read_csv(DATA, dtype=str).apply(lambda col: col.str.strip())
    projects = projects.replace("?", np.nan)
    for col in projects:
        if col[0].isupper() and not col.endswith("X"):
            projects[col] = pd.to_numeric(projects[col])
    return projects


def fit_model(history):
    features = [col for col in history if not col.endswith(("X", "+", "-"))]
    features.append(SIZE)  # Treat delivered size as fixed proposal scope.
    numeric = [col for col in features if col[0].isupper() and col != SIZE]
    symbolic = [col for col in features if not col[0].isupper()]
    encoder = ColumnTransformer([
        ("size", make_pipeline(SimpleImputer(strategy="median"),
                               FunctionTransformer(np.log1p), StandardScaler()), [SIZE]),
        ("numeric", make_pipeline(SimpleImputer(strategy="median"),
                                  StandardScaler()), numeric),
        ("symbolic", make_pipeline(
            SimpleImputer(strategy="constant", fill_value="unknown"),
            OneHotEncoder(handle_unknown="ignore")), symbolic),
    ])
    model = TransformedTargetRegressor(
        regressor=make_pipeline(encoder, Ridge(alpha=5)),
        func=np.log1p, inverse_func=np.expm1,
    )
    model.fit(history, history[OUTCOMES])
    return model


def evaluate_plans(model, history, case):
    # Try combinations seen together in past projects. Keep all other inputs fixed.
    baseline = case[list(LEVERS)]
    options = history[list(LEVERS)].dropna().drop_duplicates()
    cost_by_lever = options.apply(lambda col: col.map(STEPS)) - baseline.map(STEPS)
    upgrades = cost_by_lever.ge(0).all(axis=1)
    options = options.loc[upgrades]
    plans = pd.DataFrame([case.to_dict()] * (len(options) + 1))
    plans.loc[1:, list(LEVERS)] = options.to_numpy()
    plans["cost"] = [0, *cost_by_lever.loc[upgrades].sum(axis=1)]
    plans["changes"] = plans[list(LEVERS)].ne(baseline).sum(axis=1)
    plans[OUTCOMES] = np.maximum(0, model.predict(plans))
    return plans


def show_plan(plans, case, eligible, outcome):
    feasible = plans.loc[eligible & plans["cost"].gt(0)]
    if feasible.empty:
        print("No historically observed combination of upgrades meets the targets.")
        return
    best = feasible.sort_values(["cost", "changes", outcome]).iloc[0]
    for col, label in LEVERS.items():
        if case[col] != best[col]:
            print(f"  Raise {label} from {RATINGS[case[col]]} to {RATINGS[best[col]]}.")
    print(f"  Change cost: {best['cost']:.0f} rating steps.")
    print(f"  Model estimate after the change: {best[EFFORT]:,.1f} staff-months "
          f"and {best[DEFECTS]:,.0f} defects.")


def main():
    projects = read_projects()
    proposal = projects.loc[projects["idX"].eq("49")].iloc[0]
    team = projects.loc[projects["idX"].eq("57")].iloc[0]
    history = projects.loc[~projects["idX"].isin(["49", "57"])].dropna(subset=OUTCOMES)
    model = fit_model(history)
    proposal_plans = evaluate_plans(model, history, proposal)
    team_plans = evaluate_plans(model, history, team)
    budget = 250
    peers = history.loc[history[SIZE].between(team[SIZE] / 2, team[SIZE] * 2)]
    defect_target = (peers[DEFECTS] / peers[SIZE]).quantile(0.25) * team[SIZE]

    print("NASA93 software budget and quality review")
    print("These examples use two archived projects held out of model training.")
    print("The search keeps scope fixed and tries upgrade combinations seen in past projects.")
    print("Each rating step counts equally as a proxy for change cost. "
          "The estimates describe historical associations.")
    print(f"\n1. Bring the proposal within budget (project {proposal['idX']}).")
    print(f"  At {proposal[SIZE]:g} thousand lines, the current plan is estimated at "
          f"{proposal_plans.at[0, EFFORT]:,.1f} staff-months against an assumed "
          f"{budget}-staff-month cap.")
    if proposal_plans.at[0, EFFORT] <= budget:
        print("  The current plan meets the cap. No upgrade is needed.")
    else:
        show_plan(proposal_plans, proposal, proposal_plans[EFFORT].le(budget), EFFORT)

    print(f"\n2. Reach the best teams' defect levels (project {team['idX']}).")
    print(f"  The current setup is estimated at {team_plans.at[0, DEFECTS]:,.0f} defects "
          f"and {team_plans.at[0, EFFORT]:,.1f} staff-months.")
    print(f"  Target: at most {defect_target:,.0f} defects at the current size, based on "
          f"the lowest-defect quarter by defects per thousand lines among {len(peers)} "
          "projects between half and twice its size.")
    if team_plans.at[0, DEFECTS] <= defect_target:
        print("  The current setup meets the quality target. No upgrade is needed.")
    else:
        eligible = (team_plans[DEFECTS].le(defect_target)
                    & team_plans[EFFORT].le(team_plans.at[0, EFFORT]))
        print("  Keep estimated delivery effort at or below the current plan.")
        show_plan(team_plans, team, eligible, DEFECTS)


if __name__ == "__main__":
    main()
