"""Find low-cost changes to NASA software project plans in a historical replay."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
LEVELS = dict(zip(("vl", "l", "n", "h", "vh", "xh"),
                  ("very low", "low", "nominal", "high", "very high", "extra high")))
RANK = {level: rank for rank, level in enumerate(LEVELS)}
ACTIONS = {
    "pmat": "process maturity",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "software tool support",
}


def load_projects():
    projects = pd.read_csv(DATA, dtype=str)
    for name in projects:
        values = projects[name].str.strip().replace("?", np.nan)
        projects[name] = pd.to_numeric(values) if name[0].isupper() else values
    return projects.dropna(subset=[SIZE, EFFORT, DEFECTS]).loc[lambda rows: rows[SIZE] > 0]


def fit_model(history, features):
    categories = [name for name in features if name[0].islower()]
    numbers = [name for name in features if name[0].isupper()]
    preparation = ColumnTransformer([
        ("ratings", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                  OneHotEncoder(handle_unknown="ignore")), categories),
        ("numbers", SimpleImputer(strategy="median"), numbers),
    ])
    model = make_pipeline(preparation, Ridge(alpha=2, solver="lsqr"))
    # Modeling rates gives delivered size an explicit role in the estimates.
    rates = history[[EFFORT, DEFECTS]].div(history[SIZE], axis=0)
    return model.fit(model_inputs(history, features), np.log1p(rates))


def model_inputs(rows, features):
    inputs = rows[features].copy()
    inputs[SIZE] = np.log(inputs[SIZE])
    return inputs


def score(model, rows, features):
    rates = np.expm1(model.predict(model_inputs(rows, features))).clip(min=0)
    return pd.DataFrame(rates, columns=[EFFORT, DEFECTS]).mul(
        rows[SIZE].to_numpy(), axis=0
    )


def find_changes(history, project, features):
    """Score plans with observed combinations of controllable ratings."""
    editable = list(ACTIONS)
    current = project.iloc[0][editable].map(RANK)
    bundles = history[editable].dropna().drop_duplicates()
    steps = bundles.apply(lambda column: column.map(RANK)).subtract(current)
    upgrades = steps.ge(0).all(axis=1) & steps.sum(axis=1).gt(0)
    bundles, steps = bundles.loc[upgrades], steps.loc[upgrades]

    plans = pd.concat([project] * (len(bundles) + 1), ignore_index=True)
    plans.loc[1:, editable] = bundles.to_numpy()
    estimates = score(fit_model(history, features), plans, features)
    estimates["steps"] = np.r_[0, steps.sum(axis=1).to_numpy()]
    estimates["changes"] = np.r_[0, steps.gt(0).sum(axis=1).to_numpy()]
    return plans, estimates


def answer(projects, features, case_id, goal, quantile):
    project = projects.loc[projects["idX"].eq(case_id)]
    history = projects.drop(index=project.index)
    size = project[SIZE].iat[0]
    peers = history.loc[history[SIZE].between(size / 2, size * 2)]
    rates = peers[goal] / peers[SIZE]
    limit = rates.quantile(quantile) * size
    plans, estimates = find_changes(history, project, features)
    before = estimates.iloc[0]
    label, unit, benchmark = {
        EFFORT: ("Proposal budget", "staff-months", "median effort per thousand lines"),
        DEFECTS: ("Buggy team", "defects", "defect rate at the cutoff for the best quarter"),
    }[goal]

    print(f"\n{label} | Historical project {case_id} as a stand-in")
    print(f"  Scope is {size:g} thousand lines of code. The target is {limit:,.1f} {unit},")
    print(f"  based on the {benchmark} across {len(peers)} other projects")
    print("  between half and twice this size, scaled to the same scope.")
    print(f"  Current estimate is {before[goal]:,.1f} {unit}.")
    if before[goal] <= limit:
        print("  The current plan already meets the target.")
        return

    feasible = estimates.loc[estimates[goal].le(limit)]
    if feasible.empty:
        best = estimates[goal].min()
        print(f"  No change tested meets the target. The lowest estimate is {best:,.1f} {unit}.")
        return

    winner = feasible.sort_values(["steps", "changes", goal]).iloc[0]
    position = winner.name
    print(f"  Smallest change that meets the target ({int(winner['steps'])} rating steps)")
    for name, label in ACTIONS.items():
        old, new = plans.at[0, name], plans.at[position, name]
        if pd.notna(old) and old != new:
            print(f"    Raise {label} from {LEVELS[old]} to {LEVELS[new]}.")
    print(f"  Estimated effort goes from {before[EFFORT]:,.1f} to {winner[EFFORT]:,.1f} staff-months.")
    print(f"  Estimated defects go from {before[DEFECTS]:,.1f} to {winner[DEFECTS]:,.1f}.")


def main():
    projects = load_projects()
    features = [name for name in projects if not name.endswith(("+", "-", "X"))]
    features.append(SIZE)  # Treat planned scope as fixed in both decisions.
    print("NASA software planning | Two historical examples")
    print("No live proposal, team history, budget, or change prices were supplied.")
    print("Each step up a rating scale costs one point. Ties favor fewer changes,")
    print("then a better estimate. The model tries combinations seen in past projects")
    print("and holds scope, reliability requirements, and other project ratings fixed.")
    answer(projects, features, "55", EFFORT, 0.5)
    answer(projects, features, "46", DEFECTS, 0.25)
    print("\nThe estimates reflect historical associations. Confirm feasibility and")
    print("implementation costs before using these scenarios for budget approval.")


if __name__ == "__main__":
    main()
