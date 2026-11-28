"""Choose NASA93 team and process settings from historical project records."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import pairwise_distances
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.preprocessing import OneHotEncoder


SETUP = ["team", "pmat", "acap", "pcap", "tool", "sced"]
SETUP_NAMES = [
    "team cohesion", "process maturity", "analyst capability",
    "programmer capability", "tool support", "schedule rating",
]
RATINGS = {
    "vl": "very low", "l": "low", "n": "nominal", "h": "high",
    "vh": "very high", "xh": "extra high",
}


def read_projects():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    projects = pd.read_csv(path, dtype=str, keep_default_na=False)
    projects.columns = projects.columns.str.strip()
    for name in projects:
        values = projects[name].str.strip().replace("?", np.nan)
        projects[name] = pd.to_numeric(values) if name[0].isupper() else values
    inputs = [name for name in projects if name[-1] not in "+-X"]
    goals = [name for name in projects if name[-1] in "+-"]
    return projects, inputs, goals


def describe(setup):
    return ", ".join(
        f"{name} {RATINGS.get(rating, rating)}"
        for name, rating in zip(SETUP_NAMES, setup)
    )


def screen_setups(projects, inputs, goals):
    # The process ratings are assumed to be indexed. Only reveal goal values
    # when a record is selected, as if opening that project's outcome file.
    features = OneHotEncoder(sparse_output=False).fit_transform(projects[inputs])
    distances = pairwise_distances(features, metric="euclidean")
    groups = projects.groupby(SETUP).indices
    directions = np.array([1 if name.endswith("+") else -1 for name in goals])
    reviewed, opened, outcomes = [], [], []
    remaining = np.ones(len(projects), dtype=bool)
    leader, stable = None, 0

    while remaining.any() and len(reviewed) < 24:
        available = np.flatnonzero(remaining)
        if not opened:
            index = distances.mean(axis=1).argmin()
        elif len(opened) < 8:
            diversity = distances[np.ix_(available, opened)].min(axis=1)
            index = available[diversity.argmax()]
        else:
            # Favor promising records while giving uncertain predictions a chance.
            acquisition = predictions.mean(axis=0) + predictions.std(axis=0)
            index = available[acquisition[available].argmax()]

        remaining[index] = False
        reviewed.append(index)
        values = projects.iloc[index][goals].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            continue
        opened.append(index)
        outcomes.append((np.log1p(values) * directions).mean())
        model = RandomForestRegressor(
            n_estimators=100, min_samples_leaf=2, random_state=7,
        ).fit(features[opened], outcomes)
        predictions = np.array([tree.predict(features) for tree in model.estimators_])
        scores = predictions.mean(axis=0)
        eligible = {
            setup: scores[indices].mean() for setup, indices in groups.items()
            if np.isin(indices, opened).sum() >= 2
        }
        if eligible:
            winner = max(eligible, key=eligible.get)
            stable = stable + 1 if winner == leader else 1
            leader = winner
            if len(opened) >= 12 and stable >= 5:
                break

    return leader, reviewed, len(opened), stable


def assess_flight(projects, inputs):
    # Estimate outcomes at identical scope and a common mix of flight analogs.
    analogs = projects.loc[projects["rely"].isin(["h", "vh"])].dropna(
        subset=["Kloc+", "Effort-", "Defects-"]
    )
    size = analogs["Kloc+"].median()
    nearby = analogs.loc[analogs["Kloc+"].between(size / 2, size * 2)]
    budget = nearby["Effort-"].quantile(0.75)
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    encoder.fit(analogs[inputs])

    def design(rows):
        return np.column_stack([encoder.transform(rows[inputs]), np.log(rows["Kloc+"])])

    targets = np.log1p(analogs[["Effort-", "Defects-"]].to_numpy())
    features = design(analogs)
    model = Ridge(alpha=2)
    held_out = cross_val_predict(model, features, targets, cv=LeaveOneOut())
    effort_buffer = max(0, np.quantile(targets[:, 0] - held_out[:, 0], 0.9))
    model.fit(features, targets)

    estimates = []
    for setup, support in nearby.groupby(SETUP).size().items():
        if support < 2:
            continue
        scenario = nearby.assign(**dict(zip(SETUP, setup)), **{"Kloc+": size})
        predictions = model.predict(design(scenario))
        effort, defects = np.expm1(predictions).mean(axis=0)
        buffered_effort = np.expm1(predictions[:, 0] + effort_buffer).mean()
        estimates.append((setup, support, effort, defects, buffered_effort))

    return analogs, nearby, size, budget, estimates


def main():
    projects, inputs, goals = read_projects()
    leader, opened, usable, stable = screen_setups(projects, inputs, goals)
    print("1. Best overall setup with a small archive review")
    if leader is not None:
        print(f"   Focus on {describe(leader)}.")
    else:
        print("   Too few reviewed outcomes share a setup to recommend one.")
    print(f"   Opened {len(opened)} of {len(projects)} files ({usable} complete).")
    print(f"   Project IDs in review order: {', '.join(projects.iloc[opened]['idX'].astype(str))}.")
    reason = (
        "The same setup led after five consecutive reviews."
        if stable >= 5 else "The review ended before five consecutive reviews agreed."
    )
    print(f"   {reason}")
    print("   The ranking gives equal weight to proportional gains in delivered code,")
    print("   lower staff effort and fewer defects. Treat it as a historical shortlist.")
    print("   Every record has very high team cohesion, so the archive cannot compare")
    print("   different cohesion levels.")

    analogs, nearby, size, budget, estimates = assess_flight(projects, inputs)
    print("\n2. Fewest defects within a planning budget for a critical flight project")
    print(f"   Flight proxy: {len(analogs)} projects with high or very high required reliability.")
    print(f"   Assumed scope: {size:g} thousand lines of code (median of those projects).")
    print(f"   Assumed ceiling: {budget:,.1f} staff-months (upper quartile of {len(nearby)}")
    print("   comparable-size projects, within half to twice the assumed scope).")
    if not estimates:
        print("   No setup has two comparable-size precedents.")
        return

    feasible = [row for row in estimates if row[4] <= budget]
    if feasible:
        choice = min(feasible, key=lambda row: row[3])
        print(f"   Choose {describe(choice[0])}.")
    else:
        choice = min(estimates, key=lambda row: row[4])
        print("   No supported setup fits the ceiling with the effort allowance.")
        print(f"   The lowest buffered-effort option has {describe(choice[0])}.")
        under_ceiling = [row for row in estimates if row[2] <= budget]
        if under_ceiling:
            point_choice = min(under_ceiling, key=lambda row: row[3])
            if point_choice[0] == choice[0]:
                print("   It also has the fewest estimated defects among setups within")
                print("   the ceiling on the base effort estimate.")
            else:
                print(f"   On base effort alone, the fewest-defect option has {describe(point_choice[0])}.")
                print(f"   It estimates {point_choice[3]:,.0f} defects and {point_choice[2]:,.0f}")
                print(f"   staff-months, or {point_choice[4]:,.0f} with the allowance.")
    print(f"   Estimated {choice[3]:,.0f} defects and {choice[2]:,.0f} staff-months,")
    print(f"   rising to {choice[4]:,.0f} staff-months with the effort allowance.")
    print(f"   The setup has {choice[1]} comparable precedents. Reviewed {len(estimates)}")
    print("   setups with at least two precedents each. The allowance uses the 90th")
    print("   percentile of leave-one-project-out log effort forecast errors.")
    print("   These historical estimates cannot establish flight readiness or guarantee a budget.")


if __name__ == "__main__":
    main()
