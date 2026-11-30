"""Find small planning changes for an over-budget or high-defect project."""

from itertools import product

import pandas as pd

from demo_nasa93_01_remember import LEVELS
from demo_nasa93_02_guess import load_customers, planning_ratings
from demo_nasa93_04_flow import REVIEW_YEAR, TARGETS, estimate, fit_estimator
from demo_nasa93_06_justify import RATING_LABELS
from demo_nasa93_07_choose import SETUP, SIZE

EFFORT, DEFECTS = TARGETS
RANK = {level: rank for rank, level in enumerate(LEVELS)}
PEER_COUNT = 12


def alternatives(proposal, history):
    """Try all combinations of unchanged or improved setup ratings."""
    options = {}
    for field in SETUP:
        current = proposal[field]
        options[field] = [current] + sorted(
            level for level in history[field].dropna().unique()
            if current in RANK and level in RANK and RANK[level] > RANK[current]
        )
    setups = pd.DataFrame(product(*options.values()), columns=SETUP)
    candidates = setups.assign(**proposal.drop(labels=SETUP).to_dict())
    return candidates.reindex(columns=proposal.index)


def rank_changes(target, limit, proposal, before, history, models):
    candidates = alternatives(proposal, history)
    scores = pd.DataFrame(estimate(models, candidates), columns=TARGETS)
    steps = candidates[SETUP].apply(lambda column: column.map(RANK))
    changes = steps.sub(proposal[SETUP].map(RANK)).fillna(0)
    scores["ratings_changed"] = changes.ne(0).sum(axis=1)
    scores["rating_steps"] = changes.sum(axis=1)
    scores["added_effort"] = (scores[EFFORT] - before[EFFORT]).clip(lower=0)
    feasible = scores.loc[scores[target].le(limit)]
    if target == EFFORT:
        feasible = feasible.loc[feasible[DEFECTS].le(before[DEFECTS])]
        order = ["ratings_changed", "rating_steps", EFFORT, DEFECTS]
    else:
        order = ["added_effort", "ratings_changed", "rating_steps", DEFECTS]

    return candidates, changes, feasible.sort_values(order)


def show_fix(title, target, limits, projects, inputs, history, models, baseline):
    print(f"\n{title}")
    gaps = baseline[target] / limits[target]
    flagged = gaps.loc[gaps.gt(1)].sort_values(ascending=False)
    for row in flagged.index:
        proposal = inputs.loc[row]
        before = baseline.loc[row]
        limit = limits.at[row, target]
        candidates, changes, feasible = rank_changes(
            target, limit, proposal, before, history, models
        )
        if not feasible.empty:
            break
    else:
        print(f"No qualifying setup change for any of the {len(flagged)} "
              "examples above the target.")
        return

    print(f"Example project {projects.at[row, 'idX']} (CSV line "
          f"{projects.at[row, 'csv_line']}), with {proposal[SIZE]:g} thousand lines.")
    unit = "staff-months" if target == EFFORT else "expected defects"
    print(f"The estimate is {before[target]:,.1f} {unit} against a target of {limit:,.1f}.")
    best = feasible.iloc[0]
    print(f"Of {len(candidates) - 1:,} changes checked, the best fit is:")
    for field in changes.columns[changes.loc[best.name].ne(0)]:
        old = proposal[field]
        new = candidates.at[best.name, field]
        if field == "sced" and old == "l" and new == "n":
            print("  Replace the compressed schedule with a standard schedule.")
        else:
            print(f"  Raise {RATING_LABELS[field]} from {LEVELS[old]} to {LEVELS[new]}.")
    print(f"Estimated effort goes from {before[EFFORT]:,.1f} to {best[EFFORT]:,.1f} "
          f"staff-months and expected defects go from {before[DEFECTS]:,.1f} "
          f"to {best[DEFECTS]:,.1f}.")
    if target == DEFECTS:
        print(f"Estimated added project effort is {best['added_effort']:,.1f} staff-months.")


def main():
    projects = load_customers("nasa93dem.csv").dropna(subset=[SIZE])
    projects = projects.loc[projects[SIZE].gt(0)]
    inputs = planning_ratings(projects).assign(**{SIZE: projects[SIZE]})
    earlier = projects["YearX"].lt(REVIEW_YEAR)
    history = inputs.loc[earlier]
    review = inputs.loc[~earlier]
    outcomes = projects.loc[earlier, TARGETS]
    models = fit_estimator(history, outcomes)
    baseline = pd.DataFrame(estimate(models, review), index=review.index, columns=TARGETS)

    limits = []
    for _, proposal in review.iterrows():
        peers = history[SIZE].sub(proposal[SIZE]).abs().nsmallest(PEER_COUNT).index
        defect_rate = outcomes.loc[peers, DEFECTS] / history.loc[peers, SIZE]
        setups = history.loc[peers, SETUP].assign(**proposal.drop(labels=SETUP).to_dict())
        comparison = pd.DataFrame(estimate(models, setups[history.columns]),
                                  index=peers, columns=TARGETS)
        best_peers = defect_rate.nsmallest(PEER_COUNT // 4).index
        limits.append((comparison[EFFORT].quantile(.75),
                       comparison.loc[best_peers, DEFECTS].median()))
    limits = pd.DataFrame(limits, index=review.index, columns=TARGETS)

    print("NASA93 planning examples for Morgan")
    print(f"With no proposal or team details supplied, use later projects as examples "
          f"and fit the estimates on {len(history)} projects from before {REVIEW_YEAR}. "
          "For each question, show the largest percentage overrun with a qualifying fix.")
    print("Treat delivered code size as planned scope. Keep it, required reliability "
          "and other project constraints fixed while trying higher staffing and "
          "process ratings and a less compressed schedule.")
    print(f"For each target, score the setups of the {PEER_COUNT} earlier projects "
          "closest in size as if they were used on the example project.")
    print("Use the upper quartile of those effort estimates as the assumed budget. "
          "Prefer fewer rating changes, then fewer rating steps, while keeping "
          "expected defects at or below baseline.")
    print("For quality, take the three peers with the fewest recorded defects per "
          "thousand lines and use the median of their setup estimates as the target. "
          "Prefer the least added project effort, then fewer rating changes and steps.")
    for title, target in [
        ("1. What is the smallest change that brings the proposal within budget?", EFFORT),
        ("2. What is the cheapest change that meets the best teams' defect benchmark?", DEFECTS),
    ]:
        show_fix(title, target, limits, projects, inputs, history, models, baseline)

    print("\nProject effort is a cost proxy. Price any staffing, tooling or schedule "
          "changes separately. The archive contains expert defect estimates, so these "
          "scenarios give Morgan planning options to check against release bug counts.")


if __name__ == "__main__":
    main()
