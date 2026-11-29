"""Choose NASA software setups with a limited number of outcome lookups."""

import numpy as np
import pandas as pd

from demo_nasa93_01_remember import GOALS, load_customers
from demo_nasa93_02_guess import proposal_model
from demo_nasa93_05_blame import LEVELS, RATINGS


SIZE, EFFORT, DEFECTS = GOALS
TARGETS = [EFFORT, DEFECTS]
SETUP = ["team", "pmat", "resl", "acap", "pcap", "tool"]
STARTER = 12
BATCH = 4
LOOKUP_LIMIT = 28
FLIGHT_SIZE = 25.0


def learn_with_lookups(projects, profiles, model):
    shuffled = profiles.sample(frac=1, random_state=42)
    high_reliability = shuffled.index[shuffled["rely"].eq("vh")]
    batch = high_reliability[:4]
    batch = batch.append(shuffled.index.difference(batch, sort=False)[:STARTER - len(batch)])
    pending = shuffled.index
    outcomes = projects.iloc[:0][TARGETS]
    looked_up = 0
    while len(batch):
        outcomes = pd.concat([outcomes, projects.loc[batch, TARGETS].dropna()])
        looked_up += len(batch)
        pending = pending.drop(batch)
        if not outcomes.empty:
            model.fit(profiles.loc[outcomes.index], outcomes)
        count = min(BATCH, LOOKUP_LIMIT - looked_up, len(pending))
        if not count:
            break
        if outcomes.empty:
            batch = pending[:count]
            continue
        encoded = model[0].transform(profiles.loc[pending])
        votes = np.array([tree.predict(encoded) for tree in model[1].estimators_])
        scale = outcomes.max() - outcomes.min()
        disagreement = (votes.std(axis=0) / scale.replace(0, 1).to_numpy()).mean(axis=1)
        batch = pending[np.argsort(-disagreement, kind="stable")[:count]]
    return looked_up, outcomes


def estimate(model, profiles):
    return pd.DataFrame(model.predict(profiles), index=profiles.index, columns=TARGETS)


def describe_setup(row):
    for field in SETUP:
        value = row[field]
        print(f"  {RATINGS[field].capitalize()} — {LEVELS.get(value, 'unknown')}")


def main():
    projects = load_customers("nasa93dem.csv")
    profiles, model = proposal_model(projects)
    looked_up, outcomes = learn_with_lookups(projects, profiles, model)
    print(f"Simulated archive review: opened {looked_up} of {len(projects)} project outcomes "
          f"({len(outcomes)} had both effort and defect counts).")
    print("Started with a seeded sample that included very-high-reliability work. "
          "Later lookups focused on projects where the model's trees disagreed most.")
    if outcomes.empty:
        print("Neither choice can be estimated from the outcomes checked.")
        return

    candidates = profiles.dropna(subset=[SIZE, *SETUP])
    estimates = estimate(model, candidates)
    scores = estimates.assign(**{SIZE: candidates[SIZE]}).mul([-1, -1, 1])
    best = scores.rank(pct=True).mean(axis=1).idxmax()
    effort, defects = estimates.loc[best]
    print("\n1. Best overall balance in the archive")
    print("The ranking gives equal weight to delivering more code, using fewer "
          "staff-months and recording fewer defects.")
    print(f"At the winning profile's scope of {candidates.at[best, SIZE]:g} thousand lines, "
          f"the model estimates {effort:,.0f} staff-months and {defects:,.0f} recorded defects.")
    describe_setup(candidates.loc[best])

    flight = candidates.loc[candidates["rely"].eq("vh")]
    reference = flight.loc[[(flight[SIZE] - FLIGHT_SIZE).abs().idxmin()]].copy()
    reference[SIZE] = FLIGHT_SIZE
    bundles = flight[SETUP].drop_duplicates()
    proposals = reference.loc[reference.index.repeat(len(bundles))].set_axis(bundles.index)
    proposals[SETUP] = bundles
    flight_estimates = estimate(model, proposals)
    budget, reference_defects = estimate(model, reference).iloc[0]
    winner = flight_estimates.loc[flight_estimates[EFFORT].le(budget)].sort_values(
        [DEFECTS, EFFORT]
    ).index[0]
    effort, defects = flight_estimates.loc[winner]

    print("\n2. Fewest estimated defects within budget for a new flight project")
    print("Assumed scope is 25,000 lines and very high required reliability. "
          "Other project requirements follow the closest such historical project by size.")
    print(f"Without an approved budget, the comparison uses {budget:,.0f} staff-months, "
          "the estimate for that project's original setup at the assumed scope.")
    print(f"Of {len(bundles)} setups used on very-high-reliability projects, the lowest-defect "
          f"option within that cap comes to an estimated {effort:,.0f} staff-months and "
          f"{defects:,.0f} recorded defects. The reference setup is estimated at "
          f"{reference_defects:,.0f} defects.")
    describe_setup(proposals.loc[winner])
    print("Very high required reliability is a proxy for flight work. "
          "These historical estimates cannot certify flight readiness.")


if __name__ == "__main__":
    main()
