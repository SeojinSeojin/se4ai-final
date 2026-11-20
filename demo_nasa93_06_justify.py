"""Explain a high NASA93 effort estimate and show the closest precedents."""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors

from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT, SIZE
from demo_nasa93_02_guess import make_estimator, proposal_drivers
from demo_nasa93_04_flow import TARGETS, decision
from demo_nasa93_05_blame import LEVELS, RATINGS


def explain_effort(model, profile, history, estimate):
    changes = []
    for rating, typical in history.mode().iloc[0].items():
        current = profile.iloc[0][rating]
        if pd.isna(current) or current == typical:
            continue
        comparison = profile.assign(**{rating: typical})
        difference = estimate - model.predict(comparison)[0]
        if difference > 0:
            changes.append((difference, rating, current, typical))

    print("We changed one rating at a time to its most common historical level.")
    for difference, rating, current, typical in sorted(changes, reverse=True)[:3]:
        print(f"  {RATINGS[rating].capitalize()} is rated {LEVELS[current]}. "
              f"At {LEVELS[typical]}, the estimate would be "
              f"{difference:,.0f} staff-months lower.")
    if not changes:
        print("  Swapping individual ratings did not lower this estimate.")
    print("These comparisons show what moves the estimate. The changes can overlap.")


def main():
    projects = pd.read_csv(DATA, skipinitialspace=True, na_values="?")
    projects.index += 2  # The header is on CSV line 1.
    drivers = proposal_drivers(projects)
    history, proposals = train_test_split(
        projects.dropna(subset=TARGETS), test_size=0.25, random_state=42
    )
    profiles = proposals[drivers]
    models = [make_estimator(drivers).fit(history[drivers], history[target])
              for target in TARGETS]
    estimates = pd.DataFrame(
        {target: model.predict(profiles) for target, model in zip(TARGETS, models)},
        index=profiles.index,
    )
    typical, high = history[TARGETS].quantile([0.50, 0.75]).to_numpy()
    line = estimates[EFFORT].idxmax()
    profile = profiles.loc[[line]]
    estimate = estimates.loc[line]

    print(f"Example proposal uses the ratings from CSV line {line}, "
          f"the highest effort estimate among {len(proposals)} held-back projects.")
    print(f"The estimates and historical comparisons use {len(history)} other projects.")
    print("\n1. Why do we expect this proposal to be expensive?")
    print(f"Budget estimate is {estimate[EFFORT]:,.0f} staff-months. "
          f"The historical median is {typical[0]:,.0f}.")
    explain_effort(models[0], profile, history[drivers], estimate[EFFORT])

    print("\n2. What happened on the closest past projects?")
    print(f"Recommendation — {decision(estimate.to_numpy(), typical, high)}. "
          f"The proposal is estimated at {estimate[EFFORT]:,.0f} staff-months "
          f"and {estimate[DEFECTS]:,.0f} expected defects.")
    print(f"The demo uses {high[0]:,.1f} staff-months and {high[1]:,.1f} expected "
          "defects as limits, based on the historical upper quartiles.")
    exceeded = [label for value, limit, label in zip(
        estimate, high, ("effort", "expected defects")
    ) if value >= limit]
    if exceeded:
        print(f"The estimate reaches the rejection limit for {' and '.join(exceeded)}.")
    print("Closest projects are ranked by how many proposal ratings differ. "
          "Missing ratings use the most common historical level.")
    preprocess = models[0][:-1]
    neighbors = NearestNeighbors(n_neighbors=3).fit(preprocess.transform(history[drivers]))
    positions = neighbors.kneighbors(preprocess.transform(profile), return_distance=False)[0]
    peers = history.iloc[positions]
    for peer_line, peer in peers.iterrows():
        print(f"  Project {peer['idX']} (CSV line {peer_line}) delivered "
              f"{peer[SIZE]:,.1f} thousand lines and used {peer[EFFORT]:,.1f} staff-months. "
              f"Experts expected {peer[DEFECTS]:,.0f} defects.")
    below_limits = peers[TARGETS].lt(high).all(axis=1).sum()
    print(f"{below_limits} of these {len(peers)} projects came in below both demo limits.")
    print("The dataset gives expert defect estimates. Actual bugs at release are unknown.")


if __name__ == "__main__":
    main()
