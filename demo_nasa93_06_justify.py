"""Explain a NASA93 effort estimate and support a budget decision with precedents."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
DRIVERS = dict(zip(
    "prec flex resl team pmat rely data cplx ruse docu time stor pvol acap pcap "
    "pcon apex plex ltex tool site sced".split(),
    [
        "similarity to past projects", "development flexibility",
        "architecture and risk resolution", "team cohesion", "process maturity",
        "required reliability", "database size rating", "product complexity",
        "required reuse", "documentation", "execution-time constraint",
        "storage constraint", "platform volatility", "analyst capability",
        "programmer capability", "personnel continuity", "applications experience",
        "platform experience", "language and tool experience", "tool support",
        "multisite development support", "required schedule",
    ],
))
RATINGS = dict(vl="very low", l="low", n="nominal", h="high", vh="very high",
               xh="extra high", missing="unrecorded")


def read_projects():
    projects = pd.read_csv(DATA, dtype=str)
    projects.columns = projects.columns.str.strip()
    for name in projects:
        values = projects[name].str.strip().replace(["?", ""], np.nan)
        projects[name] = pd.to_numeric(values) if name[0].isupper() else values

    # Treat recorded code size as the proposal's size estimate for this demo.
    ratings = [name for name in projects if not name.endswith(("X", "+", "-"))]
    projects[ratings] = projects[ratings].fillna("missing")
    usable = projects[SIZE].gt(0) & projects[EFFORT].gt(0) & projects[DEFECTS].ge(0)
    return projects.loc[usable], ratings


def explain_effort(proposal, estimate, baseline, effects, ratings):
    print("\n1. Why is this proposal expensive?")
    print(f"  Project {proposal['idX']} is sized at {proposal[SIZE]:,.1f} thousand lines.")
    print(f"  Its estimate is {estimate:,.0f} staff-months, versus {baseline:,.0f} "
          "for a reference profile at the median size and average rating mix.")
    print("  These inputs raised this project's estimate the most relative to that profile.")
    labels = [
        "Estimated code size",
        *(f"{DRIVERS[name]} rated {RATINGS[proposal[name]]}" for name in ratings),
    ]
    largest = sorted(zip(effects, labels), reverse=True)[:3]
    for effect, label in largest:
        if effect > 0:
            print(f"    {label.capitalize()} raised the estimate by "
                  f"{np.expm1(effect):.0%} on its own in the model.")
    print("  The model combines these effects by multiplying them. Other inputs can "
          "raise or lower the total. The effects reflect patterns in past projects.")


def main():
    projects, ratings = read_projects()
    history, proposals = train_test_split(projects, test_size=0.25, random_state=42)
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    size_scale = StandardScaler()
    history_size = size_scale.fit_transform(np.log(history[[SIZE]]))
    proposal_size = size_scale.transform(np.log(proposals[[SIZE]]))
    history_ratings = encoder.fit_transform(history[ratings])
    proposal_ratings = encoder.transform(proposals[ratings])
    historical_inputs = np.column_stack([history_size, history_ratings])
    proposal_inputs = np.column_stack([proposal_size, proposal_ratings])

    model = Ridge(alpha=5).fit(historical_inputs, np.log(history[EFFORT]))
    estimates = np.exp(model.predict(proposal_inputs))
    reference = historical_inputs.mean(axis=0)
    reference[0] = size_scale.transform(
        np.log(history[[SIZE]].median().to_frame().T)
    )[0, 0]
    baseline = np.exp(model.predict(reference[None, :])[0])
    # Sum the contributions of the one-hot levels for each original rating.
    boundaries = np.r_[0, 1, 1 + np.cumsum([len(levels) for levels in encoder.categories_])]

    # For known ratings, a mismatch contributes 1 / len(ratings) to squared
    # distance. A one-standard-deviation difference in log size contributes 1.
    weights = np.r_[1, np.full(history_ratings.shape[1], 1 / np.sqrt(2 * len(ratings)))]
    neighbors = NearestNeighbors(n_neighbors=5).fit(historical_inputs * weights)
    distances, matches = neighbors.kneighbors(proposal_inputs * weights)
    limits = history[[EFFORT, DEFECTS]].quantile(0.75)
    outcomes = history[[EFFORT, DEFECTS]].to_numpy()[matches]
    votes = (outcomes > limits.to_numpy()).sum(axis=1)
    reject = np.flatnonzero((estimates > limits[EFFORT]) & (votes >= 3).all(axis=1))
    example = reject[np.argmax(estimates[reject])] if reject.size else np.argmax(estimates)
    effects = np.add.reduceat((proposal_inputs[example] - reference) * model.coef_,
                              boundaries[:-1])

    print("Morgan's NASA software budget review")
    print(f"  {len(history)} historical projects inform the estimates and comparisons. "
          f"{len(proposals)} other records stand in for proposals.")
    print("  The demo uses code size and project ratings available at review time, "
          "with historical code size standing in for a proposal estimate.")
    explain_effort(proposals.iloc[example], estimates[example], baseline, effects, ratings)

    print("\n2. Which past projects support rejecting this proposal?")
    print(f"  Demo limits are {limits[EFFORT]:,.0f} staff-months and "
          f"{limits[DEFECTS]:,.0f} expected defects, the historical upper-quartile values.")
    print("  Reject as submitted when the effort estimate exceeds its limit and at least "
          "three of the five closest projects exceeded each limit.")
    if not reject.size:
        print("  No demo proposal met that rule. Here are the matches for the highest estimate.")
    else:
        print(f"  Reject project {proposals.iloc[example]['idX']} as submitted. "
              f"{votes[example, 0]} of 5 matches exceeded the effort limit and "
              f"{votes[example, 1]} of 5 exceeded the expected-defect limit.")
    print("  Closest projects in order, using code size and project ratings.")
    for rank, (position, distance) in enumerate(zip(matches[example], distances[example]), 1):
        past = history.iloc[position]
        agreements = past[ratings].eq(proposals.iloc[example][ratings])
        print(f"    {rank}. Project {past['idX']} had {past[SIZE]:,.1f} thousand lines "
              f"and {agreements.sum()}/{len(ratings)} matching ratings "
              f"(distance {distance:.2f}). It used {past[EFFORT]:,.1f} staff-months "
              f"and had {past[DEFECTS]:,.0f} expected defects.")
    print("  Staff-months are recorded effort. Approved budgets and actual bugs at "
          "shipment are unknown. JPL experts supplied the expected defect counts.")
    print("  Dataset archive https://openscience.us/repo/effort/cocomo/nasa93.html")


if __name__ == "__main__":
    main()
