"""Explain a high effort estimate and show the records behind a rejection review."""

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import NearestNeighbors

from demo_nasa93_01_remember import BUGS, DRIVERS, EFFORT, RATINGS, SIZE
from demo_nasa93_02_guess import load_projects, make_estimator

DRIVER_NAMES = {
    **DRIVERS,
    "prec": "experience with similar projects",
    "flex": "development flexibility",
    "resl": "architecture and risk resolution",
    "team": "team cohesion",
    "ruse": "required reusability",
    "docu": "documentation requirements",
    "pcon": "personnel continuity",
    "site": "multi-site development support",
}


def explain_effort(model, history, proposal, inputs, estimate):
    typical = history[inputs].mode().iloc[0]
    typical[SIZE] = history[SIZE].median()
    alternatives = pd.concat([proposal[inputs]] * len(inputs), ignore_index=True)
    for i, field in enumerate(inputs):
        alternatives.loc[i, field] = typical[field]
    changes = estimate - model.predict(alternatives)

    print("  I changed one input at a time to a typical past value and kept the rest fixed.")
    for i in np.argsort(-changes)[:3]:
        if changes[i] <= 0:
            continue
        field = inputs[i]
        actual, reference = proposal[field].iloc[0], typical[field]
        if field == SIZE:
            comparison = f"Planning for {actual:g} instead of {reference:g} thousand lines of code"
        else:
            comparison = (f"{DRIVER_NAMES[field].capitalize()} rated "
                          f"{RATINGS.get(actual, actual)} instead of "
                          f"{RATINGS.get(reference, reference)}")
        print(f"    {comparison} raised the estimate by about {changes[i]:,.0f} staff-months.")
    print("  These comparisons explain the estimate. Their effects can overlap.")


def show_matches(model, history, proposal, inputs):
    # A rating mismatch counts once. A size difference across the full
    # historical log-size range carries the same weight as one mismatch.
    encoder = model[0].named_transformers_["ratings"]
    log_sizes = np.log(history[SIZE].to_numpy())
    size_span = np.ptp(log_sizes) or 1.0

    def profile(records):
        size = np.log(records[SIZE].to_numpy()) / size_span
        ratings = encoder.transform(records[inputs[1:]]).toarray()
        return np.column_stack([size, ratings / 2])

    neighbors = NearestNeighbors(n_neighbors=3, metric="manhattan").fit(profile(history))
    matches = neighbors.kneighbors(profile(proposal), return_distance=False)[0]
    print("  The three closest past projects by planned code size and project ratings")
    print("  Matching gives more weight to agreement on ratings than to code size.")
    for line, row in history.iloc[matches].iterrows():
        print(f"    Project {row['idX']} (CSV line {line}) | {row[SIZE]:g} thousand lines | "
              f"{row[EFFORT]:,.1f} staff-months | {row[BUGS]:,.0f} recorded defects")


def main():
    projects, inputs = load_projects()
    projects.index += 2
    records = projects.dropna(subset=[EFFORT, BUGS]).loc[lambda rows: rows[SIZE].gt(0)]
    train, test = next(GroupShuffleSplit(test_size=0.25, random_state=42).split(
        records, groups=records["idX"]
    ))
    history, candidates = records.iloc[train], records.iloc[test]
    effort_model = make_estimator(inputs).fit(history[inputs], history[EFFORT])
    defect_model = make_estimator(inputs).fit(history[inputs], history[BUGS])
    effort = effort_model.predict(candidates[inputs])
    defects = defect_model.predict(candidates[inputs])
    effort_limit, defect_limit = history[[EFFORT, BUGS]].quantile(0.75)
    # Choose the strongest example of simultaneous effort and quality risk.
    i = np.argmax(np.minimum(effort / effort_limit, defects / defect_limit))
    proposal = candidates.iloc[[i]]

    print(f"Budget review for an example proposal based on CSV line {proposal.index[0]}.")
    print("  I set that project ID aside and used its planning profile as a new proposal.")
    print("\nWhy is the effort estimate high?")
    print(f"  I estimate {effort[i]:,.0f} staff-months. Three quarters of the past projects "
          f"used {effort_limit:,.0f} staff-months or less.")
    explain_effort(effort_model, history, proposal, inputs, effort[i])

    print("\nWould I reject the proposal as submitted?")
    print(f"  I estimate {defects[i]:,.0f} defects. Three quarters of the past projects "
          f"recorded {defect_limit:,.0f} defects or fewer.")
    print("  For this example, I recommend rejection if both estimates exceed their "
          "historical cutoffs.")
    if effort[i] > effort_limit and defects[i] > defect_limit:
        print("  Both estimates exceed the cutoffs. I would reject as submitted.")
    else:
        print("  The proposal stays under or at one or both cutoffs.")
    show_matches(effort_model, history, proposal, inputs)
    print("  The closest records vary widely. Use these estimates as a screening judgment.")


if __name__ == "__main__":
    main()
