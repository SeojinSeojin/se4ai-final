"""Explain an example NASA93 budget estimate and show its closest precedents."""

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.neighbors import NearestNeighbors

from demo_nasa93_01_remember import DEFECTS, EFFORT, RATINGS, SIZE
from demo_nasa93_02_guess import load_projects, make_estimator
from demo_nasa93_04_flow import OUTCOMES, TOLERANCE, report
from demo_nasa93_05_blame import LABELS


def explain_effort(model, proposal, ratings, estimate):
    reference = pd.DataFrame([{SIZE: 25, **dict.fromkeys(ratings, "n")}])
    reference_effort = model.predict(reference)[0, 0]
    print(f"A 25,000-line proposal with nominal ratings would be estimated at "
          f"{reference_effort:,.0f} staff-months.")
    print("Here are the details that most increase the estimate. Each comparison "
          "changes one detail and keeps the rest of this proposal fixed.")

    drivers = []
    for field in proposal:
        value = proposal.at[0, field]
        usual = reference.at[0, field]
        if value == usual:
            continue
        alternative = proposal.copy()
        alternative.at[0, field] = usual
        revised = model.predict(alternative)[0, 0]
        description = (
            f"Reducing planned code from {value * 1000:,.0f} to {usual * 1000:,.0f} lines"
            if field == SIZE else
            f"Changing {LABELS[field]} from {RATINGS[value]} to {RATINGS[usual]}"
        )
        if estimate > revised:
            drivers.append((estimate - revised, description, revised))

    for reduction, description, revised in sorted(drivers, reverse=True)[:3]:
        print(f"  {description} would lower the estimate by "
              f"{reduction:,.0f} staff-months, to {revised:,.0f}.")
    print("These are separate model comparisons. They cannot be added together "
          "or treated as guaranteed savings.")


def show_precedents(model, history, proposal, limits):
    transform = model.regressor_[0].transform
    historical_inputs = sparse.csr_matrix(transform(history[proposal.columns]))
    proposal_inputs = sparse.csr_matrix(transform(proposal))
    # A one-hot rating mismatch changes two indicators. Average across ratings
    # so the number of rating columns does not swamp the planned size.
    weights = np.full(historical_inputs.shape[1], 1 / np.sqrt(2 * (proposal.shape[1] - 1)))
    weights[0] = 1
    neighbors = NearestNeighbors(n_neighbors=5).fit(historical_inputs.multiply(weights))
    indices = neighbors.kneighbors(proposal_inputs.multiply(weights), return_distance=False)[0]
    matches = history.iloc[indices]
    print("These are the five closest completed projects, in order. We compared "
          "relative differences in code size and the share of planning ratings that differ. "
          "Historical delivered size stands in for planned size.")
    for index, row in matches.iterrows():
        print(f"  Project {row['idX']} (CSV line {index + 2}) delivered "
              f"{row[SIZE]:g} thousand lines, used {row[EFFORT]:,.1f} staff-months "
              f"and recorded {row[DEFECTS]:,.0f} defects.")
    over = (matches[OUTCOMES].to_numpy() > limits).sum(axis=0)
    print(f"Of these five projects, {over[0]} exceeded the example staff-month cap "
          f"and {over[1]} exceeded the example defect cap. The defect counts are "
          "the recorded totals.")


def main():
    projects, ratings = load_projects()
    history = projects.dropna(subset=OUTCOMES)
    proposal = pd.DataFrame([{
        SIZE: 150, **dict.fromkeys(ratings, "n"), "cplx": "vh", "rely": "vh", "time": "vh",
    }])
    model = make_estimator(ratings).fit(history[proposal.columns], history[OUTCOMES])
    estimates = model.predict(proposal)[0].clip(min=0)
    limits = np.array([500, 2000])

    print("Example proposal with 150,000 planned lines, very high complexity, "
          "very high required reliability and very tight runtime constraints. "
          "Other ratings are nominal.")
    print("\n1. Why is the effort estimate high?")
    print(f"The development estimate is {estimates[0]:,.0f} staff-months.")
    explain_effort(model, proposal, ratings, estimates[0])

    print("\n2. What happened on the projects most similar to this proposal?")
    print(f"The example caps are {limits[0]:,} staff-months and {limits[1]:,} "
          f"recorded defects. The screening rule recommends rejection when "
          f"either estimate is more than {TOLERANCE:.0%} above its cap.")
    report("Example proposal", estimates, limits)
    show_precedents(model, history, proposal, limits)


if __name__ == "__main__":
    main()
