"""Justify a staffing estimate and show the completed projects closest to a proposal."""

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors

from demo_nasa93_01_remember import GOALS, load_customers
from demo_nasa93_02_guess import proposal_model
from demo_nasa93_04_flow import recommendation
from demo_nasa93_05_blame import LEVELS, RATINGS


def explain_effort(model, history, proposal, effort):
    size = GOALS[0]
    typical = history.mode().iloc[0]
    typical[size] = history[size].median()
    changes = []
    for field in proposal.columns:
        value, reference = proposal.iloc[0][field], typical[field]
        if value == reference or proposal[field].isna().any() or history[field].isna().all():
            continue
        adjusted = proposal.copy()
        adjusted[field] = reference
        drop = effort - model.predict(adjusted)[0, 0]
        if field == size:
            reason = f"{value:,.1f} instead of {reference:,.1f} thousand lines of code"
        else:
            reason = (f"{RATINGS[field]} rated {LEVELS.get(value, value)} "
                      f"instead of {LEVELS.get(reference, reference)}")
        if drop > 0:
            changes.append((drop, reason))

    print("The biggest upward pressures on the estimate, compared with typical past inputs:")
    for drop, reason in sorted(changes, reverse=True)[:3]:
        print(f"  {reason.capitalize()} adds about {drop:,.0f} staff-months to the model estimate.")
    print("Each comparison changes one input at a time, using the historical median size "
          "or most common rating. The effects can overlap.")


def show_matches(model, history, proposal, projects, escalation):
    # One differing rating flips two indicator columns. A size doubling
    # counts as one rating difference after both parts are put on that scale.
    transform = model[0].transform
    encoded = [transform(rows) for rows in (history, proposal)]
    vectors = [matrix.toarray() if hasattr(matrix, "toarray") else matrix.copy()
               for matrix in encoded]
    for matrix in vectors:
        matrix[:, 0] = np.log2(matrix[:, 0])
        matrix[:, 1:] *= 0.5

    neighbors = NearestNeighbors(n_neighbors=5, metric="manhattan").fit(vectors[0])
    distances, positions = neighbors.kneighbors(vectors[1])
    matches = projects.loc[history.index[positions[0]], ["idX", *GOALS]]
    print("The five closest completed projects were matched on size and planning ratings. "
          "A doubling or halving of size counts like one different rating. Missing ratings "
          "count as unknown.")
    print(f"{'Project':>7}  {'CSV line':>8}  {'1,000 lines':>11}  {'Staff-months':>12}  "
          f"{'Defects':>8}  {'Distance':>8}")
    for (line, (project, size, effort, defects)), distance in zip(matches.iterrows(), distances[0]):
        print(f"{project:>7g}  {line:>8}  {size:>11,.1f}  {effort:>12,.1f}  "
              f"{defects:>8,.0f}  {distance:>8.2f}")
    exceeded = (matches[GOALS[1:]].to_numpy() > escalation).any(axis=1).sum()
    print(f"{exceeded} of these five actually exceeded at least one of the demo limits.")


def main():
    projects = load_customers("nasa93dem.csv").dropna(subset=GOALS[1:])
    train, held_out = train_test_split(projects, test_size=15, random_state=42)
    history, model = proposal_model(train)
    candidates, _ = proposal_model(held_out)
    outcomes = train[GOALS[1:]]
    routine, escalation = outcomes.quantile([0.50, 0.90]).to_numpy()
    model.fit(history, outcomes)
    estimates = model.predict(candidates)
    # Show the held-out proposal with the highest staffing estimate.
    position = estimates[:, 0].argmax()
    proposal = candidates.iloc[[position]]
    effort, defects = estimates[position]
    line = proposal.index[0]

    print(f"Example proposal: project {projects.at[line, 'idX']} (CSV line {line}) "
          f"with {proposal.iloc[0][GOALS[0]]:,.1f} thousand lines of code.")
    print(f"Its outcomes were held back. The estimate uses {len(train)} other completed projects.")
    print(f"\n1. Why is the staffing estimate high?")
    print(f"Estimated effort is {effort:,.0f} staff-months. The historical median is "
          f"{routine[0]:,.0f} staff-months.")
    explain_effort(model, history, proposal, effort)

    action = recommendation(estimates[position], routine, escalation)
    print(f"\n2. {action}.")
    print(f"The proposal is estimated at {effort:,.0f} staff-months and {defects:,.0f} recorded defects.")
    print(f"For this demo, reject as submitted when either estimate exceeds the historical "
          f"90th percentile: {escalation[0]:,.0f} staff-months or {escalation[1]:,.0f} defects. "
          "The archive has no official approval limits.")
    show_matches(model, history, proposal, train, escalation)


if __name__ == "__main__":
    main()
