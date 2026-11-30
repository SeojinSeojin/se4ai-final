"""Explain budget estimates and show precedents for rejected proposals."""

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.neighbors import NearestNeighbors

from demo_nasa93_04_flow import START, TARGETS, advice, load_customers, proposal_inputs
from demo_nasa93_05_blame import LABELS, RATINGS


def explain_effort(model, proposal, typical, estimate, effort_limit):
    print("  Why is the effort estimate high?")
    alternatives = {}
    for field, current in proposal.items():
        if current == typical[field]:
            continue
        alternatives[field] = proposal.copy()
        alternatives[field][field] = typical[field]
    if alternatives:
        inputs = pd.DataFrame.from_dict(alternatives, orient="index")
        changes = estimate - model.predict(inputs)[:, 0] * effort_limit
        ranked = sorted(((change, field) for field, change in zip(inputs.index, changes)
                         if change >= 1), reverse=True)
        ratings = list(RATINGS.values())
        for reduction, field in ranked[:3]:
            print(f"    {LABELS[field].removesuffix(" rating").capitalize()} has a {ratings[int(proposal[field])]} rating."
                  f" At the historical norm ({ratings[int(typical[field])]}), the model"
                  f" estimates {reduction:,.0f} fewer staff-months.")
    print("    Each comparison changes one rating and holds the rest fixed. "
          "The figures do not add up to a total.")
    print("    These are changes in the estimate. Actual savings are unknown.")


def main():
    projects = load_customers("nasa93dem.csv").sort_values("YearX", kind="stable")
    history = projects.loc[projects["YearX"] <= 1984].dropna(subset=TARGETS)
    proposals = projects.loc[projects["YearX"] > 1984]
    history_ratings = proposal_inputs(history)
    imputer = SimpleImputer(strategy="most_frequent").set_output(transform="pandas")
    past = imputer.fit_transform(history_ratings)
    current = imputer.transform(proposal_inputs(proposals))
    typical = history_ratings.mode().iloc[0]
    limits = history[TARGETS].iloc[:START].median().round().to_numpy()
    outcomes = history[TARGETS].to_numpy()
    model = RandomForestRegressor(min_samples_leaf=5, random_state=42)
    model.fit(past, outcomes / limits)
    estimates = model.predict(current) * limits
    neighbors = NearestNeighbors(n_neighbors=5, metric="manhattan").fit(past)

    print("Budget review of NASA software proposals")
    print(f"This replay uses {len(history)} projects through 1984 to assess "
          f"{len(proposals)} later projects as proposals.")
    print(f"Demo limits are {limits[0]:,.0f} staff-months and {limits[1]:,.0f} expected "
          f"defects, the medians of the first {START} projects. Crossing either means reject.")
    print("The closest past projects have the smallest total gap in proposal rating "
          "steps, with each rating weighted equally. Missing ratings use the most "
          "common historical rating for that field.")

    for (line, proposal), estimate in zip(current.iterrows(), estimates):
        decision, reason = advice(estimate, limits)
        if decision != "Reject":
            continue
        print(f"\nProject {proposals.at[line, 'idX']} (CSV line {line}) — {decision.lower()} "
              f"under the demo limits ({reason}).")
        print(f"  Estimated at {estimate[0]:,.0f} staff-months and "
              f"{estimate[1]:,.0f} expected defects.")
        if estimate[0] > limits[0]:
            explain_effort(model, proposal, typical, estimate[0], limits[0])
        distances, matches = neighbors.kneighbors(current.loc[[line]])
        peers = history.iloc[matches[0]]
        exceeded = (peers[TARGETS].to_numpy() > limits).any(axis=1).sum()
        print(f"  Five closest past projects and their results. "
              f"{exceeded} of 5 exceeded at least one demo limit.")
        for gap, (peer_line, peer) in zip(distances[0], peers.iterrows()):
            effort, defects = peer[TARGETS]
            print(f"    Project {peer['idX']} ({int(peer['YearX'])}, CSV line {peer_line}) — "
                  f"{gap:g} rating steps apart, {effort:,.1f} staff-months used, "
                  f"{defects:,.0f} expected defects, "
                  f"{peer['Kloc+']:,.1f} thousand lines delivered.")
    print("\nHistorical defect figures are expert estimates of expected defects. "
          "Actual bugs in shipped software are unknown.")


if __name__ == "__main__":
    main()
