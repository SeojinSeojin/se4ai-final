"""Explain an expensive proposal estimate and show its closest historical projects."""

import pandas as pd
from sklearn.base import clone
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from demo_nasa93_01_remember import DRIVERS, RATINGS
from demo_nasa93_04_flow import OUTCOMES, SIZE, load_review_split, make_model, review_limits


def explain_effort(model, proposal, history, effort):
    typical = history[proposal.columns].mode().iloc[0].copy()
    typical[SIZE] = history[SIZE].median()
    # Substitute one historical reference value at a time in the same proposal.
    changes = pd.concat([proposal] * len(typical), ignore_index=True)
    for index, field in enumerate(typical.index):
        changes.at[index, field] = typical[field]
    reductions = pd.Series(effort - model.predict(changes)[:, 0], index=typical.index)

    print("Why is the effort estimate high?")
    print("  We substituted typical past values one detail at a time and held the other")
    print("  details fixed. Here are the biggest drops in estimated effort.")
    for field, reduction in reductions[reductions >= .5].nlargest(3).items():
        value, reference = proposal[field].iloc[0], typical[field]
        if field == SIZE:
            detail = f"Code size of {value:,.1f} versus {reference:,.1f} thousand lines"
        else:
            detail = (f"{DRIVERS[field]} rated {RATINGS.get(value, value)} "
                      f"versus {RATINGS.get(reference, reference)}")
        print(f"  {detail} adds about {reduction:,.0f} staff-months to this estimate.")
    print("  These comparisons describe the model. Effects can overlap,")
    print("  and a change on a real project could have a different effect.")


def show_peers(preprocessing, proposal, history, limits):
    # One standard deviation in size has the same distance as one rating mismatch.
    transform = clone(preprocessing).set_params(
        size=StandardScaler(), transformer_weights={"ratings": 2 ** -.5},
    )
    features = transform.fit_transform(history)
    neighbors = NearestNeighbors(n_neighbors=len(history)).fit(features)
    positions = neighbors.kneighbors(transform.transform(proposal), return_distance=False)[0]
    peers = history.iloc[positions].drop_duplicates("idX").head(5)

    print("\nWhich past projects were most similar, and how did they turn out?")
    print("  We compare code size and project ratings. A size difference of one")
    print("  historical standard deviation counts the same as one rating mismatch.")
    print("  Missing ratings use the most common historical value for matching.")
    print("  Defect figures are historical estimates of expected defects.")
    for line, row in peers.iterrows():
        matches = row[list(DRIVERS)].eq(proposal.iloc[0][list(DRIVERS)]).sum()
        effort, defects = row[OUTCOMES]
        above = [label for value, limit, label in zip(
            (effort, defects), limits, ("effort", "defect")
        ) if value > limit]
        comparison = " and ".join(f"above the {label} limit" for label in above) or "within both limits"
        print(f"  Project {row['idX']} (CSV line {line}) had {row[SIZE]:,.1f} thousand lines, "
              f"{matches} of {len(DRIVERS)} ratings matching as recorded, "
              f"{effort:,.1f} staff-months and {defects:,.0f} expected defects ({comparison}).")


def main():
    history, reserved = load_review_split()
    fields = [SIZE, *DRIVERS]
    model = make_model().fit(history[fields], history[OUTCOMES])
    estimates = pd.DataFrame(model.predict(reserved[fields]), index=reserved.index, columns=OUTCOMES)
    _, limits = review_limits(history)
    effort_field = OUTCOMES[0]
    expensive = estimates.loc[estimates[effort_field] > limits[0], effort_field]
    if expensive.empty:
        print("No reserved proposal exceeds the demo's effort limit.")
        return
    example = expensive.idxmax()
    proposal = reserved.loc[[example], fields]
    effort, defects = estimates.loc[example]

    print(f"Recommend rejecting example proposal {reserved.at[example, 'idX']} (CSV line {example}).")
    print("  This is the highest-effort estimate among reserved proposals above the effort limit.")
    print("  The model and peer search exclude every record with the proposal's project ID.")
    print("  Delivered code size stands in for planned size in this historical replay.")
    print(f"  Estimated effort is {effort:,.1f} staff-months against a {limits[0]:,.1f} limit.")
    print(f"  Estimated defects are {defects:,.0f} against a {limits[1]:,.0f} limit.")
    print("  The demo rejects if either estimate exceeds its limit. The limits come from")
    print("  the upper quarter of results in the starting set of historical projects.\n")
    explain_effort(model, proposal, history, effort)
    show_peers(model[0], proposal, history, limits)


if __name__ == "__main__":
    main()
