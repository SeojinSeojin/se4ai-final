"""Review unusual effort records and compare completed NASA software projects."""

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from demo_nasa93_01_remember import GOALS, load_customers
from demo_nasa93_02_guess import proposal_model


SIZE, EFFORT, DEFECTS = GOALS
PEERS = 5


def project_label(projects, line):
    return f"Project {projects.at[line, 'idX']} (CSV line {line})"


def flag_records(projects):
    invalid = projects[SIZE].le(0) | projects[EFFORT].le(0) | projects[DEFECTS].lt(0)
    complete = projects[[SIZE, EFFORT]].notna().all(axis=1)
    usable = projects.loc[complete & ~invalid]
    rate = usable[EFFORT] / usable[SIZE]
    log_rate = np.log(rate)
    lower, upper = log_rate.quantile([0.25, 0.75])
    spread = upper - lower
    low, high = np.exp([lower - 3 * spread, upper + 3 * spread])
    unusual = rate.lt(low) | rate.gt(high)

    print("1. Records to check for possible typos")
    print("Check nonpositive size or effort, negative defect counts, and extreme effort for the size.")
    print(f"The archive-wide review range is {low:,.2f} to {high:,.2f} staff-months per "
          "thousand lines, using a wide range based on the middle half of the archive.")
    flagged = projects.index[invalid | unusual.reindex(projects.index, fill_value=False)]
    print(f"Records to verify against the originals: {len(flagged)}. Unusual figures can be genuine.")
    for line in flagged:
        size, effort, defects = projects.loc[line, GOALS]
        details = (f"{size:,.2f} thousand lines, {effort:,.1f} staff-months, "
                   f"{defects:,.0f} recorded defects")
        if line in rate.index:
            reason = f"{rate.at[line]:,.1f} staff-months per thousand lines"
        else:
            reason = "size, effort or defect count outside the valid range"
        print(f"  {project_label(projects, line)} — {details} ({reason}).")
    print(f"{(~complete).sum()} records are missing size or effort.")
    return usable.drop(index=flagged.intersection(usable.index))


def compare_effort(projects):
    print("\n2. Which projects used much more or less effort than similar projects?")
    if len(projects) <= PEERS:
        print(f"Too few usable records to find {PEERS} other projects for each comparison.")
        return

    profiles, model = proposal_model(projects)
    encoded = model[0].fit_transform(profiles)
    vectors = encoded.toarray() if hasattr(encoded, "toarray") else encoded.copy()
    # A size doubling and a single rating mismatch have the same distance cost.
    vectors[:, 0] = np.log2(vectors[:, 0])
    vectors[:, 1:] *= 0.5
    neighbors = NearestNeighbors(n_neighbors=len(projects) - 1, metric="manhattan").fit(vectors)
    positions = neighbors.kneighbors(return_distance=False)
    actual = projects[EFFORT]
    typical = pd.Series(index=projects.index, dtype=float)
    sizes = vectors[:, 0]
    for row, candidates in enumerate(positions):
        nearby = candidates[np.abs(sizes[candidates] - sizes[row]) <= 1]
        if len(nearby) >= 3:
            typical.iloc[row] = actual.iloc[nearby[:PEERS]].median()
    ratio = actual / typical

    print(f"Compared {ratio.count()} projects after setting aside records flagged above "
          "and those missing size or effort. "
          f"{ratio.isna().sum()} usable records had fewer than three peers within the size range.")
    print("Typical effort is the middle effort of the three to five closest other projects "
          "between half and twice the size. Matches use size and planning ratings such as "
          "complexity and reliability. A doubling or halving of size counts like one different "
          "rating. Missing ratings count as unknown.")
    for label, gaps in (
        ("At least twice the peer effort", ratio[ratio.ge(2)].sort_values(ascending=False)),
        ("At most half the peer effort", ratio[ratio.le(0.5)].sort_values()),
    ):
        print(f"  {label} ({len(gaps)} projects)")
        for line, multiple in gaps.items():
            print(f"    {project_label(projects, line)} — {projects.at[line, SIZE]:,.2f} thousand "
                  f"lines, {actual.at[line]:,.1f} staff-months versus {typical.at[line]:,.1f} "
                  f"for peers ({multiple:.2f}× the peer effort).")
        if gaps.empty:
            print("    No projects met this threshold.")


def main():
    projects = load_customers("nasa93dem.csv")
    compare_effort(flag_records(projects))


if __name__ == "__main__":
    main()
