"""Flag records for review and compare effort with similar NASA93 projects."""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import pairwise_distances

from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT, SIZE
from demo_nasa93_02_guess import proposal_drivers
from demo_nasa93_05_blame import LEVELS


def show_suspects(projects):
    print("1. Which records should Morgan check for possible typos?")
    invalid = pd.DataFrame({
        "nonpositive code size": projects[SIZE].le(0),
        "nonpositive effort": projects[EFFORT].le(0),
        "negative defect count": projects[DEFECTS].lt(0),
    })
    usable = projects.loc[projects[SIZE].gt(0) & projects[EFFORT].gt(0)]
    rate = usable[EFFORT] / usable[SIZE]
    low, high = np.log(rate).quantile([0.25, 0.75])
    spread = high - low
    lower, upper = np.exp([low - 3 * spread, high + 3 * spread])
    unusual = ~rate.between(lower, upper)
    suspect = invalid.any(axis=1) | unusual.reindex(projects.index, fill_value=False)
    print(f"Check impossible values and extreme effort per 1,000 lines "
          f"(outside {lower:.2f} to {upper:.1f} staff-months).")
    print("The range extends three times the width of the middle half on a log scale.")
    print("Check flagged values against source records. Unusual effort can be genuine.")
    for line, row in projects.loc[suspect].iterrows():
        reasons = invalid.columns[invalid.loc[line]].tolist()
        if unusual.get(line, False):
            reasons.append(f"{rate.at[line]:,.1f} staff-months per 1,000 lines")
        print(f"  Project {row['idX']:g} (CSV line {line}) | "
              f"{row[SIZE]:,.2f} thousand lines, {row[EFFORT]:,.1f} staff-months | "
              + ", ".join(reasons))
    if not suspect.any():
        print("  No records flagged.")
    return suspect


def show_effort_gaps(projects):
    print("\n2. Which projects used far more or far less effort than similar projects?")
    print("For each project, compare with the median effort of up to five other projects")
    print("within a factor of two in code size, chosen by closeness of project ratings.")
    print("Each rating step counts equally. Missing ratings use the most common level.")
    print("The comparison requires three peers and skips flagged rows and rows missing size or effort.")
    complete = projects.dropna(subset=[SIZE, EFFORT])
    compared = []
    if len(complete) >= 4:
        ratings = complete[proposal_drivers(complete)].apply(
            lambda column: column.map({level: step for step, level in enumerate(LEVELS)})
        )
        ratings = SimpleImputer(strategy="most_frequent").fit_transform(ratings)
        distances = pairwise_distances(ratings, metric="manhattan")
        sizes = complete[SIZE].to_numpy()
        size_gap = np.abs(np.log2(sizes[:, None] / sizes))
        for position, line in enumerate(complete.index):
            eligible = (size_gap[position] <= 1) & (np.arange(len(sizes)) != position)
            peers = np.flatnonzero(eligible)
            order = np.lexsort((size_gap[position, peers], distances[position, peers]))
            peers = peers[order[:5]]
            if len(peers) >= 3:
                typical = complete[EFFORT].iloc[peers].median()
                compared.append((line, typical, complete.at[line, EFFORT] / typical, len(peers)))

    print(f"Compared {len(compared)} of {len(complete)} complete, unflagged projects.")
    for label, matches in [
        ("At least twice the peer median", [row for row in compared if row[2] >= 2]),
        ("At most half the peer median", [row for row in compared if row[2] <= 0.5]),
    ]:
        print(f"\n  {label} (up to five largest relative gaps)")
        for line, typical, ratio, count in sorted(
            matches, key=lambda row: abs(np.log(row[2])), reverse=True
        )[:5]:
            row = complete.loc[line]
            print(f"  Project {row['idX']:g} (CSV line {line}) | "
                  f"{row[SIZE]:,.2f} thousand lines | {row[EFFORT]:,.1f} staff-months "
                  f"vs. {typical:,.1f} across {count} peers ({ratio:.2f}× the median)")
        if not matches:
            print("  No projects meet this cutoff.")


def main():
    projects = pd.read_csv(DATA, skipinitialspace=True, na_values="?")
    projects.index += 2  # The header is on CSV line 1.
    suspect = show_suspects(projects)
    show_effort_gaps(projects.loc[~suspect])


if __name__ == "__main__":
    main()
