"""Screen NASA project records and compare recorded effort with similar work."""

import numpy as np
import pandas as pd
from sklearn.metrics import pairwise_distances

from demo_nasa93_01_remember import DATA, DEFECTS, DRIVERS, EFFORT, SIZE
from demo_nasa93_02_guess import effort_defect_model


def screen_records(projects):
    complete = projects[[SIZE, EFFORT]].notna().all(axis=1)
    invalid = projects[SIZE].le(0) | projects[EFFORT].le(0) | projects[DEFECTS].lt(0)
    usable = complete & ~invalid
    log_rate = np.log(projects.loc[usable, EFFORT] / projects.loc[usable, SIZE])
    center = log_rate.median()
    spread = 1.4826 * (log_rate - center).abs().median()
    extreme = (log_rate - center).abs().gt(3.5 * spread)
    flagged = invalid | extreme.reindex(projects.index, fill_value=False)

    print("Which records should Morgan check for possible typos?")
    print(f"  {flagged.sum()} of {len(projects)} records flagged for review.")
    if usable.any():
        low, high = np.exp(center + np.array([-3.5, 3.5]) * spread)
        print(f"  The historical screen flags effort below {low:,.2f} or above {high:,.2f} "
              "staff-months per thousand lines of code.")
    print("  It also flags zero or negative size or effort, and negative defect counts. "
          "Unusual values can be genuine.")
    for index, (project, size, effort, defects) in projects.loc[
        flagged, ["idX", SIZE, EFFORT, DEFECTS]
    ].iterrows():
        reason = ("check recorded size, effort or defects" if invalid.at[index]
                  else f"{effort / size:,.2f} staff-months per thousand lines")
        print(f"  Project {project:g} (CSV line {index + 2}) — {size:,.2f} thousand lines, "
              f"{effort:,.1f} staff-months, {defects:,.0f} defects. {reason}.")
    return projects.loc[usable & ~flagged]


def compare_effort(projects):
    print("\nWhich projects used much more or much less effort than similar work?")
    print("  Typical effort is the median for up to five closest records from other project IDs. "
          "Peers must have delivered between half and twice as much code. Within that range, "
          "matches favor similar size and similar project, team and development ratings. "
          "Each comparison needs at least three peers with usable size and effort that passed the screen.")
    if len(projects) < 4:
        print("  Too few usable records for a comparison.")
        return

    ratings = effort_defect_model()[:-1].fit_transform(projects[list(DRIVERS)])
    sizes = np.log2(projects[SIZE].to_numpy())
    size_gap = np.abs(sizes[:, None] - sizes)
    # Each different one-hot rating adds one mismatch after dividing by two.
    distance = pairwise_distances(ratings, metric="sqeuclidean") / 2 + size_gap
    ids = projects["idX"].to_numpy()
    distance[(ids[:, None] == ids) | (size_gap > 1)] = np.inf
    efforts = projects[EFFORT].to_numpy()
    comparisons = []
    for position, (index, project) in enumerate(projects["idX"].items()):
        peers = np.argsort(distance[position], kind="stable")[:5]
        peers = peers[np.isfinite(distance[position, peers])]
        if len(peers) >= 3:
            typical = np.median(efforts[peers])
            effort = efforts[position]
            comparisons.append((effort / typical, project, index + 2, effort, typical, len(peers)))

    print(f"  Compared {len(comparisons)} of {len(projects)} eligible records. "
          "Shown below are gaps of at least a factor of two, largest proportional gaps first.")
    for title, matches in [
        ("More effort", sorted((row for row in comparisons if row[0] >= 2), reverse=True)),
        ("Less effort", sorted(row for row in comparisons if row[0] <= 0.5)),
    ]:
        print(f"\n  {title}")
        if not matches:
            print("    No projects met the cutoff.")
        for ratio, project, line, effort, typical, count in matches:
            print(f"    Project {project:g} (CSV line {line}) used {effort:,.1f} staff-months "
                  f"vs. {typical:,.1f} typical among {count} peers ({ratio:.0%} of typical, "
                  f"{effort - typical:+,.1f} staff-months).")


def main():
    projects = pd.read_csv(DATA, skipinitialspace=True, na_values="?")
    compare_effort(screen_records(projects))


if __name__ == "__main__":
    main()
