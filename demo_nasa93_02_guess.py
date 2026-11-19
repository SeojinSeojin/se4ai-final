"""Estimate software effort and defects from NASA93 project history."""

import argparse
from math import ceil, isclose
from pathlib import Path
from statistics import median

import ezr


def main():
    data_path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    history = ezr.Tbl(ezr.csv(str(data_path)))
    parser = argparse.ArgumentParser(description=__doc__)
    for col in history.x:
        parser.add_argument(
            f"--{col.txt}", type=ezr.atom, default="?",
            help="proposed project's rating, if known",
        )
    ratings = vars(parser.parse_args())

    known = [col for col in history.x if ratings[col.txt] != "?"]
    if known:
        # Only compare ratings supplied for the proposal.
        profile = {col.at: ratings[col.txt] for col in known}
        comparison = ezr.o(x=known)
        ranked = sorted(
            ((ezr.xdist(comparison, row, profile), row) for row in history.rows),
            key=lambda match: match[0],
        )
    else:
        ranked = [(0, row) for row in history.rows]

    def estimate(target):
        at = history.names.index(target)
        labeled = [(distance, row[at]) for distance, row in ranked if row[at] != "?"]
        # Keep all ties at the fifth neighbor. With no ratings, all rows tie.
        cutoff = labeled[min(5, len(labeled)) - 1][0]
        values = [
            value for distance, value in labeled
            if distance < cutoff or isclose(distance, cutoff)
        ]
        return ceil(median(values)), len(values)

    effort, effort_count = estimate("Effort-")
    defects, defect_count = estimate("Defects-")
    if known:
        print(f"Estimates use the closest NASA93 projects across {len(known)} supplied ratings.")
    else:
        print("No proposal ratings were supplied, so these are historical planning baselines.")
    print(f"Budget {effort:,} staff-months (median effort across {effort_count} projects, rounded up).")
    print(f"Plan QA for about {defects:,} defects (median across {defect_count} projects, rounded up).")
    print("To translate the defect estimate into a tester count, use your team's throughput and QA schedule.")


if __name__ == "__main__":
    main()
