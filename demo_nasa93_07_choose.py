"""Recommend NASA93 team and process setups from a limited outcome review."""

from collections import defaultdict
from pathlib import Path
import random
from statistics import median

import ezr
from demo_nasa93_04_flow import TARGETS
from demo_nasa93_05_blame import DRIVER_LABELS, RATING_LABELS
from demo_nasa93_06_justify import size_adjusted_median


SETUP = ("team", "pmat", "acap", "pcap")
HIGH_RELIABILITY = {"h", "vh"}
LOOKUPS_PER_GROUP = 8
MIN_PRECEDENTS = 2


def setups(rows, columns):
    groups = defaultdict(list)
    for row in rows:
        ratings = tuple(row[i] for i in columns)
        if "?" not in ratings:
            groups[ratings].append(row)
    return [
        [ratings, len(group), *(median(row[i] for row in group) for i in (-2, -1))]
        for ratings, group in groups.items() if len(group) >= MIN_PRECEDENTS
    ]


def report(choice):
    ratings, count, effort, defects = choice
    for field, rating in zip(SETUP, ratings):
        print(f"  {DRIVER_LABELS[field].capitalize()} rated {RATING_LABELS.get(rating, rating)}")
    print(f"  Median per 1,000 lines across {count} reviewed projects "
          f"— {effort:.2f} staff-months and {defects:.2f} defects.")


def main():
    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    records = ezr.csv(str(path))
    names = next(records)
    project, reliability, size, effort, defects = (
        names.index(field) for field in ("idX", "rely", "Kloc+", *TARGETS)
    )
    drivers = [col.at for col in ezr.Tbl([names]).x]
    masked_names = [names[project], *(names[i] for i in drivers), *TARGETS]
    archive = {}
    pools = defaultdict(list)
    for row in records:
        if row[size] != "?" and row[size] > 0:
            archive[row[project]] = row
            rating = row[reliability] if row[reliability] in HIGH_RELIABILITY else "other"
            pools[rating].append(
                [row[project], *(row[i] for i in drivers), "?", "?"]
            )

    def lookup(candidate):
        row = archive[candidate[0]]
        return [
            *candidate[:-2],
            *(size_adjusted_median([row], i, size, 1) for i in (effort, defects)),
        ]

    random.seed(42)
    reviewed = {}
    for rating, pool in pools.items():
        table = ezr.Tbl([masked_names, *pool])
        reviewed[rating] = (
            ezr.acquire(table, cap=LOOKUPS_PER_GROUP, label=lookup)
            if len(pool) >= ezr.the.Start else [lookup(row) for row in pool]
        )

    flight = [row for rating, group in reviewed.items()
              if rating in HIGH_RELIABILITY for row in group]
    all_reviewed = [row for group in reviewed.values() for row in group]
    print(f"Reviewed effort and defect results for {len(all_reviewed)} of {len(archive)} "
          "projects with a positive recorded size.")
    print(f"Of those reviewed, {len(flight)} had high or very high reliability requirements.")
    print("The review started with random projects in each reliability group, then used "
          "planning ratings to select promising projects.")
    columns = [masked_names.index(name) for name in SETUP]

    print("\n1. Which setup balances staff time and defects?")
    choices = setups(all_reviewed, columns)
    if choices:
        scale = ezr.Tbl([["SetupX", "CountX", *TARGETS], *choices])
        report(min(choices, key=lambda row: (ezr.ydist(scale, row), -row[1])))
        print("  The ranking gives effort and defects equal weight after scaling their rates.")
    else:
        print("  No setup had two reviewed precedents.")

    print("\n2. Which setup should Morgan choose for a failure-critical flight project?")
    if flight:
        budget = median(row[-2] for row in flight)
        print("  Using projects with high or very high reliability requirements as flight analogs.")
        print(f"  With no stated budget, use {budget:.2f} staff-months per 1,000 planned "
              "lines, the median for those reviewed projects.")
        flight_choices = setups(flight, columns)
        eligible = [row for row in flight_choices if row[-2] <= budget]
        if eligible:
            report(min(eligible, key=lambda row: (row[-1], row[-2], -row[1])))
            print(f"  {len(eligible)} of {len(flight_choices)} setups with at least two "
                  "precedents met the effort benchmark.")
            if len(eligible) > 1:
                print("  This setup had the lowest median defect rate within that benchmark.")
        else:
            print("  No setup with two reviewed precedents meets that benchmark.")
    else:
        print("  The review found no high-reliability precedents.")

    print("\nMultiply the rates by the planned size in thousands of lines for a first estimate.")
    print("These historical results reflect a small, targeted review. They give a planning "
          "starting point and leave flight assurance to project-specific evidence.")


if __name__ == "__main__":
    main()
