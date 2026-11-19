"""Choose NASA software setups from a limited review of historical outcomes."""

import argparse
from collections import defaultdict
from statistics import median

import ezr
from demo_nasa93_01_remember import DATA, RATINGS
from demo_nasa93_04_flow import OUTCOMES
from demo_nasa93_05_blame import LABELS


GENERAL_LOOKUPS = 16
SIZE_MARGIN = 0.20


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kloc", type=float, default=25, help="flight size in thousands of lines")
    parser.add_argument("--effort-limit", type=float, default=500, help="flight budget in staff-months")
    args = parser.parse_args()
    if args.kloc <= 0 or args.effort_limit <= 0:
        parser.error("flight size and effort limit must be positive")

    source = ezr.csv(str(DATA))
    names = next(source)
    goals = ("Kloc+", *OUTCOMES)
    setup = ("team", "pmat", "resl", "tool")
    features = [name for name in names if name[-1] not in "+-X"]
    columns = [names.index(name) for name in ("idX", *features, *goals)]
    records = {row[columns[0]]: [row[at] for at in columns] for row in source}
    table = ezr.Tbl([["idX", *features, *goals], *(
        [*row[:-len(goals)], "?", "?", "?"] for row in records.values()
    )])
    size, effort, defects = map(table.names.index, goals)
    reliability = table.names.index("rely")
    setup_columns = [table.names.index(name) for name in setup]
    reviewed = {}

    def look_up(row):
        return reviewed.setdefault(row[0], records[row[0]])

    def describe(ratings):
        return ", ".join(f"{LABELS[name].lower()} {RATINGS.get(rating, rating)}"
                         for name, rating in zip(setup, ratings))

    ezr.acquire(table, cap=GENERAL_LOOKUPS, label=look_up)
    general_count = len(reviewed)

    # Size is available from the project index for the flight comparison.
    flight = defaultdict(list)
    for row in table.rows:
        indexed_size = records[row[0]][size]
        if (row[reliability] in ("h", "vh") and indexed_size != "?"
                and abs(indexed_size - args.kloc) <= SIZE_MARGIN * args.kloc):
            actual = look_up(row)
            if "?" not in (actual[effort], actual[defects]):
                flight[tuple(row[at] for at in setup_columns)].append(actual)

    complete = [row for row in reviewed.values() if "?" not in row[-len(goals):]]
    print("Which team and process setup gave the best overall results?")
    print(f"  Reviewed {len(reviewed)} of {len(records)} project files across both decisions.")
    print(f"  The general search reviewed {general_count} files. After a random start, "
          "it favored projects with ratings like those of the best results so far.")
    if complete:
        history = ezr.clone(table, complete)
        best = min(complete, key=lambda row: ezr.ydist(history, row))
        print(f"  Start with project {best[0]}'s setup — "
              f"{describe(tuple(best[at] for at in setup_columns))}.")
        print(f"  It delivered {best[size]:g} thousand lines in {best[effort]:g} staff-months "
              f"with {best[defects]:,} recorded defects.")
        print("  It came closest to the best reviewed values, giving delivered size, "
              "effort and defects equal weight after scaling each to its reviewed range.")
    else:
        print("  No reviewed projects had all three outcomes.")

    print("\nWhich setup had the fewest defects within the flight budget?")
    print(f"  Assumed flight scope is {args.kloc:g} thousand lines and the budget is "
          f"{args.effort_limit:g} staff-months.")
    print(f"  Compared {sum(map(len, flight.values()))} historical projects within "
          f"{SIZE_MARGIN:.0%} of that size and with high or very high required reliability.")

    # Screen each setup on its highest observed effort before comparing typical defects.
    eligible = []
    for ratings, rows in flight.items():
        peak_effort = max(row[effort] for row in rows)
        if peak_effort <= args.effort_limit:
            eligible.append((median(row[defects] for row in rows), peak_effort, ratings, rows))
    if eligible:
        typical_defects, peak_effort, ratings, rows = min(eligible, key=lambda item: item[:2])
        print(f"  Choose {describe(ratings)} for the budget estimate.")
        print(f"  Across {len(rows)} matching projects, the median was {typical_defects:,.1f} "
              f"recorded defects and the highest effort was {peak_effort:,.1f} staff-months.")
    else:
        print("  No comparable setup had every reviewed project within budget.")
    print("  Among setups whose matches all fit the budget, the choice favors the lowest "
          "median defect count.")
    print("  These are historical comparisons. The records give total defects and do not "
          "establish flight readiness or guarantee the new project's cost.")


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
