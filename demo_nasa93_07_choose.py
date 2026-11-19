"""Choose NASA software setups with a limited number of outcome lookups."""

import random
from statistics import median

import ezr
from demo_nasa93_01_remember import DATA, RATINGS
from demo_nasa93_04_flow import OUTCOMES
from demo_nasa93_05_blame import DRIVER_LABELS


LOOKUPS_PER_SEARCH = 12
SETUP = ("team", "pmat", "resl", "acap", "pcap", "tool", "sced")
FLIGHT_RELIABILITY = {"h", "vh", "xh"}


def search(records, candidates, goals, outcomes):
    pool = ezr.Tbl([list(SETUP) + list(goals) + ["idX"], *candidates])

    def reveal(row):
        return [*row[:len(SETUP)], *outcomes(*records[row[-1]]), row[-1]]

    labeled = ezr.clone(pool, ezr.acquire(pool, cap=LOOKUPS_PER_SEARCH, label=reveal))
    return labeled


def typical(table, group):
    return tuple(median(row[col.at] for row in group.rows) for col in table.y)


def show_setup(table, example):
    print(f"  Setup used on project {example[-1]}")
    for col in table.x:
        print(f"    {DRIVER_LABELS[col.txt].capitalize()} — {RATINGS.get(example[col.at], example[col.at])}")


def main():
    source = ezr.csv(str(DATA))
    names = next(source)
    setup = [names.index(name) for name in SETUP]
    size, effort, bugs, project, reliability = map(
        names.index, ("Kloc+", *OUTCOMES, "idX", "rely")
    )
    records, candidates, flight_candidates = {}, [], []
    for row in source:
        key = row[project]
        records[key] = (row[size], row[effort], row[bugs])
        masked = [*(row[at] for at in setup), "?", "?", "?", key]
        candidates.append(masked)
        if row[reliability] in FLIGHT_RELIABILITY:
            flight_candidates.append([*masked[:len(SETUP)], "?", "?", key])

    random.seed(42)
    overall = search(records, candidates, ("Kloc+", *OUTCOMES),
                     lambda size, effort, bugs: (size, effort, bugs))
    flight = search(records, flight_candidates, ("EffortRate-", "DefectRate-"),
                           lambda size, effort, bugs: (effort / size, bugs / size))
    opened = {row[-1] for row in overall.rows + flight.rows}
    print(f"Opened {len(opened)} of {len(candidates)} historical outcome records in a simulated review.")
    print(f"Each search used {LOOKUPS_PER_SEARCH} outcomes, starting with a few records and")
    print("using their results to guide the remaining lookups. Overlapping lookups count once.")

    print("\nWhich setup had the best overall results?")
    print("  The comparison gives equal weight, after scaling, to delivering more code")
    print("  and using fewer staff-months and recording fewer defects.")
    groups = ezr.leafs(ezr.tree(overall, overall.rows))
    winner = min(groups, key=lambda group: group.mu)
    center = ezr.mids(ezr.clone(overall, winner.rows))
    example = min(winner.rows, key=lambda row: ezr.xdist(overall, row, center))
    print(f"  The strongest group had {len(winner.rows)} reviewed projects.")
    show_setup(overall, example)
    size, effort, bugs = typical(overall, winner)
    print(f"  Group medians were {size:,.1f} thousand lines delivered,")
    print(f"  {effort:,.1f} staff-months and {bugs:,.1f} recorded defects.")

    print("\nWhich setup should Morgan consider for a high-reliability flight project?")
    print("  The archive has no flight label, so this search uses projects with high")
    print("  or higher required reliability. Effort and defects are compared per 1,000 lines.")
    effort_at = flight.y[0].at
    ceiling = median(row[effort_at] for row in flight.rows)
    print(f"  With no approved budget supplied, use {ceiling:.2f} staff-months per 1,000")
    print("  lines as a provisional ceiling, the median among the reviewed analogues.")
    bugs_at = flight.y[1].at
    eligible = [row for row in flight.rows if row[effort_at] <= ceiling]
    winner = min(eligible, key=lambda row: (row[bugs_at], row[effort_at]))
    show_setup(flight, winner)
    print(f"  Of the {len(eligible)} reviewed projects within the ceiling, this project")
    print(f"  had the fewest defects per 1,000 lines, at {winner[bugs_at]:.2f} defects")
    print(f"  and {winner[effort_at]:.2f} staff-months per 1,000 lines.")
    print("  Use these historical comparisons for shortlisting. The archive records")
    print("  total defects, and flight approval needs the actual budget and safety evidence.")


if __name__ == "__main__":
    main()
