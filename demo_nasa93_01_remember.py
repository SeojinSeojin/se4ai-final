"""Report historical trade-offs and planning groups for the NASA93 projects."""

from collections import Counter
from pathlib import Path
from statistics import median

import ezr


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
GROUP_COUNT = 4
DRIVERS = {
    "prec": "familiarity with similar projects",
    "flex": "development flexibility",
    "resl": "architecture and risk resolution",
    "team": "team cohesion",
    "pmat": "process maturity",
    "rely": "required reliability",
    "data": "database size",
    "cplx": "product complexity",
    "ruse": "required reuse",
    "docu": "documentation needs",
    "time": "execution-time constraint",
    "stor": "storage constraint",
    "pvol": "platform volatility",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "pcon": "personnel continuity",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "software tool use",
    "site": "multisite development rating",
    "sced": "required schedule rating",
}
LEVELS = {
    "vl": "very low", "l": "low", "n": "nominal",
    "h": "high", "vh": "very high", "xh": "extra high",
}


def tradeoffs(table):
    """Return complete projects and those with no across-the-board improvement."""
    complete = [
        row for row in table.rows
        if all(row[col.at] != "?" for col in table.y)
    ]

    def dominates(left, right):
        differences = [
            (left[col.at] - right[col.at]) * (1 if col.goal else -1)
            for col in table.y
        ]
        return all(delta >= 0 for delta in differences) and any(
            delta > 0 for delta in differences
        )

    frontier = [
        row for row in complete
        if not any(dominates(other, row) for other in complete)
    ]
    return complete, sorted(frontier, key=lambda row: (ezr.ydist(table, row), row[0]))


def project_groups(table, count):
    """Find representative projects by minimizing distance to the nearest one."""
    rows = table.rows
    indices = range(len(rows))
    distances = [
        [0 if i == j else ezr.xdist(table, left, right)
         for j, right in enumerate(rows)]
        for i, left in enumerate(rows)
    ]

    def cost(representatives):
        return sum(min(distances[i][j] for j in representatives) for i in indices)

    representatives = ()
    for _ in range(count):
        representatives = min(
            (representatives + (i,) for i in indices if i not in representatives),
            key=cost,
        )

    current_cost = cost(representatives)
    while True:
        alternatives = (
            tuple(sorted((set(representatives) - {old}) | {new}))
            for old in representatives for new in indices
            if new not in representatives
        )
        candidate = min(alternatives, key=cost)
        candidate_cost = cost(candidate)
        if candidate_cost >= current_cost - 1e-12:
            break
        representatives, current_cost = candidate, candidate_cost

    groups = {i: [] for i in representatives}
    for i in indices:
        nearest = min(
            representatives, key=lambda j: (distances[i][j], i != j, j)
        )
        groups[nearest].append(rows[i])
    return [(rows[i], members) for i, members in groups.items()]


def describing_drivers(table, members):
    """Find common ratings that distinguish the group from other projects."""
    profiles = []
    for col in table.x:
        if not isinstance(col, ezr.Sym):
            continue
        known = Counter(row[col.at] for row in members if row[col.at] != "?")
        if not known:
            continue
        rating, frequency = known.most_common(1)[0]
        share = frequency / known.total()
        outside_count = col.n - known.total()
        if outside_count and share >= 0.5:
            outside_share = (col.has[rating] - frequency) / outside_count
            if share > outside_share:
                profiles.append((share - outside_share, share, col.txt, rating))
    return sorted(profiles, reverse=True)[:2]


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    id_counts = Counter(row[0] for row in table.rows)
    occurrences = Counter()
    labels = {}
    for row in table.rows:
        project_id = row[0]
        occurrences[project_id] += 1
        labels[id(row)] = str(project_id)
        if id_counts[project_id] > 1:
            labels[id(row)] += f"#{occurrences[project_id]}"

    size, effort, defects = (table.names.index(name) for name in
                             ("Kloc+", "Effort-", "Defects-"))
    complete, frontier = tradeoffs(table)
    print(f"NASA93 historical review | {len(table.rows)} projects\n")
    print("1. Which projects delivered the best trade-offs?")
    best = frontier[0]
    print(f"Project {labels[id(best)]} is the best balanced trade-off under equal")
    print(f"weighting after scaling. It delivered {best[size]:,.1f} thousand lines")
    print(f"in {best[effort]:,.1f} staff-months with {best[defects]:,} recorded defects.")
    print("The table includes every project for which no peer did as well on")
    print("all three outcomes and better on at least one.")
    print(f"\n{len(frontier)} of {len(complete)} projects with complete outcomes")
    print(f"{'Project':>8}  {'1,000 lines':>12}  {'Staff-months':>13}  {'Defects':>9}")
    for row in frontier:
        print(f"{labels[id(row)]:>8}  {row[size]:>12,.1f}  {row[effort]:>13,.1f}"
              f"  {row[defects]:>9,}")
    if len(complete) < len(table.rows):
        print(f"Excluded {len(table.rows) - len(complete)} with missing outcomes.")

    print("\n2. Four project types for budgeting")
    print("Groups use project ratings available for planning, such as complexity")
    print("and team experience. Historical outcomes summarize each group.")
    print("Use the median effort as a starting point and the observed range")
    print("to see how much effort varied among past projects of that type.")
    if any(count > 1 for count in id_counts.values()):
        print("For repeated project IDs, # marks the record's occurrence in the CSV.")
    groups = project_groups(table, GROUP_COUNT)
    groups.sort(key=lambda group: median_outcome(group[1], effort))
    for representative, members in groups:
        drivers = describing_drivers(table, members)
        name = " / ".join(
            f"{LEVELS.get(rating, rating)} {DRIVERS.get(driver, driver)}"
            for _, _, driver, rating in drivers
        ) or f"Projects similar to {labels[id(representative)]}"
        efforts = [row[effort] for row in members if row[effort] != "?"]
        print(f"\n{name.capitalize()} ({len(members)} projects)")
        print(f"  Typical project delivered {median_outcome(members, size):,.1f}"
              f" thousand lines with {median_outcome(members, defects):,.1f} defects"
              " (group medians).")
        print(f"  Effort median {median(efforts):,.1f} staff-months"
              f" (observed {min(efforts):,.1f}–{max(efforts):,.1f}).")
        print(f"  Representative project {labels[id(representative)]}. Group members "
              + ", ".join(labels[id(row)] for row in members) + ".")


def median_outcome(rows, index):
    return median(row[index] for row in rows if row[index] != "?")


if __name__ == "__main__":
    main()
