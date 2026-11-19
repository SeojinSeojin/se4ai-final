"""Summarize NASA93 outcomes and group projects by their planning ratings."""

from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import median, quantiles

import ezr


def dominates(left, right, goals):
    """Check for at least one improvement and no worse outcomes."""
    changes = [
        (left[col.at] - right[col.at]) * (1 if col.goal else -1)
        for col in goals
    ]
    return min(changes) >= 0 and max(changes) > 0


def project_groups(table, count):
    """Merge the groups with the smallest average pairwise rating distance."""
    groups = {index: [row] for index, row in enumerate(table.rows)}
    distances = {
        (a, b): ezr.xdist(table, table.rows[a], table.rows[b])
        for a, b in combinations(groups, 2)
    }

    def pair(a, b):
        return (a, b) if a < b else (b, a)

    def merge_priority(item):
        a, b = item
        return distances[item], len(groups[a]) + len(groups[b]), item

    while len(groups) > count:
        a, b = min(distances, key=merge_priority)
        size_a, size_b = len(groups[a]), len(groups[b])
        del distances[a, b]
        for other in groups.keys() - {a, b}:
            distance_a = distances[pair(a, other)]
            distance_b = distances.pop(pair(b, other))
            distances[pair(a, other)] = (
                size_a * distance_a + size_b * distance_b
            ) / (size_a + size_b)
        groups[a].extend(groups.pop(b))
    return list(groups.values())


RATINGS = {
    "vl": "very low", "l": "low", "n": "nominal", "h": "high",
    "vh": "very high", "xh": "extra high",
}
DRIVERS = {
    "prec": "precedent", "flex": "development flexibility",
    "resl": "architecture and risk resolution", "team": "team cohesion",
    "pmat": "process maturity", "rely": "required reliability",
    "data": "database size", "cplx": "product complexity",
    "ruse": "required reusability", "docu": "documentation needs",
    "time": "execution-time constraint", "stor": "storage constraint",
    "pvol": "platform volatility", "acap": "analyst capability",
    "pcap": "programmer capability", "pcon": "personnel continuity",
    "apex": "application experience", "plex": "platform experience",
    "ltex": "language and tool experience", "tool": "software tool use",
    "site": "multisite development", "sced": "schedule rating",
}


def group_profile(table, rows):
    """Describe common ratings that most distinguish the group."""
    descriptions = []
    for col in table.x:
        counts = Counter(row[col.at] for row in rows if row[col.at] != "?")
        if counts:
            value, count = counts.most_common(1)[0]
            frequency = count / counts.total()
            overall = col.has[value] / col.n
            label = f"{RATINGS.get(value, value)} {DRIVERS.get(col.txt, col.txt)}"
            descriptions.append((frequency - overall, frequency, label))
    return ", ".join(label for _, _, label in sorted(descriptions, reverse=True)[:3])


def historical_range(rows, column):
    values = [row[column] for row in rows if row[column] != "?"]
    if not values:
        return "unavailable"
    middle = f"{median(values):,.1f}"
    if len(values) == 1:
        return middle
    low, _, high = quantiles(values, n=4, method="inclusive")
    return f"{middle} (middle half {low:,.1f}–{high:,.1f})"


def main():
    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    table = ezr.Tbl(ezr.csv(str(path)))
    project_id, size, effort, defects = (
        table.names.index(name) for name in ("idX", "Kloc+", "Effort-", "Defects-")
    )
    complete = [
        row for row in table.rows if all(row[col.at] != "?" for col in table.y)
    ]
    frontier = [
        row for row in complete
        if not any(dominates(other, row, table.y) for other in complete)
    ]
    frontier.sort(key=lambda row: (ezr.ydist(table, row), row[project_id]))
    print(f"Best observed trade-offs among {len(complete)} projects with complete outcomes")
    print(f"{len(frontier)} projects make the list. To beat one, another project")
    print("would need to improve at least one outcome without worsening the others.")
    print("The first row is the balanced pick when the three outcomes receive equal weight")
    print("after scaling each to the same range. Project IDs are from the historical records.")
    largest = max(complete, key=lambda row: row[size])
    lowest_effort = min(complete, key=lambda row: (row[effort], row[defects]))
    fewest_defects = min(complete, key=lambda row: row[defects])
    print(f"Largest delivery was project {largest[project_id]}. "
          f"Project {fewest_defects[project_id]} had the fewest reported defects.")
    effort_ids = ", ".join(
        str(row[project_id]) for row in complete if row[effort] == lowest_effort[effort]
    )
    print(f"Lowest effort was {lowest_effort[effort]:,.1f} staff-months "
          f"(project IDs {effort_ids}).")
    print(f"{'Project':>7} {'1,000 lines':>12} {'Staff-months':>14} {'Defects':>9}")
    for row in frontier:
        print(f"{row[project_id]:>7} {row[size]:>12,.1f} "
              f"{row[effort]:>14,.1f} {row[defects]:>9,}")

    print(f"\nFive planning types across all {len(table.rows)} projects")
    print("Groups use project ratings only. The names describe their most distinctive")
    print("common ratings. Outcomes show historical medians and middle-half ranges.")
    print("The records contain two entries with project ID 29. Both are included.")
    groups = project_groups(table, 5)

    def typical_effort(rows):
        return median([row[effort] for row in rows if row[effort] != "?"]
                      or [float("inf")])

    groups.sort(key=typical_effort)
    for rows in groups:
        sample = f"{len(rows)} projects" if len(rows) > 1 else "1 historical example"
        print(f"\n{group_profile(table, rows).capitalize()} ({sample})")
        print(f"  Staff-months  {historical_range(rows, effort)}")
        print(f"  1,000 lines   {historical_range(rows, size)}")
        print(f"  Defects       {historical_range(rows, defects)}")
        print("  Project IDs   " + ", ".join(
            str(value) for value in sorted(row[project_id] for row in rows)
        ))


if __name__ == "__main__":
    main()
