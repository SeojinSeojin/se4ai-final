"""Summarize delivery trade-offs and budget peer groups in NASA93."""

from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import median

import ezr


def dominates(left, right, goals):
    """Return whether left matches or improves every goal and improves at least one."""
    comparisons = [
        (left[col.at] - right[col.at]) * (1 if col.goal else -1)
        for col in goals
    ]
    return min(comparisons) >= 0 and max(comparisons) > 0


def peer_groups(table, count, project_id):
    """Merge the two groups with the smallest average project-to-project distance."""
    groups = {i: [row] for i, row in enumerate(table.rows)}
    distances = {
        (i, j): ezr.xdist(table, table.rows[i], table.rows[j])
        for i, j in combinations(groups, 2)
    }

    def pair(i, j):
        return min(i, j), max(i, j)

    while len(groups) > count:
        i, j = min(distances, key=lambda key: (distances[key], key))
        left, right = groups.pop(i), groups.pop(j)
        distances.pop((i, j))
        merged = max([i, j, *groups]) + 1
        for k in groups:
            distances[pair(k, merged)] = (
                len(left) * distances.pop(pair(i, k))
                + len(right) * distances.pop(pair(j, k))
            ) / (len(left) + len(right))
        groups[merged] = left + right
    return sorted(groups.values(), key=lambda rows: (-len(rows), min(row[project_id] for row in rows)))


def main():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    table = ezr.Tbl(ezr.csv(str(path)))
    project_id = table.names.index("idX")
    ids = Counter(row[project_id] for row in table.rows)
    labels = {
        id(row): str(row[project_id]) if ids[row[project_id]] == 1
        else f"{row[project_id]} (record {number})"
        for number, row in enumerate(table.rows, start=1)
    }
    complete = [row for row in table.rows if all(row[c.at] != "?" for c in table.y)]
    frontier = [
        row for row in complete
        if not any(dominates(other, row, table.y) for other in complete)
    ]
    frontier.sort(key=lambda row: (ezr.ydist(table, row), row[project_id]))

    print(f"NASA93 delivery and budget review | {len(table.rows)} projects")
    print("\n1. Which projects delivered the best trade-offs?")
    best = frontier[0]
    size, effort, defects = (best[col.at] for col in table.y)
    print(f"Best balanced choice: project {labels[id(best)]} delivered {size:,.1f} thousand")
    print(f"lines in {effort:,.1f} staff-months, with {defects:,} recorded defects.")
    print(f"{len(frontier)} projects are on the trade-off shortlist. No other project")
    print("with complete results matched or beat any of them on all three measures")
    print("while improving at least one. The first row is the best balanced choice")
    print("when delivered size, effort and defects get equal weight after scaling.")
    if len(complete) < len(table.rows):
        print(f"Projects omitted from the shortlist analysis for missing results: "
              f"{len(table.rows) - len(complete)}")
    print(f"{'Project':>16} {'1,000 lines':>13} {'Staff-months':>14} {'Defects':>10}")
    for row in frontier:
        size, effort, defects = (row[col.at] for col in table.y)
        print(f"{labels[id(row)]:>16} {size:>13,.1f} {effort:>14,.1f} {defects:>10,}")

    print("\n2. Which project types should we budget for separately?")
    print("Five peer groups based on project ratings available for estimation.")
    print("Each rating gets equal weight. Size, effort and defects summarize")
    print("the groups after formation. Use the historical median as a starting")
    print("point and the observed effort range to see how widely costs varied.")

    names = {
        ("n", "n"): "Nominal time and storage constraints",
        ("h", "h"): "High time and storage constraints",
        ("xh", "xh"): "Extra-high time and storage constraints",
        ("vh", "xh"): "Very high time and extra-high storage constraints",
    }
    time = table.names.index("time")
    storage = table.names.index("stor")
    for rows in peer_groups(table, 5, project_id):
        peers = ezr.clone(table, rows)
        profile = (ezr.mid(peers.cols[time]), ezr.mid(peers.cols[storage]))
        name = names.get(profile, "Mixed time and storage constraints")
        if len(rows) == 1:
            name = "High-reliability, high-capability case"
        print(f"\n{name} ({len(rows)} projects)" if len(rows) > 1 else f"\n{name} (1 project)")
        if len(rows) <= 3:
            print("  Limited budget evidence from this group.")
        results = [[row[c.at] for row in rows if row[c.at] != "?"] for c in table.y]
        centers = [f"{median(values):,.1f}" if values else "unknown" for values in results]
        print(f"  Historical medians: {centers[0]} thousand lines, "
              f"{centers[1]} staff-months, {centers[2]} defects")
        if results[1]:
            print(f"  Observed effort: {min(results[1]):,.1f}–{max(results[1]):,.1f} staff-months")
        print("  Projects:", ", ".join(
            labels[id(row)] for row in sorted(rows, key=lambda row: row[project_id])
        ))


if __name__ == "__main__":
    main()
