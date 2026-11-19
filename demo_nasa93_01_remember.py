"""Summarize past NASA software outcomes and group comparable projects."""

from pathlib import Path
from statistics import median

import ezr


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
OUTCOMES = ("Kloc+", "Effort-", "Defects-")
RATINGS = {
    "vl": "very low", "l": "low", "n": "nominal", "h": "high",
    "vh": "very high", "xh": "extra high",
}
DRIVERS = {
    "prec": "prior experience with similar projects",
    "flex": "development flexibility",
    "resl": "architecture and risk resolution",
    "team": "team cohesion",
    "pmat": "process maturity",
    "rely": "required reliability",
    "data": "database size",
    "cplx": "product complexity",
    "ruse": "required reuse",
    "docu": "documentation",
    "time": "execution-time constraint",
    "stor": "storage constraint",
    "pvol": "platform volatility",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "pcon": "staff continuity",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "software tool use",
    "site": "multisite development support",
    "sced": "schedule pressure",
}


def dominates(left, right, goals):
    """Test whether left is at least as good on every goal and better on one."""
    comparisons = [
        (left[col.at] - right[col.at]) * (1 if col.goal else -1)
        for col in goals
    ]
    return min(comparisons) >= 0 and max(comparisons) > 0


def print_best_projects(table, id_at):
    complete = [row for row in table.rows if all(row[c.at] != "?" for c in table.y)]
    if len(complete) < len(table.rows):
        print(f"Ranked {len(complete)} projects with all three outcomes recorded.")
    if not complete:
        return

    frontier = [
        row for row in complete
        if not any(dominates(other, row, table.y) for other in complete)
    ]
    frontier.sort(key=lambda row: (ezr.ydist(table, row), row[id_at]))
    print("Projects that delivered the best trade-offs")
    print("Each project below has a combination of size, effort and defects "
          "that no other project beats on one measure while matching or "
          "improving on the other two.")
    print("First is the closest overall to high output, low effort and few "
          "defects, with equal weight on the three measures after scaling.")
    print(f"{'Project':>7} {'Thousands of lines':>19} {'Staff-months':>13} {'Defects':>8}")
    for row in frontier:
        size, effort, defects = (row[table.names.index(name)] for name in OUTCOMES)
        print(f"{row[id_at]:>7} {size:>19,.1f} {effort:>13,.1f} {defects:>8,}")


def project_groups(table, count):
    """Merge groups by Ward linkage on the project ratings."""
    groups = [[row] for row in table.rows]
    distances = {}
    for i, group in enumerate(groups):
        for j in range(i):
            distances[j, i] = ezr.xdist(table, groups[j][0], group[0]) ** 2

    active = list(range(len(groups)))
    while len(active) > count:
        a, b = min(distances, key=lambda pair: (distances[pair], pair))
        size_a, size_b = len(groups[a]), len(groups[b])
        active.remove(b)
        for c in active:
            if c == a:
                continue
            pair_a = (min(a, c), max(a, c))
            pair_b = (min(b, c), max(b, c))
            size_c = len(groups[c])
            distances[pair_a] = (
                (size_a + size_c) * distances[pair_a]
                + (size_b + size_c) * distances.pop(pair_b)
                - size_c * distances[a, b]
            ) / (size_a + size_b + size_c)
        del distances[a, b]
        groups[a].extend(groups[b])
    return [groups[i] for i in active]


def group_profile(table, rows):
    """Describe the most overrepresented common ratings in the group."""
    local = ezr.clone(table, rows)
    features = []
    for col in local.x:
        if not isinstance(col, ezr.Sym) or not col.n:
            continue
        value = ezr.mid(col)
        share = col.has[value] / col.n
        overall = table.cols[col.at]
        lift = share - overall.has[value] / overall.n
        if lift > 0:
            features.append((lift, col.txt, value, share))
    return sorted(features, key=lambda item: (-item[0], item[1]))[:2]


def print_groups(table, id_at):
    print("\nFive project types for budgeting")
    print("Grouped by project ratings such as complexity and team experience. "
          "Size, effort and defects are historical outcomes shown for comparison.")
    groups = project_groups(table, count=5)
    effort_at = table.names.index("Effort-")

    def typical_effort(rows):
        values = [row[effort_at] for row in rows if row[effort_at] != "?"]
        return median(values) if values else float("inf")

    groups.sort(key=typical_effort)

    for rows in groups:
        profile = group_profile(table, rows)
        label = " / ".join(
            f"{DRIVERS.get(driver, driver)} rated {RATINGS.get(value, value)}"
            for _, driver, value, _ in profile
        ) or "Mixed project ratings"
        print(f"\n{label.capitalize()} ({len(rows)} projects)")
        for _, driver, value, share in profile:
            print(f"  {share:.0%} of recorded {DRIVERS.get(driver, driver)} "
                  f"ratings were {RATINGS.get(value, value)}.")
        for name, unit in zip(OUTCOMES, ("thousand lines", "staff-months", "defects")):
            col = table.names.index(name)
            values = [row[col] for row in rows if row[col] != "?"]
            if values:
                print(f"  Median {median(values):,.1f} {unit} "
                      f"(range {min(values):,.1f} to {max(values):,.1f}, "
                      f"{len(values)} recorded)")
            else:
                print(f"  No recorded values for {unit}")
        print("  Project IDs " + ", ".join(str(i) for i in sorted(row[id_at] for row in rows)))

    print("\nThe historical file contains two separate records labeled project 29.")
    print("Use the median staff-months as a starting estimate for a similar "
          "project and the observed range to see how much past effort varied.")


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    id_at = table.names.index("idX")
    print(f"NASA software project history ({len(table.rows)} projects)\n")
    print_best_projects(table, id_at)
    print_groups(table, id_at)


if __name__ == "__main__":
    main()
