"""Summarize delivery trade-offs and budget reference classes for NASA93."""

from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import median

import ezr


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
DRIVERS = {
    "prec": "similarity to past work", "flex": "development flexibility",
    "resl": "architecture and risk resolution", "team": "team cohesion",
    "pmat": "process maturity", "rely": "required reliability",
    "data": "database size", "cplx": "product complexity",
    "ruse": "required reusability", "docu": "documentation requirements",
    "time": "execution-time constraint", "stor": "storage constraint",
    "pvol": "platform volatility", "acap": "analyst capability",
    "pcap": "programmer capability", "pcon": "personnel continuity",
    "apex": "application experience", "plex": "platform experience",
    "ltex": "language and tool experience", "tool": "software tool support",
    "site": "multisite support", "sced": "schedule compression rating",
}
LEVELS = {"vl": "very low", "l": "low", "n": "nominal",
          "h": "high", "vh": "very high", "xh": "extra high"}


def tradeoffs(table):
    """Keep projects for which no peer meets every goal and beats one."""
    complete = [row for row in table.rows
                if all(row[col.at] != "?" for col in table.y)]

    def objectives(row):
        return tuple(row[col.at] if col.goal else -row[col.at]
                     for col in table.y)

    outcomes = [objectives(row) for row in complete]
    frontier = [row for row, values in zip(complete, outcomes)
                if not any(other != values and all(a >= b for a, b in zip(other, values))
                           for other in outcomes)]
    return sorted(frontier, key=lambda row: ezr.ydist(table, row)), len(complete)


def project_groups(table, count=5):
    """Merge the closest groups, measuring distance by their farthest pair."""
    groups = {i: [row] for i, row in enumerate(table.rows)}
    distances = {(i, j): ezr.xdist(table, groups[i][0], groups[j][0])
                 for i, j in combinations(groups, 2)}
    while len(groups) > count:
        left, right = min(distances, key=lambda pair: (distances[pair], pair))
        for other in groups.keys() - {left, right}:
            left_key = tuple(sorted((left, other)))
            right_key = tuple(sorted((right, other)))
            distances[left_key] = max(distances[left_key], distances.pop(right_key))
        del distances[left, right]
        groups[left].extend(groups.pop(right))
    return groups.values()


def profile(table, rows):
    """Find common driver ratings that distinguish this group from its peers."""
    group = ezr.clone(table, rows)
    candidates = []
    for col in group.x:
        if not col.n:
            continue
        rating = ezr.mid(col)
        share = col.has[rating] / len(rows)
        overall_share = table.cols[col.at].has[rating] / len(table.rows)
        candidates.append((share - overall_share, share, col.txt, rating))
    return sorted(candidates, reverse=True)[:2]


def outcomes(row, columns):
    size, effort, defects = (row[at] for at in columns)
    return f"{size:>11,.1f}  {effort:>11,.1f}  {defects:>11,}"


def display(value):
    return "unavailable" if value is None else f"{value:,.1f}"


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    id_at = table.names.index("idX")
    goals = [table.names.index(name) for name in ("Kloc+", "Effort-", "Defects-")]
    frontier, complete_count = tradeoffs(table)
    id_counts = Counter(row[id_at] for row in table.rows)
    record_numbers = {id(row): number for number, row in enumerate(table.rows, start=1)}

    def project_label(row):
        project_id = row[id_at]
        if id_counts[project_id] > 1:
            return f"{project_id} (record {record_numbers[id(row)]})"
        return str(project_id)

    print(f"Delivery trade-offs across {len(table.rows)} NASA software projects")
    print(f"{len(frontier)} of {complete_count} projects with all three outcomes are on the trade-off frontier.")
    print("For each, no historical peer delivered at least as much code with")
    print("at most as much effort and at most as many defects, and improved one of those.")
    if frontier:
        print(f"Project {project_label(frontier[0])} is the best balance when the three goals are weighted")
        print("equally after scaling each to the historical distribution.")
        print("The frontier is ordered by the same balance score.")
        most_code = max(frontier, key=lambda row: row[goals[0]])
        fewest_defects = min(frontier, key=lambda row: row[goals[2]])
        least_effort = min(row[goals[1]] for row in frontier)
        low_effort_ids = ", ".join(project_label(row) for row in table.rows
                                   if row[goals[1]] == least_effort)
        print(f"Most code: project {project_label(most_code)}."
              f" Fewest defects: project {project_label(fewest_defects)}.")
        print(f"Least effort: {least_effort:g} staff-months (project IDs {low_effort_ids}).")
        print(f"{'Project':>16}  {'1,000 LOC':>11}  {'Staff-mo.':>11}  {'Defects':>11}")
        for row in frontier:
            print(f"{project_label(row):>16}  {outcomes(row, goals)}")
    if complete_count < len(table.rows):
        print(f"Projects omitted for missing outcomes: {len(table.rows) - complete_count}.")

    effort_at = goals[1]

    def typical(rows, at):
        values = [row[at] for row in rows if row[at] != "?"]
        return median(values) if values else None

    print("\nFive project types for budgeting")
    print("Groups use the recorded project ratings. Each rating has equal weight,")
    print("and any two different ratings count as a mismatch. Project outcomes,")
    print("IDs, centers, years, and elapsed months are excluded from grouping.")
    print("Five groups were formed by repeatedly merging the pair whose farthest")
    print("members were most similar.")
    print("Use the historical median effort as a starting point and the observed")
    print("range to see how widely effort varied among similar projects.")
    groups = sorted(project_groups(table),
                    key=lambda rows: typical(rows, effort_at) or 0)
    if any(count > 1 for count in id_counts.values()):
        print("Repeated project IDs are labeled with their data record number.")
    for rows in groups:
        characteristics = profile(table, rows)
        labels = [f"{LEVELS.get(rating, rating)} {DRIVERS.get(name, name)}"
                  for _, _, name, rating in characteristics]
        print(f"\n{' / '.join(labels).capitalize()} ({len(rows)} projects)")
        print("  Ratings in this group: " + ", ".join(
            f"{label} ({share:.0%})" for label, (_, share, _, _) in zip(labels, characteristics)
        ))
        size, effort, defects = (typical(rows, at) for at in goals)
        print(f"  Medians: {display(size)} thousand lines, {display(effort)} staff-months,"
              f" {display(defects)} defects")
        efforts = [row[effort_at] for row in rows if row[effort_at] != "?"]
        if efforts:
            print(f"  Observed effort: {min(efforts):,.1f} to {max(efforts):,.1f} staff-months")
        print("  Project IDs: " + ", ".join(project_label(row) for row in sorted(rows, key=lambda row: row[id_at])))


if __name__ == "__main__":
    main()
