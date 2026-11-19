"""Summarize the NASA93 projects for a software budget review."""

from collections import Counter
from pathlib import Path
from statistics import median, quantiles

import ezr


DRIVERS = dict(
    prec="similarity to past projects", flex="development flexibility",
    resl="architecture and risk resolution", team="team cohesion",
    pmat="process maturity", rely="required reliability", data="database size",
    cplx="product complexity", ruse="required reuse", docu="documentation needs",
    time="execution-time constraints", stor="storage constraints",
    pvol="platform volatility", acap="analyst capability",
    pcap="programmer capability", pcon="personnel continuity",
    apex="application experience", plex="platform experience",
    ltex="language and tool experience", tool="use of software tools",
    site="multisite development", sced="schedule rating",
)
RATINGS = dict(vl="very low", l="low", n="nominal", h="high",
               vh="very high", xh="extra high")


def show_outcomes(tbl, indices, project_labels):
    complete = [row for row in tbl.rows if all(row[c.at] != "?" for c in tbl.y)]

    def objectives(row):
        return tuple(row[c.at] if c.goal else -row[c.at] for c in tbl.y)

    def dominates(left, right):
        return all(a >= b for a, b in zip(left, right)) and left != right

    values = [(row, objectives(row)) for row in complete]
    frontier = [
        row for row, goals in values
        if not any(dominates(other, goals) for _, other in values)
    ]
    frontier.sort(key=lambda row: (ezr.ydist(tbl, row), row[indices["idX"]]))

    print("1. Which projects delivered the best trade-offs?")
    if frontier:
        print(f"Project {project_labels[id(frontier[0])]} leads on overall balance.")
    print(f"{len(frontier)} projects make the trade-off list.")
    print("Each project below has no peer that delivered at least as much code")
    print("with at most as much effort and as few defects, and did better on")
    print("at least one of those measures.")
    print("The list starts with the closest overall balance to the ideal,")
    print("giving equal weight to size, effort, and defects on normalized scales.")
    print(f"\n{'Project':>7} {'KLOC':>9} {'Staff-months':>14} {'Defects':>10}")
    for row in frontier:
        print(f"{project_labels[id(row)]:>7} {row[indices['Kloc+']]:>9,g}"
              f" {row[indices['Effort-']]:>14,g} {row[indices['Defects-']]:>10,g}")
    if len(complete) < len(tbl.rows):
        print(f"Excluded {len(tbl.rows) - len(complete)} projects with missing outcomes.")


def group_projects(tbl, count=5):
    """Cluster using project drivers and actual projects as representatives."""
    rows = tbl.rows
    distances = [
        [0 if i == j else ezr.xdist(tbl, left, right) for j, right in enumerate(rows)]
        for i, left in enumerate(rows)
    ]
    projects = range(len(rows))
    medoids = [min(projects, key=lambda i: sum(distances[i]))]
    while len(medoids) < min(count, len(rows)):
        medoids.append(max(
            (i for i in projects if i not in medoids),
            key=lambda i: min(distances[i][m] for m in medoids),
        ))

    while True:
        groups = {m: [m] for m in medoids}
        for i in projects:
            if i not in groups:
                groups[min(medoids, key=lambda m: distances[i][m])].append(i)
        updated = [
            min(members, key=lambda i: (sum(distances[i][j] for j in members), i != m))
            for m, members in groups.items()
        ]
        if updated == medoids:
            return [(rows[m], [rows[i] for i in members]) for m, members in groups.items()]
        medoids = updated


def profile(tbl, rows):
    """Pick common ratings that distinguish the group from the full portfolio."""
    features = []
    for col in tbl.x:
        if not isinstance(col, ezr.Sym):
            continue
        counts = Counter(row[col.at] for row in rows if row[col.at] != "?")
        for value, count in counts.items():
            share = count / len(rows)
            lift = share - col.has[value] / col.n
            if share >= 0.5 and lift > 0:
                features.append((lift, col.txt, value, count))
    features.sort(key=lambda item: (-item[0], item[1]))
    return features[:3]


def show_groups(tbl, indices, project_labels):
    print("\n2. What types of projects should we budget for differently?")
    print("Five groups based on project ratings such as complexity and team capability.")
    print("Use the typical effort and middle-half spread as historical budget benchmarks.")
    print("KLOC means thousands of lines of code. Defects are counts.")
    groups = group_projects(tbl)
    groups.sort(key=lambda group: median(
        [row[indices["Effort-"]] for row in group[1]
         if row[indices["Effort-"]] != "?"] or [float("inf")]
    ))
    for number, (example, rows) in enumerate(groups, 1):
        features = profile(tbl, rows)
        labels = [f"{RATINGS.get(value, value).capitalize()} {DRIVERS.get(key, key)}"
                  for _, key, value, _ in features]
        name = " / ".join(labels[:2]) or "Mixed ratings"
        print(f"\n{number}. {name} ({len(rows)} projects)")
        for label, (_, _, _, count) in zip(labels, features):
            print(f"   {label} in {count} of {len(rows)} projects")
        for field, label in (("Kloc+", "KLOC"), ("Effort-", "Staff-months"),
                             ("Defects-", "Defects")):
            values = [row[indices[field]] for row in rows if row[indices[field]] != "?"]
            if not values:
                print(f"   {label}: unavailable")
                continue
            summary = f"median {median(values):,.1f}"
            if len(values) > 1:
                low, _, high = quantiles(values, n=4, method="inclusive")
                summary += f", middle half {low:,.1f} to {high:,.1f}"
            print(f"   {label}: {summary}")
        ids = ", ".join(project_labels[id(row)]
                        for row in sorted(rows, key=lambda row: row[indices["idX"]]))
        print(f"   Representative project {project_labels[id(example)]}. Members: {ids}")


def main():
    data = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    tbl = ezr.Tbl(ezr.csv(str(data)))
    indices = {name: i for i, name in enumerate(tbl.names)}
    print(f"NASA software budget review | {len(tbl.rows)} historical projects\n")
    id_column = indices["idX"]
    totals = Counter(row[id_column] for row in tbl.rows)
    seen = Counter()
    project_labels = {}
    for row in tbl.rows:
        project_id = row[id_column]
        seen[project_id] += 1
        suffix = f".{seen[project_id]}" if totals[project_id] > 1 else ""
        project_labels[id(row)] = f"{project_id}{suffix}"
    if any(count > 1 for count in totals.values()):
        print("Repeated project IDs have a suffix showing their order in the file.\n")
    show_outcomes(tbl, indices, project_labels)
    show_groups(tbl, indices, project_labels)


if __name__ == "__main__":
    main()
