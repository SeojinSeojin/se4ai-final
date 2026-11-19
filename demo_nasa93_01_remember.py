"""Report historical project trade-offs and budget reference groups."""

from collections import Counter
from pathlib import Path
from statistics import median

import ezr


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
DRIVERS = dict(zip(
    "prec flex resl team pmat rely data cplx ruse docu time stor pvol "
    "acap pcap pcon apex plex ltex tool site sced".split(),
    (
        "precedent", "development flexibility", "architecture and risk resolution",
        "team cohesion", "process maturity", "required reliability", "database size",
        "product complexity", "required reusability", "documentation needs",
        "execution time constraint", "storage constraint", "platform volatility",
        "analyst capability", "programmer capability", "personnel continuity",
        "applications experience", "platform experience", "language and tool experience",
        "software tool support", "multisite coordination", "schedule pressure",
    ),
))
RATINGS = dict(zip(
    "vl l n h vh xh".split(),
    ("very low", "low", "nominal", "high", "very high", "extra high"),
))


def number(value):
    return "unknown" if value == "?" else f"{value:,.6g}"


def outcomes(tbl, id_at, goals, project_label):
    complete = [row for row in tbl.rows if all(row[c.at] != "?" for c in goals)]

    def dominates(left, right):
        gains = [(left[c.at] - right[c.at]) * (1 if c.goal else -1) for c in goals]
        return min(gains) >= 0 and max(gains) > 0

    frontier = [row for row in complete
                if not any(dominates(other, row) for other in complete)]
    ranked = sorted(frontier, key=lambda row: (ezr.ydist(tbl, row), row[id_at]))
    print("1. Which projects delivered the best trade-offs?")
    if len(complete) < len(tbl.rows):
        print(f"Compared {len(complete)} projects with all three outcomes recorded.")
    if not ranked:
        return
    print(f"Project {project_label(ranked[0])} is the best balanced choice when size, "
          "effort and defects get equal weight after scaling.")
    print(f"{len(frontier)} projects represent the best trade-offs. For each one, no other "
          "project matched or beat it on all three outcomes and improved on at least one.")
    print(f"{'Project':>7}  {'Size (KLOC)':>12}  {'Staff-months':>14}  {'Defects':>10}")
    for row in ranked:
        size, effort, defects = (number(row[c.at]) for c in goals)
        print(f"{project_label(row):>7}  {size:>12}  {effort:>14}  {defects:>10}")


def cluster(tbl, count):
    """Group projects around actual projects using ezr's input distance."""
    rows = tbl.rows
    indices = range(len(rows))
    distances = [[ezr.xdist(tbl, row, other) if i != j else 0
                  for j, other in enumerate(rows)] for i, row in enumerate(rows)]

    def cost(medoids):
        return sum(min(row[m] for m in medoids) for row in distances)

    medoids = ()
    for _ in range(count):
        best = min((i for i in indices if i not in medoids),
                   key=lambda i: cost((*medoids, i)))
        medoids = (*medoids, best)

    current = cost(medoids)
    while True:
        swaps = (medoids[:j] + (i,) + medoids[j + 1:]
                 for j in range(count) for i in indices if i not in medoids)
        best = min(swaps, key=cost, default=medoids)
        improved = cost(best)
        if improved >= current - 1e-12:
            break
        medoids, current = best, improved

    groups = {m: [] for m in medoids}
    for i, row in enumerate(rows):
        closest = min(medoids, key=lambda m: (distances[i][m], m != i, m))
        groups[closest].append(row)
    return [(rows[m], group) for m, group in groups.items()]


def budget_groups(tbl, id_at, goals, project_label):
    print("\n2. What project types can we budget for differently?")
    print("Four groups use the project ratings available for estimation. Each rating")
    print("has equal weight, and different rating levels count as a mismatch.")
    print("Use the median staff-months as a historical starting point and check the")
    print("observed effort range and typical size before applying it to a new project.")

    def values(rows, col):
        return [row[col.at] for row in rows if row[col.at] != "?"]

    def typical(rows, col):
        observed = values(rows, col)
        return median(observed) if observed else "?"

    size, effort, defects = goals
    profiles = cluster(tbl, 4)
    profiles.sort(key=lambda pair: (typical(pair[1], effort) == "?",
                                    typical(pair[1], effort)))

    for example, rows in profiles:
        profile = ezr.clone(tbl, rows)
        descriptors = []
        for col in profile.x:
            rating = ezr.mid(col)
            overall = tbl.cols[col.at]
            if isinstance(col, ezr.Sym) and col.n and isinstance(overall, ezr.Sym):
                share = col.has[rating] / col.n
                lift = share - overall.has[rating] / overall.n
                descriptors.append((lift, f"{RATINGS.get(rating, rating)} "
                                          f"{DRIVERS.get(col.txt, col.txt)}"))
        traits = ", ".join(label for _, label in sorted(descriptors, reverse=True)[:2])
        effort_values = values(rows, effort)
        spread = (f"{number(min(effort_values))}–{number(max(effort_values))}"
                  if effort_values else "unknown")
        print(f"\n{traits.capitalize()} ({len(rows)} projects, example #{project_label(example)})")
        print(f"  Median effort {number(typical(rows, effort))} staff-months "
              f"(observed range {spread})")
        print(f"  Median size {number(typical(rows, size))} KLOC, "
              f"median defects {number(typical(rows, defects))}")
        members = sorted(rows, key=lambda row: row[id_at])
        print("  Project IDs " + ", ".join(map(project_label, members)))


def main():
    tbl = ezr.Tbl(ezr.csv(str(DATA)))
    id_at = tbl.names.index("idX")
    goals = [next(col for col in tbl.y if col.txt == name)
             for name in ("Kloc+", "Effort-", "Defects-")]
    print(f"NASA software project review | {len(tbl.rows)} historical projects")
    print("KLOC means thousands of lines of code.\n")
    counts = Counter(row[id_at] for row in tbl.rows)
    occurrence = Counter()
    labels = {}
    for row in tbl.rows:
        project_id = row[id_at]
        occurrence[project_id] += 1
        labels[id(row)] = (f"{project_id} ({occurrence[project_id]})"
                           if counts[project_id] > 1 else str(project_id))
    if any(count > 1 for count in counts.values()):
        print("Repeated project IDs are numbered in source order, such as 29 (1) and 29 (2).\n")

    def project_label(row):
        return labels[id(row)]

    outcomes(tbl, id_at, goals, project_label)
    budget_groups(tbl, id_at, goals, project_label)


if __name__ == "__main__":
    main()
