"""Summarize NASA93 delivery trade-offs and budget reference groups."""

from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import median

import ezr


def pareto_front(rows, goals):
    """Keep projects for which no other project improves a goal without a trade-off."""
    scores = [
        tuple(row[col.at] if col.goal else -row[col.at] for col in goals)
        for row in rows
    ]
    return [
        row for row, score in zip(rows, scores)
        if not any(
            all(a >= b for a, b in zip(other, score)) and other != score
            for other in scores
        )
    ]


def project_groups(table, count):
    """Group projects around real examples using only project ratings."""
    rows = table.rows
    distances = [[0.0] * len(rows) for _ in rows]
    for left, right in combinations(range(len(rows)), 2):
        distances[left][right] = distances[right][left] = ezr.xdist(
            table, rows[left], rows[right]
        )

    def cost(centers):
        return sum(min(distances[i][center] for center in centers) for i in indices)

    indices = tuple(range(len(rows)))
    centers = ()
    for _ in range(count):
        centers = min(
            (centers + (i,) for i in indices if i not in centers), key=cost
        )

    while True:
        best = min(
            (
                centers[:slot] + (i,) + centers[slot + 1:]
                for slot in range(count)
                for i in indices if i not in centers
            ),
            key=cost,
        )
        if cost(best) >= cost(centers) - 1e-12:
            break
        centers = best

    groups = {center: [] for center in centers}
    for i, row in enumerate(rows):
        center = min(centers, key=lambda c: (distances[i][c], c != i, c))
        groups[center].append(row)
    return [(rows[center], group) for center, group in groups.items()]


def rating_profile(table, group):
    names = {
        "prec": "precedent", "flex": "development flexibility",
        "resl": "architecture and risk resolution", "team": "team cohesion",
        "pmat": "process maturity", "rely": "required reliability",
        "data": "database size", "cplx": "product complexity",
        "ruse": "required reuse", "docu": "documentation",
        "time": "execution time constraint", "stor": "storage constraint",
        "pvol": "platform volatility", "acap": "analyst capability",
        "pcap": "programmer capability", "pcon": "personnel continuity",
        "apex": "application experience", "plex": "platform experience",
        "ltex": "language and tool experience", "tool": "software tool use",
        "site": "multisite development", "sced": "required schedule",
    }
    levels = {
        "vl": "very low", "l": "low", "n": "nominal",
        "h": "high", "vh": "very high", "xh": "extra high",
    }
    descriptions = []
    for col in table.x:
        counts = Counter(row[col.at] for row in group if row[col.at] != "?")
        if counts:
            value, count = counts.most_common(1)[0]
            share = count / len(group)
            overall = col.has[value] / len(table.rows)
            label = names[col.txt]
            level = levels.get(value, value)
            descriptions.append((share - overall, label, level, count))
    return sorted(descriptions, reverse=True)[:3]


def main():
    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    table = ezr.Tbl(ezr.csv(str(path)))
    project_id, size, effort, defects = (
        table.names.index(name) for name in ("idX", "Kloc+", "Effort-", "Defects-")
    )
    id_counts = Counter(row[project_id] for row in table.rows)
    seen = Counter()
    labels = {}
    for row in table.rows:
        value = row[project_id]
        seen[value] += 1
        labels[id(row)] = (
            f"{value} (#{seen[value]})" if id_counts[value] > 1 else str(value)
        )
    complete = [
        row for row in table.rows if all(row[col.at] != "?" for col in table.y)
    ]
    frontier = pareto_front(complete, table.y)

    print(f"NASA93 budget review | {len(table.rows)} historical projects")
    print("Repeated project IDs are numbered in file order.")
    print("\n1. Which projects delivered the best trade-offs?")
    print("Every project below is on the shortlist. No other project with all three")
    print("figures delivered at least as much code with no more effort or defects")
    print("and improved at least one of those figures.")
    print(f"Compared {len(complete)} projects with all three figures. "
          f"{len(frontier)} made the shortlist.")
    if frontier:
        for index, caption, choose in (
            (size, "Most code", max),
            (effort, "Least effort", min),
            (defects, "Fewest defects", min),
        ):
            extreme = choose(row[index] for row in frontier)
            projects = ", ".join(labels[id(row)] for row in frontier if row[index] == extreme)
            print(f"{caption} among shortlisted projects: {projects}")
    print(f"{'Project':>9} {'1,000 lines':>12} {'Staff-months':>13} {'Defects':>9}")
    for row in sorted(frontier, key=lambda row: (-row[size], row[effort], row[project_id])):
        print(f"{labels[id(row)]:>9} {row[size]:>12,.2f} "
              f"{row[effort]:>13,.1f} {row[defects]:>9,}")

    print("\n2. Four project types for budget comparisons")
    print("Projects are grouped by their project ratings, with each rating weighted")
    print("equally. Code size, effort and defects are summarized after grouping.")
    print("Use median effort and its range as historical references. For a new")
    print("budget, look for projects of similar code size within the closest type.")
    groups = project_groups(table, 4)
    for example, group in sorted(groups, key=lambda item: item[0][project_id]):
        profile = rating_profile(table, group)
        name = ", ".join(f"{level} {label}" for _, label, level, _ in profile[:2])
        print(f"\n{name.capitalize()} | {len(group)} projects "
              f"| representative project {labels[id(example)]}")
        for _, label, level, count in profile:
            print(f"  {level.capitalize()} {label} in {count}/{len(group)} projects")
        for index, unit in (
            (size, "thousand lines of code"), (effort, "staff-months"), (defects, "defects")
        ):
            values = [row[index] for row in group if row[index] != "?"]
            if values:
                print(f"  Median {median(values):,.2f} {unit} "
                      f"(range {min(values):,.2f} to {max(values):,.2f}, "
                      f"{len(values)} recorded)")
        ids = ", ".join(labels[id(row)] for row in sorted(group, key=lambda r: r[project_id]))
        print(f"  Project IDs: {ids}")


if __name__ == "__main__":
    main()
