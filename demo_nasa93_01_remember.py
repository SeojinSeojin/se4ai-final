"""Find historical project benchmarks and summarize four budget categories."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

from demo_marketing_01_remember import number


DATA = Path(__file__).with_name("data") / "nasa93dem.csv"
OUTCOMES = ("Kloc+", "Effort-", "Defects-")


def load_projects():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            size, effort = (row[column].strip() for column in OUTCOMES[:2])
            yield (
                row["idX"].strip(),
                float(size) if size not in {"", "?"} else None,
                float(effort) if effort not in {"", "?"} else None,
                number(row, OUTCOMES[2]),
                row["cplx"].strip(),
            )


def show_benchmarks(projects):
    complete = [row for row in projects if None not in row[1:4]]

    def dominates(candidate, project):
        _, size, effort, bugs, _ = candidate
        _, other_size, other_effort, other_bugs, _ = project
        return (
            size >= other_size and effort <= other_effort and bugs <= other_bugs
            and (size, effort, bugs) != (other_size, other_effort, other_bugs)
        )

    leaders = [
        row for row in complete
        if not any(dominates(candidate, row) for candidate in complete)
    ]
    print("Which projects delivered the most software for the least effort and fewest bugs?")
    print(f"{len(leaders)} of {len(complete)} projects with complete results made the shortlist.")
    if leaders:
        biggest = max(leaders, key=lambda row: row[1])
        leanest = min(leaders, key=lambda row: (row[2], row[3]))
        fewest_bugs = min(leaders, key=lambda row: (row[3], row[2]))
        print(f"Most software: project {biggest[0]} ({biggest[1]:,g} thousand lines).")
        print(f"Lowest effort: project {leanest[0]} ({leanest[2]:,g} staff-months, "
              "with fewer defects breaking effort ties).")
        print(f"Fewest defects: project {fewest_bugs[0]} ({fewest_bugs[3]:,}).")
    print("For each project below, no other project matched or beat it on all three")
    print("measures while improving at least one. Choose a benchmark near your planned size.")
    print(f"{'Project ID':>10}  {'1,000 lines':>12}  {'Staff-months':>13}  {'Defects':>10}")
    for project_id, size, effort, bugs, _ in sorted(leaders, key=lambda row: row[1]):
        print(f"{project_id:>10}  {size:>12,g}  {effort:>13,g}  {bugs:>10,}")


def show_budget_types(projects):
    cutoff = median(size for _, size, *_ in projects if size is not None)
    groups = defaultdict(list)
    for row in projects:
        _, size, _, _, complexity = row
        if size is None or complexity in {"", "?"}:
            name = "Size or complexity unknown"
        else:
            scale = "Smaller" if size < cutoff else "Larger"
            tier = "very high or extra high complexity" if complexity in {"vh", "xh"} else "up to high complexity"
            name = f"{scale}, {tier}"
        groups[name].append(row)

    print(f"\nProject types for budgeting ({len(projects)} projects)")
    print("Use planned size and the project's complexity rating to choose a type.")
    print(f"Larger starts at {cutoff:g} thousand lines, the historical median.")
    print("Use the historical median effort as a starting estimate and the effort")
    print("range to see how much comparable projects varied. Defect counts give")
    print("historical context for planning test and rework capacity.")
    for name, group in sorted(groups.items()):
        effort = [row[2] for row in group if row[2] is not None]
        defects = [row[3] for row in group if row[3] is not None]
        effort_summary = (
            f"{median(effort):,g} staff-months (range {min(effort):,g}–{max(effort):,g})"
            if effort else "staff-months unknown"
        )
        defect_summary = f"{median(defects):,g} defects" if defects else "defects unknown"
        print(f"- {name} ({len(group)} projects) — median {effort_summary}, {defect_summary}.")


if __name__ == "__main__":
    projects = list(load_projects())
    show_benchmarks(projects)
    show_budget_types(projects)
