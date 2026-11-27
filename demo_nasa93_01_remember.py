"""Show historical project benchmarks and budget groups for Morgan."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from demo_marketing_01_remember import percentile, read_moot


DATA = Path(__file__).with_name("data") / "nasa93dem.csv"
GOALS = ("Kloc", "Effort", "Defects")


def read_projects():
    # The shared reader skips idX. Keep it separately for project lookup.
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        records = zip(csv.DictReader(source), read_moot(DATA))
        for number, (record, project) in enumerate(records, start=1):
            yield dict(project, project_id=record["idX"], record=number)


def project_label(row):
    return f"{row['project_id']} (record {row['record']})"


def print_benchmarks(projects):
    print(f"Which of our {len(projects)} projects delivered the most for the least?")
    complete = [row for row in projects if all(row[goal] is not None for goal in GOALS)]
    if len(complete) < len(projects):
        print(f"Skipped {len(projects) - len(complete)} projects with missing outcomes.")
    if not complete:
        return

    def outcomes(row):
        return -row["Kloc"], row["Effort"], row["Defects"]

    results = [outcomes(row) for row in complete]
    benchmarks = []
    for row, result in zip(complete, results):
        if not any(other != result and all(a <= b for a, b in zip(other, result))
                   for other in results):
            benchmarks.append(row)

    ordered_goals = [sorted(values) for values in zip(*results)]

    def score(row):
        return mean(percentile(value, ordered)
                    for value, ordered in zip(outcomes(row), ordered_goals))

    print(f"{len(benchmarks)} projects had no peer that matched or beat them on all")
    print("three measures and did better on at least one. Start with these five,")
    print("ranked by giving equal weight to the size, effort, and defect rankings.")
    print("Record numbers count data rows from 1 and distinguish repeated project IDs.")
    ranked = sorted(benchmarks, key=score)
    for row in ranked[:5]:
        print(f"  Project {project_label(row)} | {row['Kloc']:g} thousand lines"
              f" | {row['Effort']:g} staff-months | {row['Defects']:g} defects")
    if ranked[5:]:
        print("  Other benchmark project records " +
              ", ".join(str(row["record"]) for row in sorted(
                  ranked[5:], key=lambda row: row["record"])))


def typical(rows, column):
    values = [row[column] for row in rows if row[column] is not None]
    return f"{median(values):,.1f}" if values else "unknown"


def print_budget_groups(projects):
    sizes = [row["Kloc"] for row in projects if row["Kloc"] is not None]
    cutoff = median(sizes) if sizes else None
    groups = defaultdict(list)
    for row in projects:
        if row["Kloc"] is None or row["cplx"] is None:
            group = "Size or complexity unknown"
        else:
            size = "Smaller" if row["Kloc"] <= cutoff else "Larger"
            complexity = ("very high or extra high complexity"
                          if row["cplx"].strip() in {"vh", "xh"}
                          else "lower complexity")
            group = f"{size}, {complexity}"
        groups[group].append(row)

    print("\nWhat project types should we budget for separately?")
    if cutoff is not None:
        print(f"Smaller means {cutoff:g} thousand lines or fewer, the historical median.")
    print("Use each group's median staff-months as a starting estimate and its")
    print("median defect count to gauge the load on testing and fixes.")
    for group, rows in sorted(groups.items()):
        print(f"  {group} | {len(rows)} projects"
              f" | {typical(rows, 'Effort')} staff-months"
              f" | {typical(rows, 'Defects')} defects")
        print("    Project records " + ", ".join(str(row["record"]) for row in rows))


if __name__ == "__main__":
    projects = list(read_projects())
    print_benchmarks(projects)
    print_budget_groups(projects)
