"""Find historical project benchmarks and scope bands for budget planning."""

from math import log1p
from pathlib import Path
from statistics import median

from demo_marketing_01_remember import group_profiles, load_customers


DATA = Path(__file__).with_name("data") / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
GOALS = (SIZE, EFFORT, DEFECTS)


def print_benchmarks(projects):
    complete = [
        (line, *(row[goal] for goal in GOALS))
        for line, row in projects if all(row[goal] is not None for goal in GOALS)
    ]
    print("Which projects delivered more software with less effort and fewer bugs?")
    print(f"Compared {len(complete)} of {len(projects)} projects with all three outcomes recorded.")
    if not complete:
        return
    biggest = max(complete, key=lambda record: (record[1], -record[2], -record[3]))
    leanest = min(complete, key=lambda record: (record[2], record[3], -record[1]))
    cleanest = min(complete, key=lambda record: (record[3], record[2], -record[1]))
    print(f"Most software: line {biggest[0]}. Least effort: line {leanest[0]}"
          f" (ties favor fewer defects). Fewest defects: line {cleanest[0]}.")
    print("Each project below is a benchmark. No other project matched or beat it")
    print("on all three measures and did better on at least one.")
    print(f"{'CSV line':>8} {'1,000s of lines':>16} {'Staff-months':>14} {'Defects':>10}")

    for line, size, effort, defects in sorted(complete, key=lambda record: -record[1]):
        if any(
            other_size >= size and other_effort <= effort and other_defects <= defects
            and (other_size, other_effort, other_defects) != (size, effort, defects)
            for _, other_size, other_effort, other_defects in complete
        ):
            continue
        print(f"{line:8d} {size:16,.2f} {effort:14,.2f} {defects:10,.0f}")


def print_budget_groups(projects):
    sized = sorted(
        ((line, row) for line, row in projects if row[SIZE] is not None),
        key=lambda project: project[1][SIZE],
    )
    print("\nWhat project types can we budget for differently?")
    print(f"Grouped {len(sized)} of {len(projects)} projects into scope bands using")
    print("software size on a log scale. Use the median effort in the closest")
    print("size band as a first estimate, and use the observed range to discuss contingency.")
    if not sized:
        return

    names = ("Small", "Medium", "Large", "Very large")
    profiles = [(log1p(row[SIZE]),) for _, row in sized]
    groups = sorted(group_profiles(profiles, groups=len(names)), key=min)
    for name, group in zip(names, groups):
        members = [sized[i] for i in group]
        sizes = [row[SIZE] for _, row in members]
        print(f"\n{name} scope ({len(members)} projects, {min(sizes):,.2f}–{max(sizes):,.2f} thousand lines)")
        for field, label in ((EFFORT, "staff-months"), (DEFECTS, "recorded defects")):
            values = [row[field] for _, row in members if row[field] is not None]
            if values:
                print(f"  Median {median(values):,.1f} {label} "
                      f"(observed range {min(values):,.1f}–{max(values):,.1f}, {len(values)} projects)")
        print("  CSV lines " + ", ".join(str(line) for line, _ in sorted(members)))


if __name__ == "__main__":
    print("NASA software project history (CSV line numbers include the header)\n")
    projects = list(load_customers(DATA))
    print_benchmarks(projects)
    print_budget_groups(projects)
