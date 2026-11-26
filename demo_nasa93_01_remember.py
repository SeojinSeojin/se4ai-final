"""Rank historical NASA projects and summarize four budgeting groups."""

from collections import defaultdict
from pathlib import Path
from statistics import median

from demo_marketing_01_remember import percentile_ranks, read_moot


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, BUGS = GOALS = ("Kloc+", "Effort-", "Defects-")
GROUPS = {
    (False, False): "Smaller, up to high complexity",
    (False, True): "Smaller, very high or extra high complexity",
    (True, False): "Larger, up to high complexity",
    (True, True): "Larger, very high or extra high complexity",
}


def print_shortlist(projects):
    eligible = [(record, row) for record, row in projects
                if all(row[field] is not None for field in GOALS)]
    directions = {field: 1 if field.endswith("+") else -1 for field in GOALS}
    ranks = {field: percentile_ranks(directions[field] * row[field] for _, row in eligible)
             for field in GOALS}

    def score(project):
        _, row = project
        return sum(ranks[field][directions[field] * row[field]] for field in GOALS)

    print("Which projects delivered the most code for the least effort and fewest bugs?")
    print(f"Top five trade-offs among {len(eligible)} projects with all three outcomes.")
    print("We give equal weight to the rankings for more code, less effort and fewer bugs.")
    print("Record numbers start at 1 after the CSV header.")
    for record, row in sorted(eligible, key=lambda project: (-score(project), project[0]))[:5]:
        print(f"  Record {record:>2} | {row[SIZE]:g} thousand lines | "
              f"{row[EFFORT]:,.1f} staff-months | {row[BUGS]:,.0f} defects")


def print_budget_groups(projects):
    cutoff = median(row[SIZE] for _, row in projects if row[SIZE] is not None)
    groups = defaultdict(list)
    for record, row in projects:
        complexity = (row["cplx"] or "").strip()
        if row[SIZE] is None or complexity in ("", "?"):
            groups["Size or complexity unknown"].append((record, row))
        else:
            group = GROUPS[row[SIZE] >= cutoff, complexity in ("vh", "xh")]
            groups[group].append((record, row))

    print(f"\nHow should we group all {len(projects)} projects for budgeting?")
    print(f"Larger means at least {cutoff:g} thousand lines of code, the historical median.")
    print("Use the group medians as starting points for staffing and defect planning.")
    print("The historical effort ranges show how widely staffing needs varied.")
    for group in (*GROUPS.values(), "Size or complexity unknown"):
        members = groups[group]
        if not members:
            continue
        efforts = [row[EFFORT] for _, row in members if row[EFFORT] is not None]
        defects = [row[BUGS] for _, row in members if row[BUGS] is not None]
        effort = (f"{median(efforts):,.0f} staff-months "
                  f"(range {min(efforts):,.1f} to {max(efforts):,.1f})"
                  if efforts else "staff-months unknown")
        bugs = f"{median(defects):,.0f} defects" if defects else "defects unknown"
        print(f"  {group} | {len(members)} projects")
        print(f"    Medians | {effort} | {bugs}")
        print("    Records " + ", ".join(str(record) for record, _ in members))


def main():
    projects = list(read_moot(DATA))
    print_shortlist(projects)
    print_budget_groups(projects)


if __name__ == "__main__":
    main()
