"""Find historical project trade-offs and size-based budget benchmarks."""

from pathlib import Path
from statistics import median, quantiles

from demo_marketing_01_remember import read_customers


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, BUGS = "Kloc+", "Effort-", "Defects-"
OUTCOMES = (SIZE, EFFORT, BUGS)
SIZE_BANDS = (
    ("Small builds", 0, 10),
    ("Mid-sized builds", 10, 30),
    ("Large builds", 30, 100),
    ("Very large builds", 100, float("inf")),
)


def print_standouts(projects):
    print("1. Which projects delivered the most software for the least effort and bugs?")
    comparable = [
        (line, row) for line, row in projects
        if all(row[name] is not None for name in OUTCOMES)
    ]

    def tradeoff(row):
        return -row[SIZE], row[EFFORT], row[BUGS]

    def beats(other, candidate):
        return other != candidate and all(a <= b for a, b in zip(other, candidate))

    frontier = [
        (line, row) for line, row in comparable
        if not any(beats(tradeoff(other), tradeoff(row)) for _, other in comparable)
    ]
    print(f"Compared {len(comparable)} projects with all three outcomes.")
    if not frontier:
        return
    print(f"These {len(frontier)} projects offer the best trade-offs. For each one,")
    print("improving any outcome requires giving up ground on another.")
    print("CSV lines count the header as line 1. Size is in thousands of lines of code (KLOC).")
    smallest_bug_count = min(frontier, key=lambda project: project[1][BUGS])
    largest_delivery = max(frontier, key=lambda project: project[1][SIZE])
    print(f"Fewest bugs at CSV line {smallest_bug_count[0]}. "
          f"Largest delivery at CSV line {largest_delivery[0]}.")
    for line, row in sorted(frontier, key=lambda project: project[1][SIZE]):
        print(f"  CSV line {line:>2} | {row[SIZE]:>7,.1f} KLOC"
              f" | {row[EFFORT]:>8,.1f} staff-months | {row[BUGS]:>6,.0f} bugs")


def print_budget_types(projects):
    print("\n2. What project types should we budget for differently?")
    print("Match the planned code size to a band. Use the median effort as a starting")
    print("estimate and the middle half of past effort to see how much budgets varied.")
    print("Median bug counts provide a historical reference for test planning.")
    for name, low, high in SIZE_BANDS:
        group = [row for _, row in projects if row[SIZE] is not None and low <= row[SIZE] < high]
        effort = [row[EFFORT] for row in group if row[EFFORT] is not None]
        bugs = [row[BUGS] for row in group if row[BUGS] is not None]
        band = f"{low:g} to under {high:g}" if high != float("inf") else f"{low:g}+"
        print(f"  {name} ({band} KLOC) | {len(group)} projects")
        if effort:
            first, _, third = quantiles(effort, method="inclusive") if len(effort) > 1 else effort * 3
            print(f"    Median effort {median(effort):,.1f} staff-months"
                  f" (middle half {first:,.1f}–{third:,.1f}).")
        if bugs:
            print(f"    Median recorded bugs {median(bugs):,.1f}.")
    unknown = sum(row[SIZE] is None for _, row in projects)
    if unknown:
        print(f"  Unknown size | {unknown} projects outside the budget bands")


def main():
    projects = list(read_customers(DATA))
    print(f"NASA software project history | {len(projects)} projects\n")
    print_standouts(projects)
    print_budget_types(projects)


if __name__ == "__main__":
    main()
