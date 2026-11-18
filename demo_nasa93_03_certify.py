"""Compare NASA93 project outcomes at similar software sizes."""

from math import comb
from pathlib import Path
from statistics import median

import ezr


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE_RATIO_LIMIT = 1.20
ALPHA = 0.05


def match_by_size(group, comparison):
    """Pair closest sizes first, using each project at most once."""
    candidates = []
    for i, (size, _) in enumerate(group):
        for j, (other_size, _) in enumerate(comparison):
            ratio = max(size, other_size) / min(size, other_size)
            if ratio <= SIZE_RATIO_LIMIT:
                candidates.append((ratio, i, j))

    used_group, used_comparison = set(), set()
    for _, i, j in sorted(candidates):
        if i not in used_group and j not in used_comparison:
            used_group.add(i)
            used_comparison.add(j)
            yield group[i][1] - comparison[j][1]


def compare(table, factor, outcome, target, baseline, labels, unit, direction):
    factor_col, outcome_col, size_col = map(
        table.names.index, (factor, outcome, "Kloc+")
    )
    groups = {level: [] for level in target | baseline}
    for row in table.rows:
        level, value, size = row[factor_col], row[outcome_col], row[size_col]
        if level in groups and value != "?" and size != "?" and size > 0:
            groups[level].append((size, value))

    group = [project for level in sorted(target) for project in groups[level]]
    comparison = [project for level in sorted(baseline) for project in groups[level]]
    if not group or not comparison:
        print("There are too few complete projects to compare the groups.")
        return

    for label, projects in zip(labels, (group, comparison)):
        typical_size = median(size for size, _ in projects)
        typical_outcome = median(value for _, value in projects)
        print(f"  {label}: {len(projects)} projects, median size {typical_size:g} "
              f"thousand lines and median outcome {typical_outcome:g} {unit}.")

    differences = list(match_by_size(group, comparison))
    if not differences:
        print("There are no comparable-size pairs, so the question remains open.")
        return

    lower = sum(difference < 0 for difference in differences)
    higher = sum(difference > 0 for difference in differences)
    ties = len(differences) - lower - higher
    # An exact two-sided sign test conditions on the pairs with unequal outcomes.
    n = lower + higher
    p = min(1, 2 * sum(comb(n, k) for k in range(min(lower, higher) + 1)) / 2**n)
    print(f"  Among {len(differences)} similar-size pairs, the first group had "
          f"{lower} lower, {higher} higher, and {ties} tied outcomes.")
    print(f"  Median paired difference (first group minus second): "
          f"{median(differences):+g} {unit}. Exact sign test p = {p:.3f}.")

    favorable = lower if direction == "lower" else higher
    if p >= ALPHA:
        print("  The comparison is inconclusive at the 5% significance level.")
    elif favorable > n - favorable:
        print(f"  The data support {direction} {unit} for {labels[0].lower()}.")
    else:
        print(f"  The data show a statistically detectable difference in the "
              f"opposite direction from the one asked about.")


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    print("NASA93 project comparisons")
    print("Each comparison matches projects within 20% in lines of code, "
          "using each project at most once.")
    print()
    print("Do projects with top-rated analysts take less effort?")
    compare(table, "acap", "Effort-", {"vh"}, {"h", "n"},
            ("Very high analyst ratings", "High or nominal analyst ratings"),
            "staff-months", "lower")
    print()
    print("Do projects on compressed schedules have more defects?")
    compare(table, "sced", "Defects-", {"l"}, {"n"},
            ("Compressed schedules (low rating)", "Nominal schedules"),
            "defects", "higher")
    print()
    print("These are historical comparisons. Project size is accounted for "
          "through matching. Other project differences could still affect the results.")


if __name__ == "__main__":
    main()
