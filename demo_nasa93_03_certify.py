"""Compare NASA93 projects with similar code sizes at the same center."""

from math import comb, log
from pathlib import Path
from statistics import median

import ezr


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
MAX_SIZE_RATIO = 1.25


def compare(rows, column, target, reference, outcome):
    groups = [
        [
            row for row in rows
            if row[column] in ratings
            and row["centerX"] != "?"
            and row["Kloc+"] != "?" and row["Kloc+"] > 0
            and row[outcome] != "?" and row[outcome] >= 0
        ]
        for ratings in (target, reference)
    ]
    exposed, baseline = groups

    # Choose the closest size matches first. Each project can be used once.
    candidates = []
    for i, left in enumerate(exposed):
        for j, right in enumerate(baseline):
            if left["centerX"] == right["centerX"]:
                gap = abs(log(left["Kloc+"] / right["Kloc+"]))
                if gap <= log(MAX_SIZE_RATIO):
                    candidates.append((gap, i, j))

    used_left, used_right = set(), set()
    differences = []
    for _, i, j in sorted(candidates):
        if i in used_left or j in used_right:
            continue
        used_left.add(i)
        used_right.add(j)
        left, right = exposed[i], baseline[j]
        differences.append(
            left[outcome] / left["Kloc+"] - right[outcome] / right["Kloc+"]
        )
    return len(exposed), len(baseline), differences


def report(rows, question, column, target, reference, groups, outcome, unit,
           expected_sign, expected_finding, opposite_finding):
    print(question)
    n_target, n_reference, differences = compare(
        rows, column, target, reference, outcome
    )
    print(f"  Eligible projects — {groups[0]} {n_target}, {groups[1]} {n_reference}.")
    if not differences:
        print("  No comparable pairs. These records cannot answer the question.")
        return

    lower = sum(change < 0 for change in differences)
    higher = sum(change > 0 for change in differences)
    ties = len(differences) - lower - higher
    n = lower + higher
    # Exact two-sided sign test, conditional on the non-tied pairs.
    p = min(1.0, 2 * sum(comb(n, k) for k in range(min(lower, higher) + 1)) / 2**n)
    print(f"  Across {len(differences)} matched pairs, {groups[0]} had a lower rate"
          f" in {lower}, a higher rate in {higher}, and the same rate in {ties}.")
    print(f"  Median paired difference ({groups[0]} minus {groups[1]}) "
          f"was {median(differences):+.2f} {unit} per thousand lines of code.")
    print(f"  Exact two-sided sign test p = {p:.4g}.")
    if p < 0.025:
        finding = expected_finding if expected_sign * (higher - lower) > 0 else opposite_finding
        print(f"  {finding}")
    else:
        print("  These records give too little evidence to establish a consistent difference.")


def main():
    source = ezr.csv(str(DATA))
    header = next(source)
    rows = [dict(zip(header, row)) for row in source]
    print(f"NASA93 project records ({len(rows)} projects)")
    print("Each pair comes from the same center and the larger project has at most")
    print("25% more code. Each project is used at most once per question.")
    print("The evidence cutoff is p < 0.025 per question, allowing for two tests.")
    print()
    report(
        rows, "Do top-rated analysts need less effort?", "acap", {"vh"}, {"h", "n"},
        ("very high analyst rating", "high or nominal analyst rating"),
        "Effort-", "staff-months", -1,
        "Projects with top-rated analysts tended to use less effort for their size.",
        "Projects with top-rated analysts tended to use more effort for their size.",
    )
    print()
    report(
        rows, "Do compressed schedules come with more defects?", "sced", {"l"}, {"n"},
        ("compressed schedule", "nominal schedule"), "Defects-", "recorded defects", 1,
        "Projects with compressed schedules tended to have more defects for their size.",
        "Projects with compressed schedules tended to have fewer defects for their size.",
    )
    print()
    print("These historical comparisons cover projects with a close match. Other")
    print("project differences could explain the results, so they cannot establish cause.")


if __name__ == "__main__":
    main()
