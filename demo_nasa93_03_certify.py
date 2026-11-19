"""Compare NASA93 projects of similar size at the same center."""

from math import comb, log
from pathlib import Path
from statistics import median

import ezr


def compare(header, rows, rating, target, baseline, outcome, description, unit,
            expected):
    center, size, group, result = [
        header.index(name) for name in ("centerX", "Kloc+", rating, outcome)
    ]
    target_rows, baseline_rows = [], []
    for index, row in enumerate(rows):
        if any(row[i] == "?" for i in (center, size, result)) or row[size] <= 0:
            continue
        if row[group] == target:
            target_rows.append((index, row))
        elif row[group] in baseline:
            baseline_rows.append((index, row))

    # Match without replacement, taking the closest sizes first.
    candidates = []
    for left_id, left in target_rows:
        for right_id, right in baseline_rows:
            if left[center] != right[center]:
                continue
            gap = abs(log(left[size] / right[size]))
            if gap <= log(1.5):
                candidates.append((gap, left_id, right_id))

    used = set()
    differences = []
    for _, left_id, right_id in sorted(candidates):
        if left_id in used or right_id in used:
            continue
        used.update((left_id, right_id))
        differences.append(rows[left_id][result] - rows[right_id][result])

    print(description)
    print(f"  Matched {len(differences)} pairs from {len(target_rows)} "
          f"projects in the first group and {len(baseline_rows)} in the comparison group.")
    if not differences:
        print("  There are too few comparable projects to answer.")
        return

    lower = sum(diff < 0 for diff in differences)
    higher = sum(diff > 0 for diff in differences)
    untied = lower + higher
    p = min(1.0, 2 * sum(comb(untied, k) for k in range(min(lower, higher) + 1))
            / 2**untied)
    change = median(differences)
    print(f"  The first group had lower outcomes in {lower} pairs, higher in "
          f"{higher}, and equal in {len(differences) - untied}.")
    print(f"  Median paired difference: {change:+,.1f} {unit} "
          f"(first group minus comparison group).")
    print(f"  Two-sided sign test p = {p:.3f}.")
    if p <= 0.025:
        direction = "lower" if lower > higher else "higher"
        conclusion = ("The comparison supports" if direction == expected
                      else "The comparison points the other way, toward")
        print(f"  {conclusion} {direction} {unit} for the first group.")
    else:
        print(f"  The matched projects give too little evidence to conclude that the first group had {expected} {unit}.")


def main():
    source = ezr.csv(str(Path(__file__).resolve().parent / "data" / "nasa93dem.csv"))
    header = next(source)
    rows = list(source)
    print("NASA93 project comparisons")
    print("Pairs come from the same center and the larger codebase is at most "
          "1.5 times the smaller one.")
    print("Each test uses a 2.5% cutoff to account for the two questions.\n")
    compare(header, rows, "acap", "vh", ("h", "n"), "Effort-",
            "Do very-high-rated analysts use less effort than high- or nominal-rated analysts?",
            "staff-months", "lower")
    print()
    compare(header, rows, "sced", "l", ("n",), "Defects-",
            "Do projects with compressed schedules have more defects than nominal-schedule projects?",
            "defects", "higher")
    print("\nThese historical comparisons account for center and approximate code "
          "size. Other project differences can still affect the results.")


if __name__ == "__main__":
    main()
