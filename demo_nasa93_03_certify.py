"""Compare analyst capability and schedule ratings in NASA93-dem."""

from collections import defaultdict
from math import exp, log
from pathlib import Path
from random import Random
from statistics import mean, median

import ezr


DRAWS = 19_999


def compare(projects, driver, exposed, reference, outcome, labels, units):
    centers = defaultdict(lambda: ([], []))
    totals = ([], [])
    for project in projects:
        rating = project[driver]
        size, value, center = (project[key] for key in ("Kloc+", outcome, "centerX"))
        if rating not in exposed | reference or "?" in (size, value, center):
            continue
        group = int(rating in reference)
        totals[group].append(value)
        centers[center][group].append(log(value / size))

    for label, values in zip(labels, totals):
        print(f"  {label} (n={len(values)}), median {median(values):,.1f} {units} per project.")

    # Give each center weight proportional to its overlap between the two groups.
    blocks = []
    observed = 0.0
    weight = 0.0
    for first, second in centers.values():
        if not first or not second:
            continue
        count = len(first)
        pooled = first + second
        baseline = mean(pooled)
        blocks.append((pooled, count, count * baseline))
        observed += sum(first) - count * baseline
        weight += count * len(second) / len(pooled)

    if not blocks:
        print("  No center has projects in both groups.")
        return
    rng = Random(93)
    extreme = 0
    for _ in range(DRAWS):
        shuffled = sum(
            sum(rng.sample(pooled, count)) - baseline
            for pooled, count, baseline in blocks
        )
        extreme += abs(shuffled) >= abs(observed) - 1e-12

    ratio = exp(observed / weight)
    p = (extreme + 1) / (DRAWS + 1)
    direction = "higher" if ratio >= 1 else "lower"
    count = sum(len(pooled) for pooled, _, _ in blocks)
    print(f"  Across {count} projects in {len(blocks)} centers with both groups, "
          f"the estimated rate per 1,000 lines was {abs(ratio - 1):.0%} {direction} "
          f"for {labels[0].lower()} (two-sided p={p:.3f}).")
    return ratio, p


def main():
    source = Path(__file__).with_name("data") / "nasa93dem.csv"
    rows = ezr.csv(str(source))
    header = next(rows)
    projects = [dict(zip(header, row)) for row in rows]
    print(f"NASA93-dem | {len(projects)} historical NASA software projects")
    print("The comparisons use rates per 1,000 lines of code and shuffle ratings "
          "within each center to check how much differences can vary by chance.")

    print("\nDo top-rated analysts need less effort?")
    effort = compare(projects, "acap", {"vh"}, {"h", "n"}, "Effort-",
                     ("Very high-rated analysts", "High or nominal-rated analysts"),
                     "staff-months")
    if effort and effort[1] < 0.05:
        print("  The within-center data show evidence of "
              f"{'lower' if effort[0] < 1 else 'higher'} effort per 1,000 lines. "
              "The comparison cannot establish what changing the staffing would do.")
    else:
        print("  These projects give no clear evidence that top-rated analysts "
              "save staff-months after accounting for code size and center.")

    print("\nDoes squeezing the schedule produce buggier software?")
    defects = compare(projects, "sced", {"l"}, {"n"}, "Defects-",
                      ("Compressed schedules", "Nominal schedules"),
                      "expected defects")
    if defects and defects[1] < 0.05:
        print("  Compressed schedules show evidence of "
              f"{'higher' if defects[0] > 1 else 'lower'} expected defect rates.")
    else:
        print("  The comparison gives no clear evidence of a difference "
              "in expected defect rates.")
    print("  JPL experts supplied expected defect counts. Whether schedule "
          "compression increases bugs in shipped software remains unanswered.")
    print("  Dataset documentation: https://openscience.us/repo/effort/cocomo/nasa93.html")


if __name__ == "__main__":
    main()
