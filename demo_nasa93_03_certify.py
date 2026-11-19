"""Test two proposed budgeting assumptions against historical NASA projects."""

from random import Random
from statistics import median

from demo_marketing_03_certify import TRIALS
from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT, SIZE, load_moot


def assess(projects, rating, target, reference, outcome, unit, labels, question,
           supported, reversed_result, inconclusive, rng):
    print(question)
    groups = {True: [], False: []}
    for row in projects:
        grade = row.get(rating, "").strip()
        if grade in {target, *reference} and outcome in row and row.get(SIZE, 0) > 0:
            groups[grade == target].append(row[outcome] / row[SIZE])

    selected, others = groups[True], groups[False]
    if not selected or not others:
        print("Too few usable projects to compare the two groups.")
        return

    first, second = median(selected), median(others)
    size = len(selected)
    pooled = selected + others
    observed = abs(first - second)
    as_large = 1
    for _ in range(TRIALS):
        rng.shuffle(pooled)
        gap = abs(median(pooled[:size]) - median(pooled[size:]))
        as_large += gap >= observed
    p_value = as_large / (TRIALS + 1)

    print(f"Median {unit} per 1,000 lines of code: "
          f"{first:,.2f} for {labels[0]} ({size} projects) and "
          f"{second:,.2f} for {labels[1]} ({len(others)} projects).")
    print(f"A gap this large in either direction appeared in about {p_value:.1%} "
          "of random group assignments (with a small-sample correction).")
    if p_value > 0.05 / 2:
        print(inconclusive)
    elif (first < second) == (outcome == EFFORT):
        print(supported)
    else:
        print(reversed_result)


def main():
    projects = [row for _, row in load_moot(DATA)]
    rng = Random(42)
    assess(
        projects, "acap", "vh", {"vl", "l", "n", "h"}, EFFORT, "staff-months",
        ("very-high-rated analysts", "lower-rated analysts"),
        "Do projects with top-rated analysts use less effort?",
        "Yes, the historical projects with top-rated analysts used less effort per 1,000 lines.",
        "The historical projects with top-rated analysts used more effort per 1,000 lines.",
        "There is no clear evidence that top-rated analysts saved staff-months per 1,000 lines.",
        rng,
    )
    print()
    assess(
        projects, "sced", "l", {"n"}, DEFECTS, "recorded defects",
        ("compressed schedules", "normal schedules"),
        "Do projects on compressed schedules have more bugs?",
        "Yes, compressed schedules were associated with more recorded defects per 1,000 lines.",
        "Compressed schedules were associated with fewer recorded defects per 1,000 lines.",
        "There is no clear evidence that compressed schedules had more defects per 1,000 lines.",
        rng,
    )
    print("\nWe use a 2.5% cutoff for each test to allow for the two questions.")
    print("Rates account for code volume. Other differences between projects, such as")
    print("complexity or testing practices, could explain the associations.")


if __name__ == "__main__":
    main()
