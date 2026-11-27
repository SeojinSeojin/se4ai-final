"""Check two budgeting claims against the NASA93dem project records."""

from random import Random
from statistics import mean

from demo_marketing_03_certify import compare
from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT, SIZE, read_moot


def check(projects, rating, selected, reference, outcome, unit, expected, rng):
    # Rates compare projects per thousand lines of code, giving each project equal weight.
    rows = [
        dict(row, per_kloc=row[outcome] / row[SIZE])
        for row in projects
        if row[rating] == selected or row[rating] in reference
        if row[outcome] is not None and row[SIZE] is not None and row[SIZE] > 0
    ]

    def in_group(row):
        return row[rating] == selected

    result = compare(rows, in_group, "per_kloc", rng)
    if result is None:
        return "Too few projects with known ratings, size and outcomes to compare."

    first, other, n_first, n_other, p = result
    raw_first = mean(row[outcome] for row in rows if in_group(row))
    raw_other = mean(row[outcome] for row in rows if not in_group(row))
    direction = "lower" if first < other else "higher" if first > other else "the same"
    if p >= 0.025:
        answer = f"No clear difference. The average rate was {direction} in the first group."
    elif direction == expected:
        answer = f"Yes, the first group had a clearly {direction} {unit} rate in these records."
    else:
        answer = f"The records point the other way. The first group had a clearly {direction} {unit} rate."
    return (
        f"{answer}\n"
        f"  Average per thousand lines of code was {first:,.2f} vs {other:,.2f} {unit} "
        f"({n_first} vs {n_other} projects, permutation p = {p:.4f}).\n"
        f"  Average per project was {raw_first:,.1f} vs {raw_other:,.1f} {unit}."
    )


def main():
    projects = list(read_moot(DATA))
    rng = Random(42)
    print("Did projects with the top-rated analysts need less effort?")
    print("Comparing very-high analyst capability with high or nominal capability.")
    print(check(projects, "acap", "vh", {"h", "n"}, EFFORT, "staff-months", "lower", rng))

    print("\nDid projects with squeezed schedules have more bugs?")
    print("Comparing compressed (low schedule rating) with nominal schedules.")
    print(check(projects, "sced", "l", {"n"}, DEFECTS, "expected defects", "higher", rng))
    print("The dataset contains expert estimates of defects, so it cannot establish "
          "whether compressed schedules shipped with more bugs.")

    print("\nEach check uses a two-sided shuffle test on the rates, with a 0.025 cutoff "
          "to account for the two questions.")
    print("The rates put projects on a common per-line scale. "
          "Other project differences could explain the gaps.")


if __name__ == "__main__":
    main()
