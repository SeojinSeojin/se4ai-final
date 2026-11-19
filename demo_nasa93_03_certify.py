"""Check historical associations with effort and defects per unit of code."""

from demo_marketing_03_certify import compare
from demo_nasa93_01_remember import BUGS, DATA, EFFORT, SIZE, read_customers


def report(rows, rating, groups, outcome, unit, expected, claim):
    first, second = groups

    def segment(row):
        value = row[rating]
        if value in first[0]:
            return True
        if value in second[0]:
            return False
        return None

    def per_kloc(row):
        size, value = row[SIZE], row[outcome]
        if size is not None and size > 0 and value is not None:
            return value / size
        return None

    result = compare(rows, segment, per_kloc)
    if result is None:
        print("Too few usable projects to compare these groups.")
        return

    a, b, n_a, n_b, p = result
    print(f"Average {unit} per 1,000 lines of code")
    print(f"  {first[1]} ({n_a} projects) averaged {a:,.1f}.")
    print(f"  {second[1]} ({n_b} projects) averaged {b:,.1f}.")
    print(f"Two-sided shuffle test (p = {p:.3f}).")
    if p > 0.05:
        print(f"No clear evidence that {claim}. The gap could be due to chance.")
    elif (a - b) * expected > 0:
        print(f"The records support the claim that {claim}.")
    else:
        print(f"The records show a clear difference in the opposite direction.")


def main():
    rows = [row for _, row in read_customers(DATA)]

    print("1. Do projects with top-rated analysts need less effort?")
    report(
        rows, "acap",
        ((("vh",), "Very high analyst capability"),
         (("vl", "l", "n", "h"), "Lower analyst capability ratings")),
        EFFORT, "staff-months", -1, "projects with top-rated analysts need less effort per 1,000 lines",
    )

    print("\n2. Does squeezing the schedule lead to buggier software?")
    report(
        rows, "sced",
        ((("vl", "l"), "Compressed schedule"),
         (("n",), "Normal schedule")),
        BUGS, "recorded defects", 1, "compressed schedules have more defects per 1,000 lines",
    )

    print("\nEach test compares the observed gap with gaps from randomly shuffling group labels.")
    print("We use a 5% threshold for each question. Rates account for code volume,")
    print("and other project differences may still affect the results.")
    print("These historical comparisons measure associations. They cannot establish cause and effect.")


if __name__ == "__main__":
    main()
