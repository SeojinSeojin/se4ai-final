"""Check whether analyst capability and schedule compression predict better outcomes."""

from demo_marketing_03_certify import compare
from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT, SIZE, load_customers


def show_comparison(projects, rating, level, outcome, unit, groups):
    rows = [
        {"group": project[rating] == level, "value": project[outcome], "size": project[SIZE]}
        for project in projects
        if project[rating] is not None and project[outcome] is not None
    ]
    for per_size in (False, True):
        sample = (
            [{"group": row["group"], "value": row["value"] / row["size"]}
             for row in rows if row["size"] is not None and row["size"] > 0]
            if per_size else rows
        )
        label = f"{unit} per thousand lines of code" if per_size else unit
        if any(sum(row["group"] == group for row in sample) < 2 for group in (True, False)):
            print(f"  Too few projects to estimate a gap in {label}.")
            continue
        first, second, n_first, n_second, lower, upper = compare(sample, "group", 1, "value")
        print(f"  Average {label}:")
        print(f"    {first:,.2f} for {groups[0]} ({n_first} projects)")
        print(f"    {second:,.2f} for {groups[1]} ({n_second} projects)")
        print(f"    Estimated gap (first minus second): {lower:+,.2f} to {upper:+,.2f}.")
        if lower <= 0 <= upper:
            print("    This range includes zero, so the difference is inconclusive.")


def main():
    projects = load_customers(DATA)
    print("Do projects with top-rated analysts need less effort?")
    print("They used fewer staff-months on average, but the evidence for savings is inconclusive.")
    show_comparison(projects, "acap", "vh", EFFORT, "staff-months",
                    ("very-high analyst capability", "lower analyst ratings"))

    print("\nDoes squeezing the schedule produce buggier software?")
    print("The compressed projects averaged fewer recorded bugs, but the evidence is")
    print("inconclusive. These records leave room for an increase or a decrease in bugs.")
    show_comparison(projects, "sced", "l", DEFECTS, "recorded bugs",
                    ("compressed schedules (low rating)", "nominal schedules"))

    print("\nThe gap ranges are approximate 95% confidence intervals. Per-thousand-line")
    print("figures compare average project rates to account for delivered size in part.")
    print("These historical comparisons cannot isolate the effect of changing staffing")
    print("or schedules from other differences between projects.")


if __name__ == "__main__":
    main()
