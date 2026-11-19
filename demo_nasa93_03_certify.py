"""Check whether NASA93 records support two budgeting assumptions."""

from statistics import median

import ezr
from demo_nasa93_01_remember import DATA


def compare(table, factor, ratings, outcome, labels, unit):
    rating_at, outcome_at, size_at = map(table.names.index, (factor, outcome, "Kloc+"))
    groups = ([], [])
    for row in table.rows:
        rating, value, size = row[rating_at], row[outcome_at], row[size_at]
        if rating != "?" and value != "?":
            groups[rating not in ratings].append((value, size))

    for label, projects in zip(labels, groups):
        print(f"  {label}: {len(projects)} projects")
    for per_size in (False, True):
        samples = [
            sorted(value / size if per_size else value for value, size in projects
                   if not per_size or (size != "?" and size > 0))
            for projects in groups
        ]
        first, second = samples
        measure = f"{unit} per 1,000 lines" if per_size else f"total {unit}"
        if not first or not second:
            print(f"  Too few usable records to compare {measure}.")
            continue
        print(f"  Median {measure} in the same group order: "
              f"{median(first):,.1f} vs {median(second):,.1f}.")
        if ezr.same(first, second):
            print("  Neither check found a clear difference.")
        elif ezr.ks(first, second):
            print("  The gap met the practical-size cutoff, but the statistical test was inconclusive.")
        elif ezr.cliffs(first, second):
            print("  The statistical test detected a difference, but it fell below the practical-size cutoff.")
        else:
            print("  The difference passed both the statistical and practical-size checks.")


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    print("Do top-rated analysts need less effort? The NASA93 records give no clear evidence.")
    compare(table, "acap", {"vh"}, "Effort-",
            ("Very high analyst rating", "All other recorded analyst ratings"), "staff-months")

    print("\nDo squeezed schedules produce buggier software? The NASA93 records give no clear evidence.")
    compare(table, "sced", {"vl", "l"}, "Defects-",
            ("Compressed schedule (low or very low rating)", "All other recorded schedule ratings"),
            "defects")
    print("\nDividing by lines of code gives a size comparison. Project complexity and")
    print("other differences could also affect the results. These records alone cannot")
    print("establish what changing staffing or schedule would do to a new project.")


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
