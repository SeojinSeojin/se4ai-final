"""Check analyst capability and schedule compression against NASA93 outcomes."""

from statistics import median

import ezr
from demo_nasa93_01_remember import DATA, RATINGS


def compare(table, driver, outcome, ratings, unit, direction, conclusion):
    rating_at, outcome_at, size_at = map(table.names.index, (driver, outcome, "Kloc+"))
    groups = {rating: [] for rating in ratings}
    for row in table.rows:
        rating, value, size = row[rating_at], row[outcome_at], row[size_at]
        if rating == "?" or value == "?" or size == "?" or size <= 0:
            continue
        if rating not in groups and "other" in groups:
            rating = "other"
        if rating in groups:
            groups[rating].append(value / size)

    target, reference = groups.values()
    if min(len(target), len(reference)) < 2:
        print("  Too few usable projects to compare the groups.")
        return

    for rating, values in groups.items():
        label = RATINGS.get(rating, "other ratings").capitalize()
        print(f"  {label}: {median(values):.2f} {unit} per 1,000 lines of code "
              f"(median, {len(values)} projects).")

    if ezr.same(target, reference):
        print(f"  No clear evidence of {conclusion} in these records.")
    elif direction * (median(target) - median(reference)) > 0:
        print(f"  The groups differed, with the typical project showing {conclusion}.")
    else:
        print(f"  The groups differed, but the medians did not show {conclusion}.")


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    print("Do projects with top-rated analysts need less effort?")
    print("  Comparing very-high analyst capability with all other known ratings.")
    compare(table, "acap", "Effort-", ("vh", "other"), "staff-months", -1,
            "lower effort with top-rated analysts")

    print("\nDo projects on compressed schedules have more bugs?")
    print("  Comparing low schedule ratings (compressed) with nominal ratings.")
    compare(table, "sced", "Defects-", ("l", "n"), "recorded defects", 1,
            "more defects per 1,000 lines on compressed schedules")

    print("\nThe check uses the spread of project rates as well as their typical values.")
    print("Rates account for code volume. Other project differences could affect both results.")
    print("These historical comparisons cannot establish cause and effect.")


if __name__ == "__main__":
    main()
