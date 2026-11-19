"""Compare historical effort and defect rates by analyst and schedule rating."""

from random import Random
from statistics import median, quantiles

from demo_nasa93_01_remember import DEFECTS, EFFORT, SIZE, read_projects


def compare(projects, field, first_ratings, other_ratings, outcome, unit):
    first, other = (
        [p[outcome] / p[SIZE] for p in projects
         if p[field] in ratings and p[outcome] is not None
         and p[SIZE] is not None and p[SIZE] > 0]
        for ratings in (first_ratings, other_ratings)
    )
    if min(len(first), len(other)) < 2:
        print("Too few usable records to estimate the difference.")
        return None

    print(f"Median {unit} per 1,000 lines: "
          f"{median(first):,.1f} ({len(first)} projects) vs "
          f"{median(other):,.1f} ({len(other)} projects).")
    rng = Random(93)
    differences = [
        median(rng.choices(first, k=len(first))) -
        median(rng.choices(other, k=len(other)))
        for _ in range(10_000)
    ]
    bounds = quantiles(differences, n=100, method="inclusive")
    low, high = bounds[1], bounds[97]
    print(f"Estimated difference: {median(first) - median(other):+,.1f} "
          f"{unit} per 1,000 lines (95% interval {low:+,.1f} to {high:+,.1f}).")
    return low, high


def main():
    projects = list(read_projects())
    print("Do projects with top-rated analysts need less effort?")
    print("Very high analyst capability vs high or nominal.")
    effort = compare(projects, "acap", {"vh"}, {"h", "n"}, EFFORT, "staff-months")
    if effort is not None:
        if effort[1] < 0:
            print("Projects with top-rated analysts used less effort per 1,000 lines.")
        elif effort[0] > 0:
            print("Projects with top-rated analysts used more effort per 1,000 lines.")
        else:
            print("The data do not clearly show an effort advantage for top-rated analysts.")

    print("\nDo squeezed schedules produce buggier software?")
    print("Compressed schedules (low schedule rating) vs nominal schedules.")
    defects = compare(projects, "sced", {"l"}, {"n"}, DEFECTS, "recorded defects")
    if defects is not None:
        if defects[0] > 0:
            print("Projects on compressed schedules had more recorded defects per 1,000 lines.")
        elif defects[1] < 0:
            print("Projects on compressed schedules had fewer recorded defects per 1,000 lines.")
        else:
            print("The data do not clearly show more defects on compressed schedules.")

    print("\nThe intervals come from resampling projects within each group.")
    print("These historical comparisons account for size using rates. Project complexity")
    print("and other differences could help explain the results.")


if __name__ == "__main__":
    main()
