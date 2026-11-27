"""Screen NASA project records and compare effort against similar projects."""

import csv
from math import exp, isfinite, log
from statistics import median, quantiles

from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT, SIZE, load_customers
from demo_nasa93_06_justify import RATINGS, closest, rating


def positive(value):
    return value is not None and isfinite(value) and value > 0


def effort_rate_limits(projects):
    rates = [
        log(project[EFFORT]) - log(project[SIZE])
        for project in projects
        if positive(project[SIZE]) and positive(project[EFFORT])
    ]
    if len(rates) < 2:
        return 0, float("inf")
    lower, _, upper = quantiles(rates, method="inclusive")
    margin = 3 * (upper - lower)
    return exp(lower - margin), exp(upper + margin)


def review(project, low_rate, high_rate):
    size, effort, defects = (project[field] for field in (SIZE, EFFORT, DEFECTS))
    reasons = []
    for label, value, must_be_positive in (
        ("thousand lines of code", size, True),
        ("staff-months", effort, True),
        ("recorded bugs", defects, False),
    ):
        if value is not None and (not isfinite(value) or value < 0 or (must_be_positive and value == 0)):
            reasons.append(f"invalid value ({value:g} {label})")
    if not reasons and size is not None and effort is not None:
        rate = effort / size
        if not low_rate <= rate <= high_rate:
            reasons.append(f"{effort:,.1f} staff-months for {size:,.2f} thousand lines "
                           f"({rate:,.2f} staff-months per thousand lines)")
    return reasons


def main():
    projects = load_customers(DATA)
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        labels = {id(project): f'Project {row["idX"]} (data row {number})'
                  for number, (project, row) in enumerate(
                      zip(projects, csv.DictReader(source)), 1
                  )}

    low, high = effort_rate_limits(projects)
    print("Data row 1 is the first project after the CSV header.")
    print("\n1. Records to check for possible data-entry errors")
    print(f"Check invalid values and effort outside {low:,.2f} to {high:,.2f} "
          "staff-months per thousand lines of code.")
    print("The effort range extends the middle half of historical rates by three "
          "times its width on each side, measured on a logarithmic scale.")
    eligible = []
    flagged = 0
    for project in projects:
        reasons = review(project, low, high)
        if reasons:
            flagged += 1
            print(f"  {labels[id(project)]} — " + ", ".join(reasons))
        elif project[SIZE] is not None and project[EFFORT] is not None:
            eligible.append(project)
    print(f"{flagged} of {len(projects)} projects flagged. Check the original records "
          "to confirm whether the figures are correct.")

    print("\n2. Which projects used much more or less effort than similar projects?")
    print("Compare recorded staff-months with the median for five other projects "
          "matched on relative code size and available ratings for complexity, reliability, "
          "analyst and programmer capability, and schedule.")
    print("The comparison uses records with known size and effort that passed the screen. "
          "Results are ranked by the size of the proportional gap.")
    results = []
    if len(eligible) >= 6:
        scaled = [{**project, SIZE: log(project[SIZE])} for project in eligible]
        for index, project in enumerate(eligible):
            history = scaled[:index] + scaled[index + 1:]
            fields = tuple(field for field in RATINGS if rating(project, field) is not None)
            peers = closest(history, scaled[index], fields)
            typical = median(peer[EFFORT] for peer in peers)
            results.append((project[EFFORT] / typical, project, typical))
    print(f"Compared {len(results)} of {len(projects)} projects.")
    for heading, matches in (
        ("At least twice the peer median", (item for item in results if item[0] >= 2)),
        ("At most half the peer median", (item for item in results if item[0] <= 0.5)),
    ):
        print(f"\n{heading}")
        ranked = sorted(matches, key=lambda item: max(item[0], 1 / item[0]), reverse=True)
        if not ranked:
            print("  No projects met this cutoff.")
        for ratio, project, typical in ranked:
            print(f"  {labels[id(project)]} — {project[EFFORT]:,.1f} vs. "
                  f"{typical:,.1f} staff-months for peers ({ratio:.0%} of the peer median).")


if __name__ == "__main__":
    main()
