"""Choose NASA software setups from a limited review of historical outcomes."""

from collections import defaultdict
from random import Random
from statistics import median

from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT, SIZE, load_customers
from demo_nasa93_05_blame import RATINGS

FILES_PER_SETUP = 5
SETUP_FIELDS = ("team", "pmat")


def compare(groups):
    """Summarize paired effort and defect rates for each observed setup."""
    options = []
    for setup, records in groups.items():
        complete = [row for _, row in records if row[SIZE] and row[SIZE] > 0
                    and None not in (row[EFFORT], row[DEFECTS])]
        if complete:
            effort = median(row[EFFORT] / row[SIZE] for row in complete)
            defects = median(row[DEFECTS] / row[SIZE] for row in complete)
            options.append((setup, effort, defects, len(complete)))
    return options


def describe(option):
    (team, process), effort, defects, count = option
    evidence = "one project" if count == 1 else f"{count} projects"
    return (f"{RATINGS[team].capitalize()} team cohesion and {RATINGS[process]} process "
            f"maturity — {effort:.2f} staff-months and {defects:.2f} recorded defects "
            f"per 1,000 lines (median rates from {evidence}).")


def main():
    groups = defaultdict(list)
    flight = defaultdict(list)
    records = list(load_customers(DATA))
    for line, row in records:
        setup = tuple((row[field] or "").strip() for field in SETUP_FIELDS)
        if all(rating in RATINGS for rating in setup):
            groups[setup].append((line, row))
            if (row["rely"] or "").strip() == "vh":
                flight[setup].append((line, row))

    rng = Random(93)
    sample = {setup: rng.sample(rows, min(FILES_PER_SETUP, len(rows)))
              for setup, rows in groups.items()}
    sample_lines = {line for rows in sample.values() for line, _ in rows}
    print("Which team and process setup gives the best overall results?")
    print(f"Reviewed outcomes for {len(sample_lines)} of {len(records)} projects, "
          f"randomly selecting up to {FILES_PER_SETUP} per setup before comparing outcomes.")
    options = compare(sample)
    if options:
        effort_ref = median(option[1] for option in options) or 1
        defect_ref = median(option[2] for option in options) or 1
        print("Compared work of different sizes using rates per 1,000 lines. "
              "The score gives effort and defects equal weight relative to the "
              "median setup rates. Lower is better.")
        ranked = sorted(options, key=lambda option: option[1] / effort_ref + option[2] / defect_ref)
        for label, option in zip(("Recommended", "Alternative", "Alternative"), ranked):
            print(f"  {label} — {describe(option)}")
        if len({option[0][0] for option in options}) == 1:
            print("The reviewed setups all have the same team cohesion rating.")
    else:
        print("No sampled setup has usable size, effort and defect records.")

    print("\nWhich setup should we use for a failure-critical flight project?")
    flight_lines = {line for rows in flight.values() for line, _ in rows}
    print(f"Used {len(flight_lines)} projects rated very high for required software "
          f"reliability as flight analogues, including {len(flight_lines - sample_lines)} "
          "additional files. NASA93 has no flight label or approved budgets.")
    options = compare(flight)
    if not options:
        print("There are no usable outcomes for these high-reliability projects.")
        return
    cap = median(row[EFFORT] / row[SIZE] for rows in flight.values() for _, row in rows
                 if row[SIZE] and row[SIZE] > 0 and row[EFFORT] is not None)
    print(f"Use {cap:.2f} staff-months per 1,000 lines as a provisional budget ceiling, "
          "the median historical effort rate for these projects. "
          "Multiply by the planned size in thousands of lines to get staff-months.")
    eligible = sorted((option for option in options if option[1] <= cap),
                      key=lambda option: (option[2], option[1]))
    print("Lowest median defect rate within that ceiling")
    print(f"  {describe(eligible[0])}" if eligible else "  No setup met the ceiling.")
    for option in options:
        if eligible and option == eligible[0]:
            continue
        label = "Within ceiling" if option[1] <= cap else "Over ceiling"
        print(f"  {label} — {describe(option)}")
    if eligible and eligible[0][3] == 1:
        print("The leading setup has only one comparable project. "
              "Its result is too thin to support a flight budget sign-off on its own.")
    print("Treat the historical rates as planning estimates. Flight failure risk "
          "and the effect of changing process maturity remain unknown.")


if __name__ == "__main__":
    main()
