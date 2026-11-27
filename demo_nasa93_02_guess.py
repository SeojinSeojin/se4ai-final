"""Estimate effort and defects for a proposed NASA software project."""

from math import log1p
from statistics import median

from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT, SIZE, load_customers


def nearest_projects(history, proposed_size, outcome):
    """Use the five closest projects by size with the requested outcome recorded."""
    eligible = [row for row in history if row[SIZE] is not None and row[outcome] is not None]
    proposed_log_size = log1p(proposed_size)
    return sorted(eligible, key=lambda row: abs(log1p(row[SIZE]) - proposed_log_size))[:5]


def estimate(history, proposed_size, outcome):
    return [row[outcome] for row in nearest_projects(history, proposed_size, outcome)]


def main():
    projects = list(load_customers(DATA))
    example = next(((line, row) for line, row in projects if row[SIZE] is not None), None)
    if example is None:
        print("No project sizes are available to estimate staff-months or defects.")
        return

    example_line, example_row = example
    proposed_size = example_row[SIZE]
    history = [row for line, row in projects if line != example_line]
    print(f"Assumed proposal size is {proposed_size:,.1f} thousand lines of code, "
          f"taken from the example on CSV line {example_line}.")
    print("Each estimate uses the median from up to five other projects closest in size.")

    for outcome, action, unit, digits in (
        (EFFORT, "Budget about", "staff-months", 1),
        (DEFECTS, "QA should plan for about", "defects", 0),
    ):
        values = estimate(history, proposed_size, outcome)
        if values:
            print(f"{action} {median(values):,.{digits}f} {unit}. "
                  f"The {len(values)} comparable projects recorded "
                  f"{min(values):,.{digits}f}–{max(values):,.{digits}f} {unit}.")
        else:
            print(f"There are no comparable records to estimate {unit}.")


if __name__ == "__main__":
    main()
