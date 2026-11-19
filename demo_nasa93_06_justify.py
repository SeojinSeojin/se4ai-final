"""Explain an example NASA proposal decision using recorded project outcomes."""

from statistics import median

from demo_marketing_02_guess import nearest_customers
from demo_nasa93_04_flow import (
    BUGS, DATA, EFFORT, LIMITS_PER_KLOC, SIZE, classify, forecast, read_customers,
)


def main():
    size = 25  # Planned thousands of lines of code, as in the earlier estimate.
    records = [
        (line, row) for line, row in read_customers(DATA)
        if row[SIZE] is not None and row[SIZE] > 0
        and row[EFFORT] is not None and row[BUGS] is not None
    ]
    if not records:
        print("No past projects have recorded size, effort and defects for this review.")
        return

    history = [row for _, row in records]
    line_numbers = {id(row): line for line, row in records}
    matches = nearest_customers(history, {SIZE: size}, (SIZE,), EFFORT)
    estimates = forecast(history, size)
    effort, defects = estimates
    effort_limit, defect_limit = (rate * size for rate in LIMITS_PER_KLOC)
    over_budget = sum(row[EFFORT] > effort_limit for row in matches)
    typical_effort = median(row[EFFORT] for row in matches)
    highest_effort = max(row[EFFORT] for row in matches)

    print(f"Example budget review for a proposal of {size:,},000 lines of code")
    print("\n1. Why do we expect this project to be expensive?")
    print(f"We estimate {effort:,.1f} staff-months, compared with an example budget "
          f"limit of {effort_limit:,.0f}.")
    print(f"The estimate averages the actual effort of the {len(matches)} completed "
          "projects closest in code size.")
    print(f"The middle project took {typical_effort:,.1f} staff-months. "
          f"{over_budget} of {len(matches)} exceeded this proposal's budget, and effort "
          f"went as high as {highest_effort:,.1f} staff-months.")
    if effort > typical_effort:
        print("The high-effort projects pull the average above what the middle project took.")
    print("The estimate reflects that history. The reasons those projects took more effort "
          "are unknown.")

    print("\n2. Should we approve the proposal, and how did the closest projects turn out?")
    print(f"Recommendation for this example: {classify(size, estimates)}. "
          f"The forecast is {effort:,.1f} staff-months and {defects:,.1f} recorded defects, "
          f"against limits of {effort_limit:,.0f} staff-months and {defect_limit:,.0f} defects.")
    print("The example review rule calls for rejection when both forecasts exceed their limits.")
    print(f"Closest {len(matches[:5])} projects by code size, with their actual results "
          "(CSV header is line 1)")
    for row in matches[:5]:
        print(f"  Line {line_numbers[id(row)]} | {row[SIZE] * 1000:,.0f} lines of code "
              f"| {row[EFFORT]:,.1f} staff-months | {row[BUGS]:,.0f} recorded defects")


if __name__ == "__main__":
    main()
