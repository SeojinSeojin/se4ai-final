"""Review software proposals against their staffing and QA limits."""

import argparse
import math

import numpy as np

from demo_marketing_01_remember import load_customers
from demo_nasa93_02_guess import estimate

TARGETS = ("Effort", "Defects")
MAX_CHANGE = 0.10
MIN_CHECKS = 3


def forecast(history, size):
    return [estimate(history, target, size) for target in TARGETS]


def review(history, size, staff_limit, defect_limit):
    label = f"{size:g} thousand lines, {staff_limit:g} staff-months available, {defect_limit:g} defects QA can handle"
    if not history["Kloc"].min() <= size <= history["Kloc"].max():
        print(f"  Question — {label}. Size is outside the historical range.")
        return

    results = forecast(history, size)
    limits = (staff_limit, defect_limit)
    if any(value - miss > limit for (value, miss), limit in zip(results, limits)):
        advice = "Reject"
    elif all(value + miss <= limit for (value, miss), limit in zip(results, limits)):
        advice = "Approve"
    else:
        advice = "Question"

    (effort, effort_miss), (defects, defect_miss) = results
    print(f"  {advice} — {label}.")
    print(f"    Estimate {effort:,} staff-months and {defects:,} defects. "
          f"Typical misses were {effort_miss:,.0f} staff-months and {defect_miss:,.0f} defects.")
    return advice


def report_stability(history, panel):
    previous = None
    streak = []
    counts = [*range(20, len(history), 10), len(history)]
    print("\nHOW MUCH HISTORY IS ENOUGH?")
    print(f"We added completed projects in shuffled order and checked the same "
          f"{len(panel)} reserved project sizes at every step.")
    print(f"We call estimates steady when every staffing and defect estimate moves at most "
          f"{MAX_CHANGE:.0%} for {MIN_CHECKS} or more consecutive updates through the end.")
    for count in counts:
        predictions = np.array([
            [value for value, _ in forecast(history.iloc[:count], size)] for size in panel
        ])
        if previous is not None:
            change = np.abs(predictions - previous) / np.maximum(previous, 1)
            effort, defects = change.max(axis=0)
            print(f"  {count} completed projects — largest changes were "
                  f"{effort:.0%} for staffing and {defects:.0%} for defects.")
            if change.max() <= MAX_CHANGE:
                streak.append(count)
            else:
                streak.clear()
        previous = predictions

    if len(streak) >= MIN_CHECKS:
        print(f"Estimates settled at {streak[0]} completed projects in this replay.")
    else:
        print(f"Estimates had yet to settle after {len(history)} completed projects in this replay.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal", nargs=3, type=float, action="append",
                        metavar=("KLOC", "STAFF_MONTHS", "DEFECT_CAPACITY"),
                        help="review a proposal using planned size, staffing budget and QA capacity")
    args = parser.parse_args()
    if args.proposal and any(
        not math.isfinite(value) or value < 0
        for proposal in args.proposal for value in proposal
    ):
        parser.error("proposal values must be finite and nonnegative")

    projects = load_customers("nasa93dem.csv").dropna(subset=["Kloc", *TARGETS])
    print("SHOULD I APPROVE THIS PROPOSAL?")
    print("Approve if both estimates fit even after adding a typical miss. "
          "Reject if either exceeds its limit even after subtracting a typical miss. "
          "Question the rest.")
    print("A typical miss is the median error on past projects held out during testing. "
          "Larger misses are possible.")
    if args.proposal is None:
        print("Example proposals with illustrative staffing budgets and QA capacities.")
    for proposal in args.proposal or [(25, 500, 5000), (25, 150, 800), (100, 10, 50)]:
        review(projects, *proposal)

    shuffled = projects.sample(frac=1, random_state=42)
    panel_size = len(shuffled) // 5
    panel, history = shuffled.iloc[:panel_size], shuffled.iloc[panel_size:]
    report_stability(history, panel["Kloc"])


if __name__ == "__main__":
    main()
