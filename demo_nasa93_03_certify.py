"""Compare analyst capability and schedule pressure in the NASA93 projects."""

from math import exp, log
from pathlib import Path
from random import Random
from statistics import median

import ezr


def compare(table, rating, focal, baseline, outcome, unit, question, groups, answer):
    columns = {name: i for i, name in enumerate(table.names)}
    rating_col, outcome_col, size_col = (
        columns[name] for name in (rating, outcome, "Kloc+")
    )
    totals = {focal: [], baseline: []}
    rates = {focal: [], baseline: []}
    for row in table.rows:
        level, total, size = row[rating_col], row[outcome_col], row[size_col]
        if level in rates and total != "?" and size != "?" and size > 0:
            totals[level].append(total)
            rates[level].append(total / size)

    print(f"\n{question}")
    for level, label in zip((focal, baseline), groups):
        print(f"  {label} ({len(rates[level])} projects) had a median of "
              f"{median(totals[level]):,.1f} {unit} total and "
              f"{median(rates[level]):,.2f} {unit} per 1,000 lines of code.")

    # Test the ratio of medians on the log scale so the two directions
    # are treated symmetrically. Keep the observed group sizes fixed.
    first, second = rates[focal], rates[baseline]
    observed = log(median(first) / median(second))
    pooled = first + second
    split = len(first)
    rng = Random(93)
    trials = 19_999
    extreme = 0
    for _ in range(trials):
        rng.shuffle(pooled)
        shuffled = log(median(pooled[:split]) / median(pooled[split:]))
        extreme += abs(shuffled) >= abs(observed) - 1e-12
    p_value = (extreme + 1) / (trials + 1)

    change = 100 * abs(exp(observed) - 1)
    direction = "lower" if observed < 0 else "higher"
    print(f"  The first group's median rate was {change:.1f}% {direction} "
          f"(two-sided shuffle-test p = {p_value:.4f}).")
    print(f"  {answer(observed, p_value)}")


def analyst_answer(difference, p_value):
    if p_value >= 0.025:
        return "The data do not establish that top-rated analysts use less effort per line."
    if difference < 0:
        return "Top-rated analysts were associated with less effort per line in these projects."
    return "Top-rated analysts were associated with more effort per line in these projects."


def schedule_answer(difference, p_value):
    if p_value >= 0.025:
        return "The data do not establish that compressed schedules have more defects per line."
    if difference > 0:
        return "Compressed schedules were associated with more defects per line in these projects."
    return "Compressed schedules were associated with fewer defects per line in these projects."


def main():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    table = ezr.Tbl(ezr.csv(str(path)))
    print(f"NASA93 effort and defect comparisons ({len(table.rows)} projects)")
    compare(table, "acap", "vh", "n", "Effort-", "staff-months",
            "Do top-rated analysts need less effort than nominal-rated analysts?",
            ("Very high analyst rating", "Nominal analyst rating"), analyst_answer)
    compare(table, "sced", "l", "n", "Defects-", "defects",
            "Do compressed schedules have more defects than nominal schedules?",
            ("Compressed schedule", "Nominal schedule"), schedule_answer)
    print("\nEach test shuffles group labels to estimate how often random grouping "
          "would give a difference at least this large. The threshold is 0.025 "
          "per test to keep the combined false-positive rate at 5%.")
    print("Rates account for code size by dividing by lines of code. Other project "
          "differences may explain the results, so these comparisons cannot establish cause.")


if __name__ == "__main__":
    main()
