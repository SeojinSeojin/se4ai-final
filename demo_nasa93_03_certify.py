"""Compare two NASA93 project groups using size-stratified permutation tests."""

import csv
import math
import random
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SHUFFLES = 20_000
# Two planned comparisons share a 5% false-positive allowance.
THRESHOLD = 0.05 / 2


def read_projects():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source, skipinitialspace=True):
            project = {}
            for name, raw in row.items():
                if name.endswith("X"):
                    continue
                value = raw.strip()
                if value in {"?", ""}:
                    project[name] = None
                else:
                    project[name] = float(value) if name[0].isupper() else value
            yield project


def compare(projects, driver, target, reference, outcome):
    """Estimate a pooled within-band difference in outcome per thousand lines."""
    eligible = []
    for project in projects:
        rating, size, total = project[driver], project["Kloc+"], project[outcome]
        if rating in (target, *reference) and size and size > 0 and total is not None:
            eligible.append((size, total / size, rating == target))

    # Set the quartile cutoffs using size alone and keep equal sizes together.
    sizes = sorted(size for size, _, _ in eligible)
    bands = [[] for _ in range(4)]
    cutoffs = [sizes[len(sizes) * q // 4] for q in (1, 2, 3)] if sizes else []
    for size, rate, is_target in eligible:
        bands[sum(size > cutoff for cutoff in cutoffs)].append((rate, is_target))

    strata = []
    for band in bands:
        target_rates = [rate for rate, is_target in band if is_target]
        reference_rates = [rate for rate, is_target in band if not is_target]
        if target_rates and reference_rates:
            rates = target_rates + reference_rates
            strata.append((rates, len(target_rates), sum(rates)))

    if not strata:
        return None

    # This is a weighted mean of the within-band differences, with weights
    # proportional to n_target * n_reference / n_band.
    target_count = sum(count for _, count, _ in strata)
    reference_count = sum(len(rates) - count for rates, count, _ in strata)
    weight = sum(count * (len(rates) - count) / len(rates)
                 for rates, count, _ in strata)
    observed = sum(sum(rates[:count]) - count * total / len(rates)
                   for rates, count, total in strata)
    rng = random.Random(93)
    extreme = 0
    for _ in range(SHUFFLES):
        shuffled = sum(sum(rng.sample(rates, count)) - count * total / len(rates)
                       for rates, count, total in strata)
        if abs(shuffled) > abs(observed) or math.isclose(abs(shuffled), abs(observed)):
            extreme += 1
    return observed / weight, (extreme + 1) / (SHUFFLES + 1), target_count, reference_count


def report(question, result, target, reference, unit, expected_sign):
    print(f"\n{question}")
    if result is None:
        print("There are too few comparable projects to test this question.")
        return
    difference, p_value, target_count, reference_count = result
    print(f"Compared {target_count} {target} projects with "
          f"{reference_count} {reference} projects in overlapping code-size bands.")
    if difference:
        direction = "higher" if difference > 0 else "lower"
        print(f"The estimated rate for {target} projects was {abs(difference):.2f} "
              f"{unit} per 1,000 lines of code {direction}.")
    else:
        print("The estimated rates were equal.")
    if p_value >= THRESHOLD:
        print("The evidence is inconclusive. Random variation could explain the gap.")
    elif difference * expected_sign > 0:
        print("The data support the proposed link after accounting for code size.")
    else:
        print("The data support a link in the opposite direction.")
    print(f"Two-sided shuffle-test p-value = {p_value:.4f} "
          f"(cutoff {THRESHOLD:.3f} for each of the two questions).")


def main():
    projects = list(read_projects())
    print(f"NASA93 project review ({len(projects)} records)")
    report(
        "Do top-rated analysts need less effort?",
        compare(projects, "acap", "vh", ("h", "n"), "Effort-"),
        "very-high-rated analyst", "high- or nominal-rated analyst", "staff-months", -1,
    )
    report(
        "Do compressed schedules go with buggier software?",
        compare(projects, "sced", "l", ("n",), "Defects-"),
        "compressed-schedule", "nominal-schedule", "recorded defects", 1,
    )
    print("\nThe shuffle tests compare projects within four code-size bands. "
          "Staffing and schedules were observational, so other project differences "
          "could explain the results. The file gives no evidence about whether "
          "the recorded defects were found after release.")


if __name__ == "__main__":
    main()
