"""Check two project-planning claims against the NASA93 data."""

import csv
import math
import random
from pathlib import Path
from statistics import mean

DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SHUFFLES = 19_999
SIGNIFICANCE = 0.05


def read_projects():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            project = {}
            for name, raw in row.items():
                if name.endswith("X"):
                    continue
                value = raw.strip()
                if value in {"", "?"}:
                    project[name] = None
                else:
                    project[name] = float(value) if name[0].isupper() else value
            yield project


def size_residuals(values, centered_sizes):
    """Remove the intercept and the linear effect of log project size."""
    average = mean(values)
    slope = sum(x * (y - average) for x, y in zip(centered_sizes, values))
    slope /= sum(x * x for x in centered_sizes)
    return [y - average - slope * x for x, y in zip(centered_sizes, values)]


def compare(projects, rating, outcome, focus, reference, unit):
    sample = []
    for project in projects:
        group, size, result = (project[key] for key in (rating, "Kloc+", outcome))
        if group in focus or group in reference:
            if size is not None and size > 0 and result is not None:
                sample.append((int(group in focus), math.log(size), result))

    focus_count = sum(group for group, _, _ in sample)
    reference_count = len(sample) - focus_count
    if min(focus_count, reference_count) < 2:
        print("Too few usable projects to compare these groups.")
        return

    groups, sizes, results = zip(*sample)
    average_size = mean(sizes)
    centered_sizes = [size - average_size for size in sizes]
    # log1p keeps projects with zero effort or defects in the comparison.
    logged_results = [math.log1p(result) for result in results]
    group_residuals = size_residuals(groups, centered_sizes)
    outcome_residuals = size_residuals(logged_results, centered_sizes)
    denominator = sum(value * value for value in group_residuals)
    if math.isclose(denominator, 0, abs_tol=1e-12):
        print("The data cannot separate the group difference from project size.")
        return

    def score(residuals):
        return sum(group * value for group, value in zip(group_residuals, residuals))

    observed = score(outcome_residuals)
    # Shuffle residuals from the size-only model to simulate no group effect.
    rng = random.Random(93)
    shuffled = outcome_residuals.copy()
    at_least_as_extreme = 0
    for _ in range(SHUFFLES):
        rng.shuffle(shuffled)
        at_least_as_extreme += abs(score(shuffled)) >= abs(observed) - 1e-12
    p_value = (at_least_as_extreme + 1) / (SHUFFLES + 1)

    # Translate the log-scale coefficient to natural units at a common size.
    baseline = mean(logged_results) - observed / denominator * mean(groups)
    focus_estimate = math.expm1(baseline + observed / denominator)
    reference_estimate = math.expm1(baseline)
    print(f"  Around {math.exp(average_size):.1f} thousand lines of code, the model estimates")
    print(f"  {focus_estimate:,.1f} vs. {reference_estimate:,.1f} {unit} in the listed group order.")
    print(f"  The comparison uses {focus_count} vs. {reference_count} projects "
          f"(two-sided p = {p_value:.3g}).")
    return observed, p_value


def main():
    projects = list(read_projects())
    print("Do projects with the top-rated analysts take less effort?")
    print("  Very high analyst capability vs. high or nominal capability.")
    effort = compare(projects, "acap", "Effort-", {"vh"}, {"h", "n"}, "staff-months")
    if effort is not None:
        difference, p_value = effort
        if p_value >= SIGNIFICANCE:
            print("  The evidence is too weak to count on staffing savings.")
        elif difference < 0:
            print("  Projects with top-rated analysts tended to take less effort at the same size.")
        else:
            print("  Projects with top-rated analysts tended to take more effort at the same size.")

    print("\nDo projects on squeezed schedules have more bugs?")
    print("  Compressed (low schedule rating) vs. nominal schedules.")
    defects = compare(projects, "sced", "Defects-", {"l"}, {"n"}, "defects")
    if defects is not None:
        difference, p_value = defects
        if p_value >= SIGNIFICANCE:
            print("  The evidence is too weak to conclude that compressed schedules have more bugs.")
        elif difference > 0:
            print("  Projects on compressed schedules tended to have more recorded defects at the same size.")
        else:
            print("  Projects on compressed schedules tended to have fewer recorded defects at the same size.")

    print("\nThe checks use a 5% threshold and adjust for code size.")
    print("These historical comparisons cannot establish cause and effect.")


if __name__ == "__main__":
    main()
