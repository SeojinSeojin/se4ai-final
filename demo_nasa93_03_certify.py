"""Compare analyst capability and schedule ratings in the NASA93 demo data."""

import csv
from math import expm1, log
from pathlib import Path
from random import Random
from statistics import fmean, quantiles


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
RESAMPLES = 10_000

# NASA93 demo defect provenance: Case-Based Reasoning vs Parametric Models, sec. V.
# https://citeseerx.ist.psu.edu/document?doi=1fe37253b10eb6cb2522e24ed5a3484ac0211dd1&repid=rep1&type=pdf


def read_projects():
    with DATA.open(newline="", encoding="utf-8") as source:
        reader = csv.reader(source)
        columns = [name.strip() for name in next(reader)]
        for row in reader:
            project = {}
            for name, value in zip(columns, row):
                if name.endswith("X"):
                    continue
                value = value.strip()
                if value == "?":
                    project[name] = None
                else:
                    project[name] = float(value) if name[0].isupper() else value
            yield project


def log_difference(target, reference):
    """Fit a common log-size slope and a separate intercept for each group."""
    groups = (target, reference)
    centers = [(fmean(x for x, _ in group), fmean(y for _, y in group))
               for group in groups]
    # Center within each group so the slope uses within-group size variation.
    covariance = size_variation = 0.0
    for group, (mean_x, mean_y) in zip(groups, centers):
        for x, y in group:
            covariance += (x - mean_x) * (y - mean_y)
            size_variation += (x - mean_x) ** 2
    if size_variation == 0:
        return None
    slope = covariance / size_variation
    (target_x, target_y), (reference_x, reference_y) = centers
    return (target_y - reference_y) - slope * (target_x - reference_x)


def compare(projects, rating, outcome, target_levels, reference_levels):
    groups = []
    for levels in (target_levels, reference_levels):
        group = []
        for project in projects:
            size, value = project["Kloc+"], project[outcome]
            if project[rating] in levels and size is not None and value is not None:
                if size > 0 and value > 0:
                    group.append((log(size), log(value)))
        groups.append(group)

    # Restrict the comparison to the size range shared by both groups.
    if any(len(group) < 2 for group in groups):
        return None
    lower_size = max(min(x for x, _ in group) for group in groups)
    upper_size = min(max(x for x, _ in group) for group in groups)
    target, reference = [
        [point for point in group if lower_size <= point[0] <= upper_size]
        for group in groups
    ]
    if min(len(target), len(reference)) < 2:
        return None

    estimate = log_difference(target, reference)
    if estimate is None:
        return None
    # Resample whole projects within each comparison group.
    rng = Random(93)
    samples = []
    for _ in range(RESAMPLES):
        result = log_difference(
            rng.choices(target, k=len(target)),
            rng.choices(reference, k=len(reference)),
        )
        if result is not None:
            samples.append(result)
    cutoffs = quantiles(samples, n=40, method="inclusive")
    low, high = cutoffs[0], cutoffs[-1]
    return estimate, low, high, len(target), len(reference)


def difference_text(value):
    percent = 100 * expm1(value)
    if round(percent, 1) == 0:
        return "no difference"
    direction = "lower" if percent < 0 else "higher"
    return f"{abs(percent):.1f}% {direction}"


def report(result, groups, outcome, proposed_direction):
    if result is None:
        print("Too few comparable projects to estimate a difference.")
        return
    estimate, low, high, target_count, reference_count = result
    print(f"Compared {target_count} projects rated {groups[0]} with "
          f"{reference_count} rated {groups[1]} in their shared size range.")
    print(f"At the same code size, typical {outcome} was {difference_text(estimate)}.")
    print(f"95% bootstrap interval: {difference_text(low)} to {difference_text(high)}.")
    if low <= 0 <= high:
        print("The interval includes no difference, so the direction is uncertain.")
    elif (high < 0 and proposed_direction == "lower") or (
        low > 0 and proposed_direction == "higher"
    ):
        print(f"The comparison supports an association with {proposed_direction} {outcome}.")
    else:
        print("The comparison points in the opposite direction from the proposed effect.")


def main():
    projects = list(read_projects())
    print(f"NASA93 demo data | {len(projects)} projects")
    print("Comparisons account for code size. Projects need a rating and positive "
          "size and outcome values to enter a comparison.")

    print("\nDo projects with top-rated analysts take less effort?")
    report(
        compare(projects, "acap", "Effort-", {"vh"}, {"h", "n"}),
        ("very high", "high or nominal"), "effort in staff-months", "lower",
    )
    print("Other project differences can affect effort, so this comparison "
          "cannot establish what changing the staffing would save.")

    print("\nDoes squeezing the schedule produce buggier software?")
    report(
        compare(projects, "sced", "Defects-", {"l"}, {"n"}),
        ("compressed (low)", "nominal"), "modeled defect count", "higher",
    )
    print("The defect counts come from a model. Answering the question about "
          "shipped software requires observed defect counts.")


if __name__ == "__main__":
    main()
