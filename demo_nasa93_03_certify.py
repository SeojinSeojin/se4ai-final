"""Compare the NASA93 project groups with a size-stratified permutation test."""

import csv
from bisect import bisect_right
from pathlib import Path
from random import Random
from statistics import median, quantiles

DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
PROVENANCE = "https://openscience.us/repo/effort/cocomo/nasa93.html"
SHUFFLES = 200_000
ALPHA = 0.025  # Bonferroni correction for two questions at 5% overall.


def read_projects():
    with DATA.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        projects = []
        for row in reader:
            project = {}
            for name, cell in row.items():
                if name.endswith("X"):
                    continue
                cell = cell.strip()
                if cell in ("", "?"):
                    continue
                project[name] = float(cell) if name[0].isupper() else cell
            projects.append(project)
        return projects


def compare(projects, rating, exposed, reference, outcome):
    """Estimate how often the exposed project has more of the outcome."""
    groups = {True: [], False: []}
    observations = []
    for project in projects:
        if not {rating, "Kloc+", outcome} <= project.keys():
            continue
        level = project[rating]
        if level != exposed and level not in reference:
            continue
        is_exposed = level == exposed
        value = project[outcome]
        observations.append((project["Kloc+"], value, is_exposed))
        groups[is_exposed].append(value)

    cutoffs = quantiles([size for size, _, _ in observations], n=4, method="inclusive")
    bands = [[] for _ in range(4)]
    for size, value, is_exposed in observations:
        bands[bisect_right(cutoffs, size)].append((value, is_exposed))

    # The rank sum counts cross-group wins after subtracting the ranks
    # contributed by comparisons within the exposed group. Ties get half credit.
    strata = []
    observed_wins = pair_count = comparable = 0
    for band in bands:
        count = sum(is_exposed for _, is_exposed in band)
        if count == 0 or count == len(band):
            continue
        values = sorted(value for value, _ in band)
        ranks = {}
        for index, value in enumerate(values, start=1):
            if value not in ranks:
                ranks[value] = (index + bisect_right(values, value)) / 2
        offset = count * (count + 1) / 2
        observed_wins += sum(ranks[value] for value, flag in band if flag) - offset
        pair_count += count * (len(band) - count)
        comparable += len(band)
        strata.append(([ranks[value] for value in values], count, offset))

    if not pair_count:
        raise ValueError(f"No overlapping project-size bands for {rating}.")

    rng = Random(93)
    center = pair_count / 2
    observed_distance = abs(observed_wins - center)
    extreme = 0
    for _ in range(SHUFFLES):
        shuffled_wins = sum(
            sum(rng.sample(ranks, count)) - offset
            for ranks, count, offset in strata
        )
        extreme += abs(shuffled_wins - center) >= observed_distance
    return groups, observed_wins / pair_count, (extreme + 1) / (SHUFFLES + 1), comparable


def report(result, expected_higher, labels, unit, claim):
    groups, chance_higher, p_value, comparable = result
    if p_value > ALPHA:
        print(f"The sample gives no clear evidence that {claim}.")
    elif (chance_higher > 0.5) == expected_higher:
        print("The comparison supports the proposed difference in these records.")
    else:
        print("The comparison points in the opposite direction in these records.")

    for flag, label in zip((True, False), labels):
        values = groups[flag]
        print(f"  {label} (n={len(values)}) had a median of {median(values):,.1f} {unit}.")
    print(f"  Within similar code-size bands, the first group had higher values in"
          f" {chance_higher:.1%} of cross-group pairs, counting ties as half.")
    print(f"  {comparable} projects contributed to those pairs."
          f" Two-sided shuffle-test p = {p_value:.4f} (cutoff {ALPHA:g}).")


def main():
    projects = read_projects()
    print("Do projects with top-rated analysts need less effort?")
    report(
        compare(projects, "acap", "vh", {"h", "n"}, "Effort-"),
        expected_higher=False,
        labels=("Very-high-rated analysts", "High- or nominal-rated analysts"),
        unit="staff-months",
        claim="projects with top-rated analysts take less effort",
    )
    print("  This historical comparison cannot establish savings from changing staffing.")
    print()
    print("Does squeezing the schedule produce buggier software?")
    report(
        compare(projects, "sced", "l", {"n"}, "Defects-"),
        expected_higher=True,
        labels=("Compressed schedule (low rating)", "Nominal schedule"),
        unit="expected defects",
        claim="compressed schedules have more expected defects",
    )
    print("  JPL experts added expected defect counts. Actual defects at shipment"
          " are needed to test the real-world claim.")
    print(f"  Dataset provenance is available at {PROVENANCE}")
    print()
    print("Each test shuffles group labels within code-size quartiles."
          " Other project differences may still explain the results.")


if __name__ == "__main__":
    main()
