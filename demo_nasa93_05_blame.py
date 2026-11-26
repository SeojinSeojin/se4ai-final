"""Compare NASA93 projects on effort above a peer estimate and defect density."""

import csv
from collections import Counter
from math import log
from pathlib import Path
from statistics import median, quantiles

DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"

DRIVERS = {
    "prec": "familiarity with this kind of project",
    "flex": "development flexibility",
    "resl": "architecture and risk resolution",
    "team": "team cohesion",
    "pmat": "process maturity",
    "rely": "required reliability",
    "data": "database size rating",
    "cplx": "product complexity",
    "ruse": "required reusability",
    "docu": "documentation requirements",
    "time": "execution time constraint",
    "stor": "memory constraint",
    "pvol": "platform volatility",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "pcon": "staff continuity",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "use of software tools",
    "site": "multisite development support",
    "sced": "required development schedule",
}
RATINGS = {
    "vl": "very low", "l": "low", "n": "nominal",
    "h": "high", "vh": "very high", "xh": "extra high",
}


def read_projects():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        projects = []
        for row in csv.DictReader(source, skipinitialspace=True):
            project = {}
            for name, value in row.items():
                if name.endswith("X"):
                    continue
                value = value.strip()
                project[name] = (
                    None if value in {"", "?"}
                    else float(value) if name[0].isupper()
                    else value
                )
            projects.append(project)
    return projects


def measured(projects, outcome):
    return [p for p in projects if p[SIZE] and p[SIZE] > 0 and p[outcome] is not None]


def effort_ratios(projects):
    """Estimate each project's effort using the nine closest other sizes."""
    log_sizes = [log(project[SIZE]) for project in projects]
    ratios = []
    for index, project in enumerate(projects):
        peers = sorted(
            (i for i in range(len(projects)) if i != index),
            key=lambda i: abs(log_sizes[i] - log_sizes[index]),
        )[:9]
        rate = median(projects[i][EFFORT] / projects[i][SIZE] for i in peers)
        ratios.append((project[EFFORT] / (rate * project[SIZE]), project))
    return ratios


def describe_drivers(high, comparison, size_limits):
    """Rank ratings by excess prevalence within broad bands of project size."""
    bands = [
        (
            [p for p in high if sum(p[SIZE] > limit for limit in size_limits) == band],
            [p for p in comparison if sum(p[SIZE] > limit for limit in size_limits) == band],
        )
        for band in range(len(size_limits) + 1)
    ]
    findings = []
    for driver, label in DRIVERS.items():
        high_counts = Counter(p[driver] for p in high if p[driver] is not None)
        other_counts = Counter(p[driver] for p in comparison if p[driver] is not None)
        high_total, other_total = sum(high_counts.values()), sum(other_counts.values())
        band_counts = [
            (Counter(p[driver] for p in first if p[driver] is not None),
             Counter(p[driver] for p in second if p[driver] is not None))
            for first, second in bands
        ]
        for rating, count in high_counts.items():
            if count < 3 or not other_total:
                continue
            other = other_counts[rating]
            if count / high_total <= other / other_total:
                continue
            weighted_difference = weight_sum = 0
            for first, second in band_counts:
                n_first, n_second = sum(first.values()), sum(second.values())
                if n_first and n_second:
                    weight = min(n_first, n_second)
                    weighted_difference += weight * (first[rating] / n_first - second[rating] / n_second)
                    weight_sum += weight
            if weight_sum and weighted_difference > 0:
                findings.append((weighted_difference / weight_sum, label, rating,
                                 count, high_total, other, other_total))

    print("Ratings with the largest gaps when comparing projects within small, medium, and large size bands")
    shown = set()
    for difference, label, rating, count, total, other, other_total in sorted(findings, reverse=True):
        if label in shown:
            continue
        print(f"  {RATINGS.get(rating, rating).capitalize()} {label}: "
              f"{count}/{total} high vs {other}/{other_total} comparison "
              f"(+{100 * difference:.0f} percentage points across size bands).")
        shown.add(label)
        if len(shown) == 4:
            break
    if not shown:
        print("  No rating met the comparison criteria.")


def main():
    projects = read_projects()
    effort = measured(projects, EFFORT)
    print("1. What do projects far above expected effort have in common?")
    print("The file has actual staff-months but no approved budgets. Expected effort is "
          "the project's size times the median staff-months per thousand lines among "
          "the nine closest-sized other projects. This is a historical benchmark.")
    ratios = effort_ratios(effort)
    upper = quantiles([ratio for ratio, _ in ratios])[2]
    high_effort = [(ratio, p) for ratio, p in ratios if ratio >= upper and ratio > 1]
    within_effort = [(ratio, p) for ratio, p in ratios if ratio <= 1]
    print(f"Of {len(effort)} projects, the high-effort group has {len(high_effort)} "
          f"projects in the top quarter, at or above {upper:.2f} times expected effort. The comparison "
          f"group has {len(within_effort)} projects at or below expected effort.")
    describe_drivers([p for _, p in high_effort], [p for _, p in within_effort],
                     quantiles([p[SIZE] for p in effort], n=3))

    print("\n2. Why do some projects have far more bugs per thousand lines?")
    quality = measured(projects, DEFECTS)
    densities = [(p[DEFECTS] / p[SIZE], p) for p in quality]
    lower, _, upper = quantiles([rate for rate, _ in densities])
    high = [(rate, p) for rate, p in densities if rate >= upper]
    low = [(rate, p) for rate, p in densities if rate <= lower]
    print(f"Of {len(quality)} projects, the {len(high)} in the top quarter have a median "
          f"of {median(rate for rate, _ in high):.1f} recorded defects per thousand lines, "
          f"versus {median(rate for rate, _ in low):.1f} in the bottom quarter ({len(low)} projects).")
    describe_drivers([p for _, p in high], [p for _, p in low],
                     quantiles([p[SIZE] for p in quality], n=3))
    print("These ratings point to what the groups had in common. The file cannot "
          "establish what caused the gaps or when the defects were found.")


if __name__ == "__main__":
    main()
