"""Compare staffing overruns relative to a size baseline and defect density."""

import csv
from collections import Counter
from math import exp, log
from pathlib import Path
from statistics import linear_regression, median


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
DRIVER_NAMES = {
    "pmat": "process maturity",
    "rely": "required software reliability",
    "data": "database size relative to code size",
    "cplx": "product complexity",
    "time": "execution-time constraint",
    "stor": "storage constraint",
    "pvol": "platform volatility",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "use of software tools",
    "sced": "required development schedule",
}
LEVELS = {
    "vl": "very low", "l": "low", "n": "nominal", "h": "high",
    "vh": "very high", "xh": "extra high",
}


def load_projects():
    with DATA.open(newline="") as source:
        reader = csv.DictReader(source)
        columns = [name for name in reader.fieldnames if not name.endswith("X")]
        drivers = [name for name in columns if not name.endswith(("+", "-"))]
        projects = []
        for record in reader:
            project = {}
            for name in columns:
                value = record[name].strip()
                if value and value != "?":
                    project[name] = float(value) if name[0].isupper() else value
            projects.append(project)
    return projects, drivers


def effort_ratios(projects):
    eligible = [
        project for project in projects
        if project.get("Kloc+", 0) > 0 and project.get("Effort-", 0) > 0
    ]
    sizes = [log(project["Kloc+"]) for project in eligible]
    efforts = [log(project["Effort-"]) for project in eligible]
    scores = []
    for index, project in enumerate(eligible):
        # Hold this project out so its actual effort cannot set its own baseline.
        slope, intercept = linear_regression(
            sizes[:index] + sizes[index + 1:],
            efforts[:index] + efforts[index + 1:],
        )
        typical_effort = exp(intercept + slope * sizes[index])
        scores.append((project["Effort-"] / typical_effort, project))
    return sorted(scores, key=lambda item: item[0])


def describe_drivers(high, reference, drivers):
    contrasts = []
    for driver in drivers:
        high_counts = Counter(project[driver] for _, project in high if driver in project)
        reference_counts = Counter(
            project[driver] for _, project in reference if driver in project
        )
        high_total = sum(high_counts.values())
        reference_total = sum(reference_counts.values())
        if not high_total or not reference_total:
            continue
        levels = []
        for level, count in high_counts.items():
            reference_count = reference_counts[level]
            if count + reference_count < 5:
                continue
            gap = count / high_total - reference_count / reference_total
            if gap > 0:
                levels.append((gap, level, count, reference_count))
        if levels:
            gap, level, count, reference_count = max(levels)
            contrasts.append((gap, driver, level, count, high_total,
                              reference_count, reference_total))

    for _, driver, level, count, high_total, other_count, other_total in sorted(
        contrasts, reverse=True
    )[:4]:
        name = DRIVER_NAMES.get(driver, driver)
        label = LEVELS.get(level, str(level))
        if driver == "sced" and level == "l":
            label = "compressed"
        print(f"  - {name.capitalize()}, rated {label}, appeared in "
              f"{count}/{high_total} versus {other_count}/{other_total} projects "
              f"({count / high_total:.0%} vs {other_count / other_total:.0%}).")


def main():
    projects, drivers = load_projects()

    print("1. What did the biggest staffing overruns have in common?")
    print("   The file has actual staff-months but no approved budgets. I used typical")
    print("   effort for the same code size as a stand-in, estimated from a log-scale")
    print("   fit to the other projects. 'Near budget' means within 25% of that estimate.")
    ratios = effort_ratios(projects)
    worst = ratios[-(len(ratios) // 4):]
    near = [(ratio, project) for ratio, project in ratios if 0.75 <= ratio <= 1.25]
    print(f"   The highest-effort quarter relative to the estimate ({len(worst)} projects)")
    print(f"   used a median {median(ratio for ratio, _ in worst):.1f} times expected effort.")
    print(f"   These ratings were more common there than in the {len(near)} near-budget projects.")
    describe_drivers(worst, near, drivers)

    print("\n2. What was associated with more bugs per thousand lines?")
    density = sorted(
        ((project["Defects-"] / project["Kloc+"], project) for project in projects
         if project.get("Kloc+", 0) > 0 and "Defects-" in project),
        key=lambda item: item[0],
    )
    quarter = len(density) // 4
    cleanest, buggiest = density[:quarter], density[-quarter:]
    low_rate = median(rate for rate, _ in cleanest)
    high_rate = median(rate for rate, _ in buggiest)
    print(f"   The highest-density quarter had a median {high_rate:.1f} recorded defects")
    print(f"   per thousand lines versus {low_rate:.1f} in the lowest-density quarter")
    print(f"   ({quarter} projects each). These ratings showed the biggest gaps.")
    describe_drivers(buggiest, cleanest, drivers)
    print(f"   Median project size was {median(p['Kloc+'] for _, p in buggiest):.1f}")
    print(f"   versus {median(p['Kloc+'] for _, p in cleanest):.1f} thousand lines.")
    print("   The file gives defect counts without saying when defects were found.")
    print("\nThese are historical associations. Ratings can occur together, so these")
    print("comparisons cannot isolate the cause of an overrun or a high defect rate.")


if __name__ == "__main__":
    main()
