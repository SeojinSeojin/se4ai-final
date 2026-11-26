"""Compare unusual effort and expected defect density in the NASA93 archive."""

import csv
import math
from pathlib import Path
from statistics import linear_regression, median


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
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
    "stor": "storage constraint",
    "pvol": "platform volatility",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "pcon": "personnel continuity",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "use of software tools",
    "site": "multisite development rating",
    "sced": "development schedule rating",
}
LEVELS = {
    "vl": "very low", "l": "low", "n": "nominal",
    "h": "high", "vh": "very high", "xh": "extra high",
}


def read_projects():
    with DATA.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        drivers = [name for name in reader.fieldnames if not name.endswith(("X", "+", "-"))]
        projects = []
        for row in reader:
            project = {}
            for name, raw in row.items():
                if name.endswith("X"):
                    continue
                value = raw.strip()
                if value == "?":
                    project[name] = None
                else:
                    project[name] = float(value) if name[0].isupper() else value
            projects.append(project)
    return projects, drivers


def effort_ratios(projects):
    """Use other projects to estimate each project's effort from code size."""
    sizes = [math.log(project["Kloc+"]) for project in projects]
    efforts = [math.log(project["Effort-"]) for project in projects]
    for index, project in enumerate(projects):
        slope, intercept = linear_regression(
            sizes[:index] + sizes[index + 1:],
            efforts[:index] + efforts[index + 1:],
        )
        yield math.exp(efforts[index] - (intercept + slope * sizes[index])), project


def show_patterns(high, comparison, drivers):
    """Rank the rating levels that are more common in the high group."""
    patterns = []
    for driver in drivers:
        high_values = [project[driver] for _, project in high if project[driver] is not None]
        comparison_values = [
            project[driver] for _, project in comparison if project[driver] is not None
        ]
        if not comparison_values:
            continue
        for value in set(high_values):
            hits = high_values.count(value)
            if hits < 5:
                continue
            other_hits = comparison_values.count(value)
            gap = hits / len(high_values) - other_hits / len(comparison_values)
            if gap > 0:
                patterns.append((gap, hits, driver, value, len(high_values),
                                 other_hits, len(comparison_values)))

    printed = set()
    for _, hits, driver, value, total, other_hits, other_total in sorted(patterns, reverse=True):
        if driver in printed:
            continue
        print(f"  - {DRIVERS[driver].capitalize()}, {LEVELS.get(value, value)}: "
              f"{hits}/{total} ({hits / total:.0%}) versus "
              f"{other_hits}/{other_total} ({other_hits / other_total:.0%}).")
        printed.add(driver)
        if len(printed) == 4:
            break
    if not printed:
        print("  No rating met the minimum of five high-group projects and a positive gap.")


def main():
    projects, drivers = read_projects()
    effort_projects = [
        project for project in projects
        if (project["Kloc+"] or 0) > 0 and (project["Effort-"] or 0) > 0
    ]
    ratios = sorted(effort_ratios(effort_projects), key=lambda entry: entry[0])
    quarter = math.ceil(len(ratios) / 4)
    above = [entry for entry in ratios if entry[0] > 1]
    high = above[-quarter:]
    comparison = [entry for entry in ratios if entry[0] <= 1]

    print(f"NASA93 staffing and quality review | {len(projects)} historical projects")
    print("\n1. What stands out about the projects furthest above budget?")
    print("The archive has actual staff-months and no approved budgets. As a stand-in, "
          "I estimated typical effort from code size using a log-log fit to the other "
          "projects and compared actual effort with that benchmark.")
    print(f"Of {len(ratios)} usable projects, the {len(high)} furthest above the benchmark "
          f"used a median {median(ratio for ratio, _ in high):.2f} times their benchmark "
          f"effort. The comparison group is the {len(comparison)} projects at or below it.")
    print("Ratings most overrepresented in the high-effort group:")
    show_patterns(high, comparison, drivers)

    density = sorted(
        ((project["Defects-"] / project["Kloc+"], project) for project in projects
         if (project["Kloc+"] or 0) > 0 and project["Defects-"] is not None),
        key=lambda entry: entry[0],
    )
    quarter = math.ceil(len(density) / 4)
    low, high = density[:quarter], density[-quarter:]
    high_median = median(rate for rate, _ in high)
    low_median = median(rate for rate, _ in low)
    print("\n2. What goes with more bugs per thousand lines?")
    print("JPL experts estimated these defect counts. The archive has no observed "
          "shipment bug counts.")
    print(f"Among {len(density)} usable projects, the {len(high)} highest-density projects "
          f"had a median of {high_median:.1f} expected defects per thousand lines, "
          f"versus {low_median:.1f} for the {len(low)} lowest-density projects.")
    print("Ratings most overrepresented in the high-density group:")
    show_patterns(high, low, drivers)
    print(f"Median code size was {median(p['Kloc+'] for _, p in high):g} thousand lines "
          f"in the high-density group and {median(p['Kloc+'] for _, p in low):g} "
          "in the low-density group.")
    print("\nThese are one-rating-at-a-time comparisons. Ratings can occur together, "
          "and project size and the way experts estimated defects may also influence "
          "the quality patterns. The archive cannot establish what caused the gaps.")


if __name__ == "__main__":
    main()
