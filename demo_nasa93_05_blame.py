"""Compare unusually high effort and defect density in the NASA93 projects."""

import csv
from collections import Counter
from math import exp, log
from pathlib import Path
from statistics import linear_regression, median


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
DRIVERS = {
    "prec": "familiarity with this kind of project",
    "flex": "development flexibility",
    "resl": "architecture and risk resolution",
    "team": "team cohesion",
    "pmat": "process maturity",
    "rely": "required software reliability",
    "data": "database size relative to code size",
    "cplx": "product complexity",
    "ruse": "required reusability",
    "docu": "documentation requirements",
    "time": "execution-time constraint",
    "stor": "memory constraint",
    "pvol": "platform volatility",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "pcon": "personnel continuity",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "use of software tools",
    "site": "multisite development support",
    "sced": "required development schedule",
}
LEVELS = {
    "vl": "very low", "l": "low", "n": "nominal", "h": "high",
    "vh": "very high", "xh": "extra high",
}


def read_projects():
    with DATA.open(newline="", encoding="utf-8") as source:
        reader = csv.reader(source)
        columns = [name.strip() for name in next(reader)]
        projects = []
        for row in reader:
            project = {}
            for name, cell in zip(columns, row):
                if name.endswith("X"):
                    continue
                cell = cell.strip()
                if cell == "?":
                    project[name] = None
                else:
                    project[name] = float(cell) if name[0].isupper() else cell
            projects.append(project)
    drivers = [name for name in columns if name in DRIVERS and not name.endswith(("+", "-", "X"))]
    return projects, drivers


def effort_ratios(projects):
    eligible = [
        project for project in projects
        if (project["Kloc+"] or 0) > 0 and (project["Effort-"] or 0) > 0
    ]
    sizes = [log(project["Kloc+"]) for project in eligible]
    efforts = [log(project["Effort-"]) for project in eligible]
    scored = []
    for i, project in enumerate(eligible):
        # Estimate each project's benchmark using only the other projects.
        slope, intercept = linear_regression(
            sizes[:i] + sizes[i + 1:], efforts[:i] + efforts[i + 1:]
        )
        expected = exp(intercept + slope * sizes[i])
        scored.append((project["Effort-"] / expected, project))
    return sorted(scored, key=lambda pair: pair[0])


def defect_densities(projects):
    scored = [
        (project["Defects-"] / project["Kloc+"], project)
        for project in projects
        if (project["Kloc+"] or 0) > 0 and project["Defects-"] is not None
    ]
    return sorted(scored, key=lambda pair: pair[0])


def print_differences(high, reference, drivers, reference_label):
    differences = []
    for driver in drivers:
        high_counts = Counter(project[driver] for _, project in high if project[driver] is not None)
        ref_counts = Counter(
            project[driver] for _, project in reference if project[driver] is not None
        )
        high_total = sum(high_counts.values())
        ref_total = sum(ref_counts.values())
        if not high_total or not ref_total:
            continue
        candidates = []
        for level, count in high_counts.items():
            if count < 3:
                continue
            ref_count = ref_counts[level]
            gap = count / high_total - ref_count / ref_total
            if gap > 0:
                candidates.append((gap, level, count, ref_count))
        if candidates:
            gap, level, count, ref_count = max(candidates)
            differences.append((gap, driver, level, count, high_total, ref_count, ref_total))

    for gap, driver, level, count, high_total, ref_count, ref_total in sorted(
        differences, reverse=True
    )[:5]:
        print(
            f"  {DRIVERS[driver].capitalize()} rated {LEVELS.get(level, level)}"
            f" — {count}/{high_total} ({count / high_total:.0%}) vs"
            f" {ref_count}/{ref_total} ({ref_count / ref_total:.0%})"
            f" {reference_label}, a gap of {100 * gap:.0f} percentage points."
        )


def main():
    projects, drivers = read_projects()
    effort = effort_ratios(projects)
    high_effort = effort[-(len(effort) // 4):]
    at_or_below = [pair for pair in effort if pair[0] <= 1]
    density = defect_densities(projects)
    quarter = len(density) // 4
    low_density, high_density = density[:quarter], density[-quarter:]

    print("NASA93 cost and quality review")
    print("\n1. What do the projects with the highest effort overruns have in common?")
    print("The file has no approved budgets. I used the staff-months expected for")
    print("a project of the same code size as a stand-in, fitting a log-scale")
    print("size-to-effort curve to the other projects for each estimate.")
    print(
        f"Among {len(effort)} projects, the {len(high_effort)} furthest above expectation"
        f" used a median of {median(ratio for ratio, _ in high_effort):.2f} times"
        f" expected effort. Here is how they compare with the {len(at_or_below)}"
        " at or below expectation."
    )
    print_differences(high_effort, at_or_below, drivers, "at or below expectation")

    print("\n2. Why do some projects ship far more bugs per thousand lines?")
    print(
        f"Across {len(density)} projects, the {quarter} highest-density projects"
        f" had a median of {median(rate for rate, _ in high_density):.1f} recorded"
        f" defects per thousand lines, versus {median(rate for rate, _ in low_density):.1f}"
        f" in the {quarter} lowest. Release timing for the defects is unspecified."
    )
    print("These ratings show the largest gaps between the two groups.")
    print_differences(high_density, low_density, drivers, "in the low-density group")
    print(
        "\nFor both comparisons, each rating shown occurs in at least three projects"
        " in the high group. The counts use projects with a known rating."
        " Ratings can occur together, so the gaps identify what to investigate"
        " but cannot establish what caused the extra effort or defects."
    )


if __name__ == "__main__":
    main()
