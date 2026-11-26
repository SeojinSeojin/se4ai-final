"""Describe effort above a size-based benchmark and high expected defect rates."""

import csv
from collections import Counter
from math import exp, log
from pathlib import Path
from statistics import linear_regression, median


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE = "Kloc+"
EFFORT = "Effort-"
DEFECTS = "Defects-"
LEVELS = {
    "vl": "very low", "l": "low", "n": "nominal", "h": "high",
    "vh": "very high", "xh": "extra high",
}
DRIVERS = {
    "prec": "similarity to past projects",
    "flex": "development flexibility",
    "resl": "architecture and risk resolution",
    "team": "team cohesion",
    "pmat": "process maturity",
    "rely": "required reliability",
    "data": "database size rating",
    "cplx": "product complexity",
    "ruse": "required reusability",
    "docu": "documentation requirements",
    "time": "execution-time constraint",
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
    "sced": "required schedule rating",
}


def read_projects():
    with DATA.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source, skipinitialspace=True)
        drivers = [name for name in reader.fieldnames if not name.endswith(("+", "-", "X"))]
        projects = []
        for record in reader:
            project = {}
            for name, raw in record.items():
                if name.endswith("X"):
                    continue
                value = raw.strip()
                if value in ("", "?"):
                    project[name] = None
                else:
                    project[name] = float(value) if name[0].isupper() else value
            projects.append(project)
    return projects, drivers


def scored_effort(projects):
    eligible = [
        row for row in projects
        if row[SIZE] is not None and row[SIZE] > 0
        and row[EFFORT] is not None and row[EFFORT] > 0
    ]
    scores = []
    for index, row in enumerate(eligible):
        peers = eligible[:index] + eligible[index + 1:]
        slope, intercept = linear_regression(
            [log(peer[SIZE]) for peer in peers],
            [log(peer[EFFORT]) for peer in peers],
        )
        benchmark = exp(intercept + slope * log(row[SIZE]))
        scores.append((row, row[EFFORT] / benchmark))
    return sorted(scores, key=lambda item: item[1])


def show_contrasts(drivers, higher, comparison):
    contrasts = []
    for driver in drivers:
        counts = [
            Counter(row[driver] for row, _ in group if row[driver] is not None)
            for group in (higher, comparison)
        ]
        high_counts, comparison_counts = counts
        high_total, comparison_total = map(sum, (high_counts.values(), comparison_counts.values()))
        if min(high_total, comparison_total) < 5:
            continue
        levels = []
        for level, high_count in high_counts.items():
            if high_count < 3:
                continue
            comparison_count = comparison_counts[level]
            gap = high_count / high_total - comparison_count / comparison_total
            if gap > 0:
                levels.append((gap, driver, level, high_count, high_total,
                               comparison_count, comparison_total))
        if levels:
            contrasts.append(max(levels))

    for _, driver, level, high_count, high_total, comparison_count, comparison_total in sorted(
        contrasts, reverse=True
    )[:5]:
        label = DRIVERS.get(driver, driver)
        level = LEVELS.get(level, level)
        print(f"  {label.capitalize()} rated {level} appeared in "
              f"{high_count}/{high_total} ({high_count / high_total:.0%}) versus "
              f"{comparison_count}/{comparison_total} ({comparison_count / comparison_total:.0%}).")


def main():
    projects, drivers = read_projects()
    effort = scored_effort(projects)
    near = [(row, ratio) for row, ratio in effort if 0.8 <= ratio <= 1.2]
    high = [(row, ratio) for row, ratio in effort[len(effort) - len(effort) // 4:]
            if ratio > 1.2]

    print("1. What stands out about projects that took much more effort than expected?")
    print("Approved budgets are absent. I used a historical staff-month benchmark based on")
    print("code size, fitting it on the other projects each time.")
    print(f"Of {len(effort)} projects, the highest quarter above the 20% overage threshold")
    print(f"contained {len(high)} projects. The comparison group contains {len(near)} projects")
    print("within 20% of their benchmark.")
    if high and near:
        print(f"The groups used a median of {median(ratio for _, ratio in high):.2f} times")
        print(f"and {median(ratio for _, ratio in near):.2f} times the benchmark, respectively.")
        print("The strongest rating differences for the high-effort group were:")
        show_contrasts(drivers, high, near)

    rates = sorted(
        ((row, row[DEFECTS] / row[SIZE]) for row in projects
         if row[SIZE] is not None and row[SIZE] > 0 and row[DEFECTS] is not None),
        key=lambda item: item[1],
    )
    quarter = len(rates) // 4
    low_rates, high_rates = rates[:quarter], rates[len(rates) - quarter:]
    print("\n2. What goes with more bugs per thousand lines of code?")
    print("The recorded counts are JPL experts’ expected defects. The file has no")
    print("observed counts of bugs in shipped software.")
    if quarter:
        print(f"Among {len(rates)} projects, the highest and lowest quarters "
              f"({quarter} projects each)")
        print(f"had medians of {median(rate for _, rate in high_rates):.1f} and "
              f"{median(rate for _, rate in low_rates):.1f} expected defects")
        print("per thousand lines, respectively.")
        print("The strongest rating differences for the high-defect group were:")
        show_contrasts(drivers, high_rates, low_rates)

    print("\nEach rating is compared on its own, using projects with a recorded rating.")
    print("Ratings can move together, so these patterns do not establish causes.")
    print("Defect count source: https://openscience.us/repo/effort/cocomo/nasa93.html")


if __name__ == "__main__":
    main()
