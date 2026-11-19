"""Describe effort and defect patterns in the NASA93 project records."""

import csv
from math import exp, isfinite, log
from pathlib import Path
from statistics import linear_regression, median, quantiles

DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
DRIVERS = {
    "pmat": "process maturity",
    "rely": "required software reliability",
    "data": "database size rating",
    "cplx": "software complexity",
    "time": "execution-time constraint",
    "stor": "storage constraint",
    "pvol": "platform volatility",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "software tool use",
    "sced": "required development schedule",
}
RATINGS = {
    "vl": "very low", "l": "low", "n": "nominal",
    "h": "high", "vh": "very high", "xh": "extra high",
}


def read_projects():
    with DATA.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        fields = [name for name in reader.fieldnames if not name.endswith("X")]
        projects = []
        for raw in reader:
            project = {}
            for name in fields:
                value = raw[name].strip()
                if value in {"", "?"}:
                    project[name] = None
                elif name[0].isupper():
                    number = float(value)
                    project[name] = number if isfinite(number) else None
                else:
                    project[name] = value
            projects.append(project)
    return projects


def positive(value):
    return value is not None and value > 0


def effort_ratios(projects):
    sizes = [log(project["Kloc+"]) for project in projects]
    efforts = [log(project["Effort-"]) for project in projects]
    ratios = []
    for index, (size, effort) in enumerate(zip(sizes, efforts)):
        slope, intercept = linear_regression(
            sizes[:index] + sizes[index + 1:],
            efforts[:index] + efforts[index + 1:],
        )
        ratios.append((projects[index], exp(effort - (intercept + slope * size))))
    return ratios


def show_patterns(adverse, comparison, adverse_name, comparison_name):
    findings = []
    for field, label in DRIVERS.items():
        adverse_values = [row[field] for row in adverse if row.get(field) is not None]
        comparison_values = [row[field] for row in comparison if row.get(field) is not None]
        if not adverse_values or not comparison_values:
            continue
        for rating in sorted(set(adverse_values)):
            count = adverse_values.count(rating)
            other_count = comparison_values.count(rating)
            rate = count / len(adverse_values)
            other_rate = other_count / len(comparison_values)
            if count >= 4 and rate - other_rate >= 0.10:
                findings.append((
                    rate - other_rate, label, RATINGS.get(rating, rating),
                    count, len(adverse_values), other_count, len(comparison_values),
                ))
    findings.sort(reverse=True)
    shown = set()
    for _, label, rating, count, total, other_count, other_total in findings:
        if label in shown:
            continue
        print(
            f"  - {rating.capitalize()} {label} appeared in "
            f"{count}/{total} ({count / total:.0%}) of {adverse_name} and "
            f"{other_count}/{other_total} ({other_count / other_total:.0%}) "
            f"of {comparison_name}."
        )
        shown.add(label)
        if len(shown) == 4:
            break
    if not shown:
        print("  No rating met the minimum count and prevalence gap for reporting.")


def main():
    projects = read_projects()
    effort_projects = [
        row for row in projects if positive(row["Kloc+"]) and positive(row["Effort-"])
    ]
    defect_rates = [
        (row, row["Defects-"] / row["Kloc+"])
        for row in projects
        if positive(row["Kloc+"]) and row["Defects-"] is not None and row["Defects-"] >= 0
    ]
    ratios = effort_ratios(effort_projects)
    upper_effort = quantiles([ratio for _, ratio in ratios], method="inclusive")[2]
    high_effort = [row for row, ratio in ratios if ratio >= upper_effort and ratio > 1]
    benchmark = [row for row, ratio in ratios if ratio <= 1]

    print("1. What do the most over-budget projects have in common?")
    print(
        "The file has no approved staff-month budgets. As a proxy, I estimated typical "
        "effort for each project's code size using a log-log fit to the other projects."
    )
    print(
        f"Of {len(ratios)} usable records, {len(high_effort)} were in the top quarter "
        f"of effort relative to size and above the benchmark (top-quarter cutoff "
        f"{upper_effort:.2f}x). {len(benchmark)} were at or below the benchmark."
    )
    show_patterns(high_effort, benchmark, "high-effort projects", "benchmark projects")

    low_rate, _, high_rate = quantiles(
        [rate for _, rate in defect_rates], method="inclusive"
    )
    high_defects = [row for row, rate in defect_rates if rate >= high_rate]
    low_defects = [row for row, rate in defect_rates if rate <= low_rate]
    print("\n2. Why do some projects have far more bugs per thousand lines?")
    print(
        f"Across {len(defect_rates)} usable records, the high-defect group "
        f"({len(high_defects)} projects) had at least {high_rate:.1f} recorded defects "
        f"per thousand lines. The low-defect group ({len(low_defects)} projects) "
        f"had at most {low_rate:.1f}."
    )
    show_patterns(high_defects, low_defects, "high-defect projects", "low-defect projects")
    print(
        f"Median size was {median(row['Kloc+'] for row in high_defects):.1f} thousand "
        f"lines in the high-defect group and "
        f"{median(row['Kloc+'] for row in low_defects):.1f} thousand in the low-defect group."
    )
    print(
        "The file does not say when the defects were counted. The rating differences "
        "are historical associations. Ratings can move together, and defects per "
        "thousand lines can still vary with project size."
    )
    print(
        "\nEach comparison shows the largest rating gaps of at least 10 percentage "
        "points, with at least four projects carrying the rating in the higher-risk "
        "group. Missing ratings are excluded from the corresponding counts."
    )


if __name__ == "__main__":
    main()
