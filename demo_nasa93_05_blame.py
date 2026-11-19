"""Compare size-adjusted effort and recorded defect density in NASA93dem."""

import csv
from collections import Counter
from math import exp, log
from pathlib import Path
from statistics import linear_regression, median, quantiles


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
RATINGS = {
    "pmat": "Process maturity",
    "rely": "Required reliability",
    "data": "Database size",
    "cplx": "Product complexity",
    "time": "Execution time constraint",
    "stor": "Storage constraint",
    "pvol": "Platform volatility",
    "acap": "Analyst capability",
    "pcap": "Programmer capability",
    "apex": "Application experience",
    "plex": "Platform experience",
    "ltex": "Language and tool experience",
    "tool": "Use of software tools",
    "sced": "Schedule",
}
LEVELS = {
    "vl": "very low", "l": "low", "n": "nominal", "h": "high",
    "vh": "very high", "xh": "extra high",
}


def read_projects():
    with DATA.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source)
        columns = [
            (index, name, name[0].isupper())
            for index, raw_name in enumerate(next(reader))
            if (name := raw_name.strip()) and not name.endswith("X")
        ]
        for row in reader:
            if not row:
                continue
            project = {}
            for index, name, numeric in columns:
                value = row[index].strip()
                project[name] = (
                    None if value in {"", "?"} else float(value) if numeric else value
                )
            yield project


def effort_ratios(projects):
    """Estimate each project's typical effort from the other projects' sizes."""
    usable = [
        project for project in projects
        if project["Kloc+"] and project["Kloc+"] > 0
        and project["Effort-"] and project["Effort-"] > 0
    ]
    sizes = [log(project["Kloc+"]) for project in usable]
    efforts = [log(project["Effort-"]) for project in usable]
    for index, project in enumerate(usable):
        slope, intercept = linear_regression(
            sizes[:index] + sizes[index + 1:], efforts[:index] + efforts[index + 1:]
        )
        yield project, exp(efforts[index] - (intercept + slope * sizes[index]))


def compare_ratings(high, reference):
    """Show the largest positive share gaps, at most one per rating."""
    differences = []
    for name, label in RATINGS.items():
        high_counts, ref_counts = (
            Counter(project[name] for project, _ in group if project[name] is not None)
            for group in (high, reference)
        )
        high_total, ref_total = sum(high_counts.values()), sum(ref_counts.values())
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
            description = f"{label} rated {LEVELS.get(level, level)}"
            differences.append((gap, description, count, high_total, ref_count, ref_total))

    for _, label, count, total, ref_count, ref_total in sorted(
        differences, reverse=True
    )[:4]:
        print(f"  {label}: {count}/{total} ({count / total:.0%}) vs "
              f"{ref_count}/{ref_total} ({ref_count / ref_total:.0%}).")


def main():
    projects = list(read_projects())

    print("1. What do the projects with the largest apparent budget overruns share?")
    print("The file has no approved staff-month budgets. I use typical effort at the "
          "same delivered code size as a stand-in, estimated from the other projects.")
    ratios = list(effort_ratios(projects))
    upper = quantiles([ratio for _, ratio in ratios], n=4, method="inclusive")[2]
    high = [(project, ratio) for project, ratio in ratios if ratio >= upper and ratio > 1]
    reference = [(project, ratio) for project, ratio in ratios if ratio <= 1]
    print(f"Of {len(ratios)} projects with usable size and effort, the {len(high)} "
          f"largest apparent overruns used at least {upper:.2f} times their size benchmark "
          f"(median {median(ratio for _, ratio in high):.2f} times). "
          f"{len(reference)} projects were at or below their benchmark.")
    print("Ratings more common in the largest apparent overruns vs projects at or below benchmark:")
    compare_ratings(high, reference)

    print("\n2. Why do some projects have far more bugs per thousand lines?")
    density = [
        (project, project["Defects-"] / project["Kloc+"]) for project in projects
        if project["Kloc+"] and project["Kloc+"] > 0 and project["Defects-"] is not None
    ]
    lower, _, upper = quantiles([rate for _, rate in density], n=4, method="inclusive")
    high = [(project, rate) for project, rate in density if rate >= upper]
    reference = [(project, rate) for project, rate in density if rate <= lower]
    high_median = median(rate for _, rate in high)
    low_median = median(rate for _, rate in reference)
    print(f"Among {len(density)} projects with usable defect counts and size, "
          f"the highest quarter ({len(high)} projects) had a median of {high_median:.1f} "
          f"recorded defects per thousand lines, vs {low_median:.1f} in the lowest "
          f"quarter ({len(reference)} projects).")
    print("Ratings more common in the highest-density quarter vs the lowest:")
    compare_ratings(high, reference)
    print("Tight memory and runtime limits, less mature processes, and limited platform "
          "experience are plausible contributors. For example, strict resource limits "
          "can make implementation and testing harder.")
    print("These ratings can overlap. The comparisons show associations, and the file "
          "does not establish which defects escaped into release or what caused them.")


if __name__ == "__main__":
    main()
