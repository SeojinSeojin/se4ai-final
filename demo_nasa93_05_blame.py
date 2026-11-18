"""Compare NASA93 project ratings against unusual effort and defect density."""

import csv
import math
from collections import Counter
from pathlib import Path
from statistics import linear_regression, median

DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
LABELS = {
    "prec": "precedent for similar work", "flex": "development flexibility",
    "resl": "architecture and risk resolution", "team": "team cohesion",
    "pmat": "process maturity", "rely": "required reliability",
    "data": "database size", "cplx": "product complexity",
    "ruse": "required reusability", "docu": "documentation requirements",
    "time": "execution-time constraint", "stor": "storage constraint",
    "pvol": "platform volatility", "acap": "analyst capability",
    "pcap": "programmer capability", "pcon": "personnel continuity",
    "apex": "application experience", "plex": "platform experience",
    "ltex": "language and tool experience", "tool": "use of software tools",
    "site": "multisite development", "sced": "schedule rating",
}
RATINGS = dict(vl="very low", l="low", n="nominal", h="high",
               vh="very high", xh="extra high")


def read_projects():
    with DATA.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        drivers = [name for name in reader.fieldnames
                   if not name.endswith(("X", "+", "-"))]
        projects = []
        for row in reader:
            project = {}
            for name, raw in row.items():
                if name.endswith("X"):
                    continue
                value = raw.strip()
                if value in ("", "?"):
                    project[name] = None
                else:
                    project[name] = float(value) if name[0].isupper() else value
            projects.append(project)
    return projects, drivers


def effort_ratios(projects):
    eligible = [p for p in projects if (p["Kloc+"] or 0) > 0
                and (p["Effort-"] or 0) > 0]
    sizes = [math.log(p["Kloc+"]) for p in eligible]
    efforts = [math.log(p["Effort-"]) for p in eligible]
    scored = []
    for i, project in enumerate(eligible):
        # Estimate each project's expected effort using only the other projects.
        slope, intercept = linear_regression(sizes[:i] + sizes[i + 1:],
                                             efforts[:i] + efforts[i + 1:])
        scored.append((math.exp(efforts[i] - intercept - slope * sizes[i]), project))
    return sorted(scored, key=lambda item: item[0])


def show_ratings(high, comparison, drivers):
    differences = []
    for driver in drivers:
        counts = [
            Counter(project[driver] for _, project in group if project[driver] is not None)
            for group in (high, comparison)
        ]
        high_counts, comparison_counts = counts
        high_total = sum(high_counts.values())
        comparison_total = sum(comparison_counts.values())
        if not high_total or not comparison_total:
            continue
        candidates = []
        for rating, high_count in high_counts.items():
            comparison_count = comparison_counts[rating]
            gap = high_count / high_total - comparison_count / comparison_total
            if high_count >= 5 and gap > 0:
                candidates.append((gap, driver, rating, high_count, high_total,
                                   comparison_count, comparison_total))
        if candidates:
            differences.append(max(candidates))

    print("Ratings most overrepresented in the high group (at least 5 projects)")
    if not differences:
        print("  No rating met the reporting threshold.")
    for _, driver, rating, a, n, b, m in sorted(differences, reverse=True)[:5]:
        print(f"  {LABELS.get(driver, driver).capitalize()} rated "
              f"{RATINGS.get(rating, rating)} — {a}/{n} ({a/n:.0%}) high "
              f"vs {b}/{m} ({b/m:.0%}) comparison.")


def main():
    projects, drivers = read_projects()
    effort = effort_ratios(projects)
    group_size = len(effort) // 4
    high_effort = effort[-group_size:]
    near_expected = sorted(effort[:-group_size],
                           key=lambda item: abs(math.log(item[0])))[:group_size]

    print("1. What do the projects most above expected effort have in common?")
    print("The file records staff-months but has no approved budgets. I used the")
    print("effort typical for a project of that code size as a stand-in. Each")
    print("baseline comes from a log-scale fit to the other projects.")
    print(f"Of {len(effort)} projects, I compared the {group_size} highest effort")
    print(f"ratios with the {group_size} closest to expected effort outside that group.")
    print(f"Median actual vs expected effort was {median(r for r, _ in high_effort):.2f}× "
          f"in the high group and {median(r for r, _ in near_expected):.2f}× in the comparison.")
    show_ratings(high_effort, near_expected, drivers)

    density = sorted(
        ((p["Defects-"] / p["Kloc+"], p) for p in projects
         if (p["Kloc+"] or 0) > 0 and p["Defects-"] is not None),
        key=lambda item: item[0],
    )
    group_size = len(density) // 4
    low_density, high_density = density[:group_size], density[-group_size:]
    print("\n2. What distinguishes projects with more bugs per thousand lines?")
    print("I divided the recorded defect count by thousands of lines of code.")
    print(f"Among {len(density)} projects, the {group_size} highest-density projects "
          f"had a median of {median(r for r, _ in high_density):.1f} defects")
    print(f"per thousand lines, compared with {median(r for r, _ in low_density):.1f} "
          f"for the {group_size} lowest-density projects.")
    show_ratings(high_density, low_density, drivers)
    print("\nTreat these patterns as leads for budget and quality reviews. Ratings")
    print("can travel together, and the file gives no defect collection or release")
    print("details, so these comparisons cannot establish what caused the gaps.")


if __name__ == "__main__":
    main()
