"""Compare unusually labor-intensive and defect-dense NASA93 projects."""

import csv
from collections import Counter
from math import ceil, exp, log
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
    "data": "database size rating",
    "cplx": "product complexity",
    "ruse": "required reusability",
    "docu": "documentation requirements",
    "time": "execution-time constraint",
    "stor": "main storage constraint",
    "pvol": "platform volatility",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "pcon": "personnel continuity",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "software tool support",
    "site": "multisite development",
    "sced": "schedule rating",
}
RATINGS = dict(vl="very low", l="low", n="nominal", h="high",
               vh="very high", xh="extra high")


def load_projects():
    with DATA.open(newline="", encoding="utf-8") as source:
        reader = csv.reader(source)
        headers = [name.strip() for name in next(reader)]
        projects = []
        for row in reader:
            if not row:
                continue
            project = {}
            for name, raw in zip(headers, row):
                if name.endswith("X"):
                    continue
                value = raw.strip()
                project[name] = (
                    None if value in {"", "?"}
                    else float(value) if name[0].isupper()
                    else value
                )
            projects.append(project)
    return projects


def effort_ratios(projects):
    """Estimate typical effort for each project using only the other projects."""
    sizes = [log(project["Kloc+"]) for project in projects]
    efforts = [log(project["Effort-"]) for project in projects]
    comparisons = []
    for i, project in enumerate(projects):
        fit = linear_regression(sizes[:i] + sizes[i + 1:],
                                efforts[:i] + efforts[i + 1:])
        expected = exp(fit.intercept + fit.slope * sizes[i])
        comparisons.append((project["Effort-"] / expected, project))
    return comparisons


def print_patterns(high, reference):
    """Report the largest increase in rating share for each driver."""
    patterns = []
    for key, label in DRIVERS.items():
        first = Counter(project[key] for _, project in high if project.get(key))
        second = Counter(project[key] for _, project in reference if project.get(key))
        first_total, second_total = sum(first.values()), sum(second.values())
        if not first_total or not second_total or len(first.keys() | second.keys()) < 2:
            continue
        candidates = []
        for rating, count in first.items():
            if count < 5:
                continue
            a, b = count / first_total, second[rating] / second_total
            if a > b:
                candidates.append((a - b, label, rating, count, first_total,
                                   second[rating], second_total))
        if candidates:
            patterns.append(max(candidates))
    for _, label, rating, a, total_a, b, total_b in sorted(patterns, reverse=True)[:4]:
        print(f"  {RATINGS.get(rating, rating).capitalize()} {label} — "
              f"{a}/{total_a} ({a / total_a:.0%}) versus "
              f"{b}/{total_b} ({b / total_b:.0%}).")


def main():
    projects = load_projects()
    effort = sorted(effort_ratios([
        p for p in projects if (p["Kloc+"] or 0) > 0 and (p["Effort-"] or 0) > 0
    ]), key=lambda pair: pair[0])
    largest = effort[-ceil(len(effort) / 4):]
    within = [pair for pair in effort if pair[0] <= 1]

    print("1. What do the most over-budget projects have in common?")
    print("The file has no approved budgets. I use staff-months above a historical")
    print("estimate for the same code size as a proxy for a budget overrun. Each")
    print("estimate is fitted on the other projects using a log-log size model.")
    print(f"The highest quarter ({len(largest)} of {len(effort)} projects) used a median "
          f"of {median(ratio for ratio, _ in largest):.1f} times their estimate.")
    print(f"Ratings most overrepresented in that group versus the {len(within)} "
          "projects at or below estimate:")
    print_patterns(largest, within)

    density = sorted([
        (p["Defects-"] / p["Kloc+"], p)
        for p in projects if (p["Kloc+"] or 0) > 0 and p["Defects-"] is not None
    ], key=lambda pair: pair[0])
    quarter = ceil(len(density) / 4)
    low, high = density[:quarter], density[-quarter:]
    print("\n2. Why do some projects have more bugs per thousand lines?")
    print(f"The highest and lowest quarters ({quarter} projects each) had median rates "
          f"of {median(rate for rate, _ in high):.1f} and "
          f"{median(rate for rate, _ in low):.1f} recorded defects per thousand lines.")
    print(f"Their median code sizes were "
          f"{median(p['Kloc+'] for _, p in high):.1f} and "
          f"{median(p['Kloc+'] for _, p in low):.1f} thousand lines, respectively.")
    print("Ratings most overrepresented in the high-defect group:")
    print_patterns(high, low)
    print("The file does not say which defects reached customers. These comparisons")
    print("show which ratings cluster with each outcome. Overlapping ratings and")
    print("differences in project mix can contribute to the same pattern.")
    print("The lists rank percentage-point gaps and require at least five projects")
    print("with the rating in the high group.")


if __name__ == "__main__":
    main()
