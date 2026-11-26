"""Compare unusually labor-intensive and defect-dense NASA93 projects."""

import csv
import math
from pathlib import Path
from statistics import median, quantiles


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE = "Kloc+"
EFFORT = "Effort-"
DEFECTS = "Defects-"
PEER_COUNT = 10
RATINGS = {
    "vl": "very low", "l": "low", "n": "nominal", "h": "high",
    "vh": "very high", "xh": "extra high",
}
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
    "stor": "memory constraint",
    "pvol": "platform volatility",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "pcon": "staff continuity",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "use of software tools",
    "site": "support for multisite development",
    "sced": "schedule rating",
}


def load_projects():
    with DATA.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        columns = [name for name in reader.fieldnames if not name.endswith("X")]
        projects = []
        for row in reader:
            project = {}
            for name in columns:
                value = row[name].strip()
                if value in ("", "?"):
                    continue
                project[name] = float(value) if name[0].isupper() else value
            projects.append(project)
    drivers = [name for name in columns if name in DRIVERS]
    return projects, drivers


def effort_ratios(projects):
    eligible = [
        (math.log(project[SIZE]), project)
        for project in projects
        if project.get(SIZE, 0) > 0 and project.get(EFFORT, -1) >= 0
    ]
    results = []
    for index, (size, project) in enumerate(eligible):
        peers = sorted(
            (abs(size - other_size), other_index, other[EFFORT])
            for other_index, (other_size, other) in enumerate(eligible)
            if other_index != index
        )[:PEER_COUNT]
        if peers and (benchmark := median(effort for _, _, effort in peers)) > 0:
            results.append((project[EFFORT] / benchmark, project))
    return results


def show_patterns(focus, reference, drivers, focus_label, reference_label):
    patterns = []
    for driver in drivers:
        focus_values = [project[driver] for _, project in focus if driver in project]
        reference_values = [
            project[driver] for _, project in reference if driver in project
        ]
        if not focus_values or not reference_values:
            continue

        candidates = []
        for value in sorted(set(focus_values)):
            focus_count = focus_values.count(value)
            reference_count = reference_values.count(value)
            gap = focus_count / len(focus_values) - reference_count / len(reference_values)
            if focus_count >= 3 and gap > 0:
                candidates.append((gap, value, focus_count, reference_count))
        if candidates:
            gap, value, focus_count, reference_count = max(candidates)
            patterns.append((
                gap, driver, value, focus_count, len(focus_values),
                reference_count, len(reference_values),
            ))

    if not patterns:
        print("  No rating was more common in at least three projects in the first group.")
    for _, driver, value, count, total, ref_count, ref_total in sorted(
        patterns, reverse=True
    )[:4]:
        print(
            f"  {DRIVERS[driver].capitalize()} rated {RATINGS.get(value, value)} "
            f"({value}) appeared in {count}/{total} {focus_label} and "
            f"{ref_count}/{ref_total} {reference_label}."
        )


def main():
    projects, drivers = load_projects()
    print(f"NASA93 software review | {len(projects)} project records")
    print("\n1. What do the most labor-intensive projects have in common?")
    print("The file has no approved budgets. We use a historical effort benchmark")
    print("for each project, the median staff-months of the ten other projects")
    print("closest in relative code size.")
    ratios = effort_ratios(projects)
    if len(ratios) >= 4:
        upper = quantiles([ratio for ratio, _ in ratios], method="inclusive")[2]
        high = [(ratio, p) for ratio, p in ratios if ratio >= upper and ratio > 1]
        within = [(ratio, p) for ratio, p in ratios if ratio <= 1]
        if high and within:
            print(
                f"{len(high)} projects in the highest quarter above benchmark spent "
                f"a median of {median(r for r, _ in high):.2f} times their benchmark. "
                f"{len(within)} projects met or came in below theirs."
            )
            show_patterns(high, within, drivers, "high-effort projects",
                          "projects within benchmark")
        else:
            print("The benchmark did not yield two groups for comparison.")
    else:
        print("Too few projects have usable effort and size measurements.")

    print("\n2. What goes with more bugs per thousand lines?")
    densities = [
        (p[DEFECTS] / p[SIZE], p) for p in projects
        if p.get(SIZE, 0) > 0 and p.get(DEFECTS, -1) >= 0
    ]
    if len(densities) >= 4:
        low_cut, _, high_cut = quantiles(
            [rate for rate, _ in densities], method="inclusive"
        )
        if low_cut < high_cut:
            high = [(rate, p) for rate, p in densities if rate >= high_cut]
            low = [(rate, p) for rate, p in densities if rate <= low_cut]
            print(
                f"The highest quarter ({len(high)} projects) had a median of "
                f"{median(rate for rate, _ in high):.1f} recorded defects per thousand "
                f"lines. The lowest quarter ({len(low)} projects) had "
                f"{median(rate for rate, _ in low):.1f}."
            )
            show_patterns(high, low, drivers, "high-density projects",
                          "low-density projects")
        else:
            print("The middle half of projects have the same recorded defect density.")
    else:
        print("Too few projects have usable defect counts and sizes.")

    print("\nThese are historical associations. Ratings can move together, so the")
    print("comparisons cannot establish which factors caused the differences.")
    print("The file gives defect counts without saying when the bugs were found.")


if __name__ == "__main__":
    main()
