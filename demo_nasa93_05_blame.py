"""Compare unusually effort-heavy and defect-dense NASA93 projects with peers."""

import csv
from statistics import median, quantiles

from demo_nasa93_01_remember import DATA, load_projects
from demo_nasa93_02_guess import similar_projects
from demo_nasa93_04_flow import estimates


RATINGS = {
    "pmat": "Process maturity",
    "rely": "Required reliability",
    "data": "Database size",
    "cplx": "Product complexity",
    "time": "Execution-time constraint",
    "stor": "Memory constraint",
    "pvol": "Platform volatility",
    "acap": "Analyst capability",
    "pcap": "Programmer capability",
    "apex": "Application experience",
    "plex": "Platform experience",
    "ltex": "Language and tool experience",
    "tool": "Software tool support",
    "sced": "Schedule rating",
}
LEVELS = {
    "vl": "very low", "l": "low", "n": "nominal", "h": "high",
    "vh": "very high", "xh": "extra high",
}


def show_patterns(first, second, ratings, exclude=()):
    differences = []
    for field, label in RATINGS.items():
        if field in exclude:
            continue
        groups = [
            [ratings[project_id][field].strip() for project_id, _ in group]
            for group in (first, second)
        ]
        known = [[value for value in group if value in LEVELS] for group in groups]
        if not all(known):
            continue
        for level, description in LEVELS.items():
            a, b = (group.count(level) for group in known)
            gap = a / len(known[0]) - b / len(known[1])
            if a >= 3 and gap > 0:
                wording = "compressed" if field == "sced" and level == "l" else description
                differences.append((gap, label, wording, a, b, *map(len, known)))

    shown = set()
    for _, label, level, a, b, na, nb in sorted(differences, reverse=True):
        if label in shown:
            continue
        print(f"  {label} rated {level}: {a}/{na} ({a / na:.0%}) vs. "
              f"{b}/{nb} ({b / nb:.0%}).")
        shown.add(label)
        if len(shown) == 4:
            break
    if not shown:
        print("  No rating met the reporting threshold.")


def main():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        ratings = {row["idX"].strip(): row for row in csv.DictReader(source)}
    projects = [row for row in load_projects() if row[1] is not None and row[1] > 0]

    effort_ratios = []
    bug_rates = []
    for project_id, size, effort, bugs, complexity in projects:
        if effort is not None and complexity not in {"", "?"}:
            history = [row for row in projects if row[0] != project_id]
            forecast = estimates(similar_projects(size, complexity, history))
            if forecast and forecast[0] > 0:
                effort_ratios.append((project_id, effort / forecast[0]))
        if bugs is not None:
            bug_rates.append((project_id, bugs / size))

    print("1. What do the most over-budget projects have in common?")
    print("Approved budgets are unavailable. The benchmark is the median effort of up "
          "to five other projects with the same complexity and closest proportional size.")
    cutoff = quantiles([ratio for _, ratio in effort_ratios], method="inclusive")[2]
    over = [(pid, ratio) for pid, ratio in effort_ratios if ratio >= cutoff and ratio > 1]
    within = [(pid, ratio) for pid, ratio in effort_ratios if ratio <= 1]
    print(f"Of {len(effort_ratios)} projects with a benchmark, {len(over)} fell in the "
          f"top quarter of effort ratios (including ties) and exceeded the benchmark. "
          f"{len(within)} met or beat their benchmark.")
    print(f"The high-effort group used a median of {median(r for _, r in over):.2f} times "
          "its benchmark. The ratings most overrepresented in that group were")
    show_patterns(over, within, ratings, exclude=("cplx",))

    print("\n2. Why do some projects have more bugs per thousand lines?")
    cutoff = quantiles([rate for _, rate in bug_rates], method="inclusive")[2]
    dense = [(pid, rate) for pid, rate in bug_rates if rate >= cutoff]
    others = [(pid, rate) for pid, rate in bug_rates if rate < cutoff]
    print(f"{len(dense)} of {len(bug_rates)} projects had at least {cutoff:.1f} recorded "
          "defects per 1,000 lines, the top-quarter cutoff.")
    print(f"Their median was {median(r for _, r in dense):.1f} defects per 1,000 lines "
          f"versus {median(r for _, r in others):.1f} for the others.")
    print("These ratings were most overrepresented in the high-defect group")
    show_patterns(dense, others, ratings)

    print("\nRating comparisons use projects with known values and show ratings that "
          "occurred in at least three projects in the first group. These historical "
          "patterns can flag projects for review. They cannot establish what caused "
          "the extra effort or defects, or when the recorded defects were found.")


if __name__ == "__main__":
    main()
