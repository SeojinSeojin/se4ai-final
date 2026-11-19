"""Compare project ratings for large effort overruns and high defect density."""

from collections import Counter
from statistics import median

from demo_nasa93_01_remember import DEFECTS, EFFORT, SIZE, read_projects
from demo_nasa93_04_flow import estimate

FACTORS = {
    "pmat": "Process maturity",
    "rely": "Required reliability",
    "data": "Database size rating",
    "cplx": "Product complexity",
    "time": "Execution-time pressure",
    "stor": "Memory constraints",
    "pvol": "Platform volatility",
    "acap": "Analyst capability",
    "pcap": "Programmer capability",
    "apex": "Application experience",
    "plex": "Platform experience",
    "ltex": "Language and tool experience",
    "tool": "Use of software tools",
    "sced": "Schedule rating",
}
RATINGS = dict(vl="very low", l="low", n="nominal", h="high",
               vh="very high", xh="extra high")


def show_differences(first, second, unit, format_score):
    """Compare medians and the largest increases in rating prevalence."""
    for label, group in (("First group", first), ("Comparison group", second)):
        print(f"  {label} ({len(group)} projects) had a median of "
              f"{format_score(median(score for score, _ in group))} {unit} "
              f"and a median size of {median(p[SIZE] for _, p in group):g} thousand lines.")

    differences = []
    for field, label in FACTORS.items():
        counts = [Counter(p[field] for _, p in group if p[field] is not None)
                  for group in (first, second)]
        a, b = counts
        n_a, n_b = map(sum_counts, counts)
        if not n_a or not n_b:
            continue
        gaps = [(a[rating] / n_a - b[rating] / n_b, rating)
                for rating in a if a[rating] >= 3]
        if gaps:
            gap, rating = max(gaps)
            if gap > 0:
                differences.append((gap, label, rating, a[rating], n_a, b[rating], n_b))

    print("Ratings with the largest increases in the first group (counts among known ratings)")
    for _, label, rating, a, n_a, b, n_b in sorted(differences, reverse=True)[:4]:
        print(f"  {label} rated {RATINGS.get(rating, rating)} in {a}/{n_a} vs {b}/{n_b} projects.")


def sum_counts(counts):
    return sum(counts.values())


def main():
    projects = [p for p in read_projects() if p[SIZE] is not None and p[SIZE] > 0]
    history = list(enumerate(projects))
    overruns = []
    for index, project in history:
        if project[EFFORT] is None:
            continue
        peers = [item for item in history if item[0] != index]
        budget, _ = estimate(peers, project[SIZE])
        if budget and budget[0] > 0:
            overruns.append((project[EFFORT] / budget[0] - 1, project))
    overruns.sort(key=lambda row: row[0])
    worst = [row for row in overruns if row[0] > 0][-(len(overruns) // 4 or 1):]
    on_budget = [row for row in overruns if row[0] <= 0]

    print("What do the biggest effort overruns have in common?")
    print("The file has no approved budgets. The stand-in is the median staff-months "
          "of the seven other projects closest in size with recorded effort.")
    print("The first group has the largest percentage overruns, up to a quarter of "
          "the scored projects. The comparison group met or came in under its estimate.")
    if worst and on_budget:
        show_differences(worst, on_budget, "relative to estimated effort", lambda score: f"{score:+.0%}")
        print("Complexity and tight memory or execution limits can add design and testing work, "
              "which a size-only estimate misses.")
    else:
        print("There are too few comparable projects to show both groups.")

    print("\nWhy do some projects have many more bugs per thousand lines?")
    density = sorted(((p[DEFECTS] / p[SIZE], p) for p in projects if p[DEFECTS] is not None),
                     key=lambda row: row[0])
    quarter = len(density) // 4
    if quarter:
        print("The first group has the highest recorded defect rates. "
              "The comparison group has the lowest. Each group is a quarter of the usable projects, rounded down.")
        show_differences(density[-quarter:], density[:quarter], "recorded defects per 1,000 lines",
                         lambda score: f"{score:.1f}")
        print("Less mature processes can leave defects undetected, and tight execution and "
              "memory limits can make the software harder to implement and test.")
    else:
        print("There are too few recorded defect rates to compare the highest and lowest groups.")
    print("These comparisons show historical associations. Project size, overlapping ratings "
          "and differences in defect reporting may contribute. The file does not identify "
          "which defects were present at shipment.")


if __name__ == "__main__":
    main()
