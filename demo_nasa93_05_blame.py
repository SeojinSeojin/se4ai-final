"""Compare project ratings against effort benchmarks and recorded defect density."""

from collections import Counter
from statistics import median, quantiles

from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT, SIZE, load_customers
from demo_nasa93_02_guess import estimate


FACTORS = {
    "prec": "Familiarity with this kind of project",
    "flex": "Development flexibility",
    "resl": "Architecture and risk resolution",
    "team": "Team cohesion",
    "pmat": "Process maturity",
    "rely": "Required software reliability",
    "data": "Database size",
    "cplx": "Product complexity",
    "ruse": "Required reusability",
    "docu": "Documentation requirements",
    "time": "Execution-time constraint",
    "stor": "Memory constraint",
    "pvol": "Platform volatility",
    "acap": "Analyst capability",
    "pcap": "Programmer capability",
    "pcon": "Personnel continuity",
    "apex": "Application experience",
    "plex": "Platform experience",
    "ltex": "Language and tool experience",
    "tool": "Use of software tools",
    "site": "Multisite development",
    "sced": "Schedule rating",
}
RATINGS = {
    "vl": "very low", "l": "low", "n": "nominal", "h": "high",
    "vh": "very high", "xh": "extra high",
}


def print_rating_gaps(first, second, first_label, second_label):
    """Show the largest gaps in rating frequency, one rating per factor."""
    print(f"Ratings most overrepresented in {first_label} compared with {second_label}")
    gaps = []
    for field, label in FACTORS.items():
        counts = [
            Counter(row[field] for row in group if row[field] is not None)
            for group in (first, second)
        ]
        a, b = counts
        n_a, n_b = sum(a.values()), sum(b.values())
        if min(n_a, n_b) < 5:
            continue
        gap, rating = max(
            (a[level] / n_a - b[level] / n_b, level) for level in a
        )
        if gap > 0 and a[rating] >= 5:
            gaps.append((gap, f"  {label} rated {RATINGS.get(rating, rating)} appears in "
                              f"{a[rating]}/{n_a} vs {b[rating]}/{n_b} projects."))
    for _, line in sorted(gaps, reverse=True)[:4]:
        print(line)
    if not gaps:
        print("  No rating was more common and appeared in at least five projects in the first group.")


def budget_profile(projects):
    print("What do the projects furthest over their effort benchmark have in common?")
    print("The file has no approved budgets. The benchmark is the median staff-months")
    print("of the five other projects closest in size, using the earlier estimator.")
    eligible = [row for row in projects if row[SIZE] and row[SIZE] > 0
                and row[EFFORT] is not None]
    scored = []
    for row in eligible:
        peers = estimate([other for other in eligible if other is not row], row[SIZE], EFFORT)
        if len(peers) == 5 and (benchmark := median(peers)) > 0:
            scored.append((row[EFFORT] / benchmark, row))
    if len(scored) < 2:
        print("Too few projects have comparable effort records.")
        return
    cutoff = quantiles([ratio for ratio, _ in scored], method="inclusive")[2]
    over = [row for ratio, row in scored if ratio >= cutoff and ratio > 1]
    within = [row for ratio, row in scored if ratio <= 1]
    print(f"Of {len(scored)} scored projects, {len(over)} were in the top quarter and")
    print(f"above benchmark (top-quarter cutoff {cutoff:.2f} times benchmark).")
    print(f"{len(within)} were at or below benchmark.")
    print_rating_gaps(over, within, "the largest overruns", "projects within benchmark")


def defect_profile(projects):
    print("\nWhat distinguishes projects with far more bugs per thousand lines?")
    scored = [(row[DEFECTS] / row[SIZE], row) for row in projects
              if row[SIZE] and row[SIZE] > 0 and row[DEFECTS] is not None]
    if len(scored) < 2:
        print("Too few projects have both code size and defect counts.")
        return
    cutoff = quantiles([rate for rate, _ in scored], method="inclusive")[2]
    high = [(rate, row) for rate, row in scored if rate >= cutoff]
    rest = [(rate, row) for rate, row in scored if rate < cutoff]
    if not rest:
        print("All usable projects have the same recorded defect rate.")
        return
    print(f"The top quarter (including ties) starts at {cutoff:.1f} recorded defects per")
    print(f"1,000 lines. Its median was {median(rate for rate, _ in high):.1f} ({len(high)} projects),")
    print(f"versus {median(rate for rate, _ in rest):.1f} for the other {len(rest)} projects.")
    print_rating_gaps([row for _, row in high], [row for _, row in rest],
                      "high-defect projects", "the rest")


def main():
    projects = [
        {field: (value.strip() if value.strip() not in ("", "?") else None)
         if isinstance(value, str) else value for field, value in row.items()}
        for _, row in load_customers(DATA)
    ]
    budget_profile(projects)
    defect_profile(projects)
    print("\nThese are historical associations. Ratings can move together, and the file")
    print("does not establish what caused overruns or when the defects were found.")


if __name__ == "__main__":
    main()
