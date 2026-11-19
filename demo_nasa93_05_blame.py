"""Compare NASA projects by effort against a benchmark and by defect density."""

from collections import Counter
from statistics import median, quantiles

from demo_marketing_02_guess import find_neighbors
from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT, SIZE, load_moot
from demo_nasa93_04_flow import NEIGHBORS

FACTORS = {
    "prec": "Familiarity with similar projects",
    "flex": "Development flexibility",
    "resl": "Architecture and risk resolution",
    "team": "Team cohesion",
    "pmat": "Process maturity",
    "rely": "Required software reliability",
    "data": "Database size relative to code size",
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
    "site": "Multisite development rating",
    "sced": "Schedule rating",
}
RATINGS = dict(zip(("vl", "l", "n", "h", "vh", "xh"),
                   ("very low", "low", "nominal", "high", "very high", "extra high")))


def show_differences(selected, comparison):
    """Print the largest positive share gap per rating field."""
    differences = []
    for key, label in FACTORS.items():
        first, second = (
            Counter(row[key].strip() for row in group
                    if key in row and row[key].strip() in RATINGS)
            for group in (selected, comparison)
        )
        n_first, n_second = sum(first.values()), sum(second.values())
        if not n_first or not n_second:
            continue
        gap, grade = max((count / n_first - second[grade] / n_second, grade)
                         for grade, count in first.items())
        if gap > 0:
            rating = "compressed" if (key, grade) == ("sced", "l") else RATINGS[grade]
            differences.append((gap, label, rating, first[grade], n_first,
                                second[grade], n_second))

    print("Most overrepresented ratings, with counts among projects with known ratings:")
    for _, label, rating, a, n_a, b, n_b in sorted(differences, reverse=True)[:4]:
        print(f"- {label} rated {rating} — {a}/{n_a} ({a / n_a:.0%}) "
              f"vs {b}/{n_b} ({b / n_b:.0%}).")
    if not differences:
        print("No rating was more common in the selected group.")


def main():
    rows = [row for _, row in load_moot(DATA) if row.get(SIZE, 0) > 0]

    print("What do the most over-budget projects have in common?")
    print("Approved budgets are unavailable. For each project, the budget benchmark is")
    print(f"the median staff-months of the {NEIGHBORS} other projects closest in code size.")
    effort_rows = [row for row in rows if EFFORT in row]
    scores = []
    for row in effort_rows:
        peers = [other for other in effort_rows if other is not row]
        if peers:
            matches = find_neighbors(peers, (SIZE,), neighbors=NEIGHBORS)(row)
            budget = median(match[EFFORT] for match in matches)
            if budget > 0:
                scores.append((row[EFFORT] / budget, row))

    over = [ratio for ratio, _ in scores if ratio > 1]
    on_budget = [row for ratio, row in scores if ratio <= 1]
    if len(over) >= 2 and on_budget:
        cutoff = quantiles(over, method="inclusive")[2]
        worst = [(ratio, row) for ratio, row in scores if ratio >= cutoff]
        print(f"The worst quarter of the {len(over)} above-benchmark projects, including ties,")
        print(f"used at least {cutoff:.2f} times their benchmark "
              f"(median {median(ratio for ratio, _ in worst):.2f} times).")
        print(f"Comparing those {len(worst)} projects with the {len(on_budget)} at or below benchmark.")
        show_differences([row for _, row in worst], on_budget)
    else:
        print("Too few projects in the two groups for a comparison.")

    print("\nWhy do some projects have far more bugs per 1,000 lines?")
    density = [(row[DEFECTS] / row[SIZE], row) for row in rows if DEFECTS in row]
    if len(density) < 2:
        print("Too few projects have both code size and defect counts.")
        return
    cutoff = quantiles([rate for rate, _ in density], method="inclusive")[2]
    high = [(rate, row) for rate, row in density if rate >= cutoff]
    rest = [(rate, row) for rate, row in density if rate < cutoff]
    if not rest:
        print("The defect rates do not separate into two groups at the upper-quarter cutoff.")
        return

    print(f"The upper quarter, including ties, had at least {cutoff:.1f} recorded defects "
          "per 1,000 lines.")
    print(f"Median defects per 1,000 lines were {median(rate for rate, _ in high):.1f} "
          f"for these {len(high)} projects and {median(rate for rate, _ in rest):.1f} "
          f"for the other {len(rest)}.")
    show_differences([row for _, row in high], [row for _, row in rest])
    print("These ratings can overlap, and the comparisons cannot isolate individual causes.")
    print("The counts capture recorded defects. The data do not say which bugs reached users.")


if __name__ == "__main__":
    main()
