"""Compare NASA projects with unusually high effort or defect density."""

from collections import Counter
from statistics import median, quantiles

from demo_marketing_01_remember import read_moot
from demo_marketing_02_guess import nearest_examples
from demo_nasa93_01_remember import BUGS, DATA, EFFORT, SIZE


RATINGS = {
    "pmat": "Process maturity",
    "rely": "Required reliability",
    "data": "Database size rating",
    "cplx": "Product complexity",
    "time": "Execution-time constraint",
    "stor": "Memory constraint",
    "pvol": "Platform volatility",
    "acap": "Analyst capability",
    "pcap": "Programmer capability",
    "apex": "Application experience",
    "plex": "Platform experience",
    "ltex": "Language and tool experience",
    "tool": "Use of software tools",
    "sced": "Schedule pressure",
}
LEVELS = {
    "vl": "very low", "l": "low", "n": "nominal", "h": "high",
    "vh": "very high", "xh": "extra high",
}


def print_profile(high, reference):
    """Show the largest gaps for ratings shared by at least half the high group."""
    gaps = []
    for field, label in RATINGS.items():
        first, second = (Counter(row[field] for row in group if row[field])
                         for group in (high, reference))
        if not first or not second:
            continue
        for level, count in first.items():
            share = count / first.total()
            other_share = second[level] / second.total()
            if share >= 0.5 and share > other_share:
                detail = (f"{label} ({LEVELS.get(level, level)}) appeared in "
                          f"{count}/{first.total()} ({share:.0%}) vs "
                          f"{second[level]}/{second.total()} ({other_share:.0%}).")
                gaps.append((share - other_share, detail))

    if gaps:
        for _, detail in sorted(gaps, reverse=True)[:4]:
            print(f"  {detail}")
    else:
        print("  No recorded rating was both common and more frequent in the first group.")


def print_effort(rows):
    print("What do our biggest budget overruns have in common?")
    print("The file has no approved budgets. As a stand-in, use the median staff-months")
    print("of up to five other projects closest in code size at the same complexity.")
    ratios = []
    for row in rows:
        peers = [other for other in rows if other is not row and row["cplx"] is not None
                 and other["cplx"] == row["cplx"]]
        peers = nearest_examples(row, peers, (SIZE,), EFFORT)[:5]
        if row[EFFORT] is not None and len(peers) >= 3:
            budget = median(peer[EFFORT] for peer in peers)
            if budget > 0:
                ratios.append((row[EFFORT] / budget, row))

    overruns = [ratio for ratio, _ in ratios if ratio > 1]
    on_budget = [row for ratio, row in ratios if ratio <= 1]
    if len(overruns) < 2 or not on_budget:
        print("Too few projects had comparable staffing results.")
        return

    cutoff = quantiles(overruns, method="inclusive")[-1]
    worst = [row for ratio, row in ratios if ratio >= cutoff]
    print(f"Of {len(ratios)} projects with a benchmark, {len(worst)} fell in the highest")
    print(f"quarter of overruns, using {cutoff:.2f} times the benchmark as the cutoff.")
    print(f"Compare those {len(worst)} with {len(on_budget)} at or below their benchmark.")
    print_profile(worst, on_budget)


def print_defects(rows):
    print("\nWhy do some projects have far more bugs per 1,000 lines?")
    rates = [(row[BUGS] / row[SIZE], row) for row in rows if row[BUGS] is not None]
    if len(rates) < 2:
        print("Too few projects had recorded defect counts and code sizes.")
        return

    lower, _, upper = quantiles([rate for rate, _ in rates], method="inclusive")
    high = [(rate, row) for rate, row in rates if rate >= upper]
    low = [(rate, row) for rate, row in rates if rate <= lower]
    print(f"Across {len(rates)} projects, the highest quarter ({len(high)}) had a median of "
          f"{median(rate for rate, _ in high):.1f} recorded defects per 1,000 lines.")
    print(f"The lowest quarter ({len(low)}) had a median of "
          f"{median(rate for rate, _ in low):.1f}. Cutoff ties are included.")
    if lower < upper:
        print("Ratings more common in the highest quarter than in the lowest quarter")
        print_profile([row for _, row in high], [row for _, row in low])
    print("The ratings point to possible explanations. Project conditions can overlap,")
    print("and the records cannot establish causes or tell when the defects were found.")


def main():
    rows = [
        {field: value.strip() if isinstance(value, str) else value
         for field, value in row.items()}
        for _, row in read_moot(DATA) if row[SIZE] is not None and row[SIZE] > 0
    ]
    print_effort(rows)
    print_defects(rows)


if __name__ == "__main__":
    main()
