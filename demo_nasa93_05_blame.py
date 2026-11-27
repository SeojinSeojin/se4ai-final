"""Compare NASA projects with high effort overruns or high defect density."""

from collections import Counter
from statistics import median, quantiles

from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT, SIZE, customers
from demo_nasa93_03_certify import per_kloc
from demo_nasa93_04_flow import PEER_COUNT, estimates, profile

DRIVERS = {
    "prec": "Familiarity with this kind of project",
    "flex": "Development flexibility",
    "resl": "Architecture and risk resolution",
    "team": "Team cohesion",
    "pmat": "Process maturity",
    "rely": "Required reliability",
    "data": "Database size",
    "cplx": "Product complexity",
    "ruse": "Required reusability",
    "docu": "Documentation requirements",
    "time": "Execution time constraint",
    "stor": "Memory constraint",
    "pvol": "Platform volatility",
    "acap": "Analyst capability",
    "pcap": "Programmer capability",
    "pcon": "Personnel continuity",
    "apex": "Application experience",
    "plex": "Platform experience",
    "ltex": "Language and tool experience",
    "tool": "Use of software tools",
    "site": "Multisite development support",
    "sced": "Schedule rating",
}
RATINGS = dict(zip(("vl", "l", "n", "h", "vh", "xh"),
                   ("very low", "low", "nominal", "high", "very high", "extra high")))


def effort_ratio(project, rows):
    if per_kloc(project, EFFORT) is None:
        return None
    predictions, counts = estimates(profile(project), [row for row in rows if row is not project])
    budget, *_ = predictions
    if counts[0] == PEER_COUNT and budget > 0:
        return project[EFFORT] / budget
    return None


def show_ratings(high, comparison):
    contrasts = []
    for driver, label in DRIVERS.items():
        counts = [
            Counter(rating for row in group if (rating := (row[driver] or "").strip()) in RATINGS)
            for group in (high, comparison)
        ]
        first, second = counts
        n_first, n_second = (sum(count.values()) for count in counts)
        if min(n_first, n_second) < 5:
            continue
        gap, rating = max((first[r] / n_first - second[r] / n_second, r) for r in RATINGS)
        if gap > 0 and first[rating] >= 5:
            contrasts.append((gap, label, rating, first[rating], n_first, second[rating], n_second))

    for _, label, rating, a, n, b, m in sorted(contrasts, reverse=True)[:4]:
        print(f"  {label} rated {RATINGS[rating]} "
              f"({a}/{n}, {a/n:.0%}, versus {b}/{m}, {b/m:.0%})")
    if not contrasts:
        print("  Too few projects shared a rating more often in the high group.")


def main():
    rows = [row for _, row in customers(DATA)]
    ratios = [(row, ratio) for row in rows if (ratio := effort_ratio(row, rows)) is not None]
    print("1. What do the biggest staff-month overruns have in common?")
    print("The file has no approved budgets. The benchmark is the median staff-months")
    print(f"of the {PEER_COUNT} closest other projects by code size with the same complexity.")
    print(f"{len(ratios)} of {len(rows)} projects had actual effort and enough peers to compare.")
    if len(ratios) >= 2:
        cutoff = quantiles([ratio for _, ratio in ratios], method="inclusive")[2]
        overruns = [(row, ratio) for row, ratio in ratios if ratio >= cutoff and ratio > 1]
        within_budget = [row for row, ratio in ratios if ratio <= 1]
        if overruns and within_budget:
            typical = median(ratio for _, ratio in overruns)
            print(f"The biggest overruns were the upper quarter by actual-to-benchmark effort")
            print(f"(at least {cutoff:.2f}× benchmark here). The {len(overruns)} projects in this")
            print(f"group typically used {typical:.2f}× their benchmark. Compared with the")
            print(f"{len(within_budget)} projects at or below benchmark, these ratings were more common.")
            show_ratings([row for row, _ in overruns], within_budget)
        else:
            print("The benchmark comparison yielded too few groups to report differences.")

    else:
        print("Too few projects had enough comparable effort records.")

    print("\n2. Why do some projects have far more bugs per 1,000 lines?")
    rates = [(row, rate) for row in rows if (rate := per_kloc(row, DEFECTS)) is not None]
    if len(rates) >= 2:
        lower, _, upper = quantiles([rate for _, rate in rates], method="inclusive")
        if lower < upper:
            high = [row for row, rate in rates if rate >= upper]
            low = [row for row, rate in rates if rate <= lower]
            print(f"Of {len(rates)} projects with code size and bug counts, the upper quarter")
            print(f"({len(high)} projects) recorded {upper:.1f}+ bugs per 1,000 lines, versus")
            print(f"{lower:.1f} or fewer in the lower quarter ({len(low)} projects).")
            print("These ratings were more common in the high-bug group.")
            show_ratings(high, low)
        else:
            print("Bug rates are too similar to separate the upper and lower quarters.")
    else:
        print("Too few projects had both code size and bug counts.")
    print("\nThe ratings can occur together. These comparisons show associations, and the")
    print("records cannot establish which factors caused the overruns or defects.")


if __name__ == "__main__":
    main()
