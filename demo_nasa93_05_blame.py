"""Contrast NASA project ratings across budget and defect-density groups."""

from collections import Counter
from statistics import median, quantiles

from demo_marketing_03_certify import compare
from demo_nasa93_02_guess import BUGS, DATA, EFFORT, SIZE, estimate, read_customers


FACTORS = {
    "prec": "Familiarity with similar projects", "flex": "Development flexibility",
    "resl": "Architecture and risk resolution", "team": "Team cohesion",
    "pmat": "Process maturity", "rely": "Required software reliability",
    "data": "Database size", "cplx": "Product complexity", "ruse": "Required reuse",
    "docu": "Documentation requirements", "time": "Execution-time constraint",
    "stor": "Memory constraint", "pvol": "Platform volatility",
    "acap": "Analyst capability", "pcap": "Programmer capability",
    "pcon": "Personnel continuity", "apex": "Application experience",
    "plex": "Platform experience", "ltex": "Language and tool experience",
    "tool": "Use of software tools", "site": "Multisite development",
    "sced": "Required schedule",
}
RATINGS = {
    "vl": "very low", "l": "low", "n": "nominal", "h": "high",
    "vh": "very high", "xh": "extra high",
}


def profile(first, second):
    if not first or not second:
        print("Too few projects to compare the two groups.")
        return

    findings = []
    for column, label in FACTORS.items():
        known = [(group, row[column]) for group, rows in ((True, first), (False, second))
                 for row in rows if row.get(column) is not None]
        counts = Counter(value for _, value in known)
        for level, count in counts.items():
            if count < 5 or len(known) - count < 5:
                continue
            result = compare(
                known, lambda item: item[0], lambda item: item[1] == level
            )
            if result is not None:
                a, b, n_a, n_b, p = result
                findings.append((p, abs(a - b), label, level, a, b, n_a, n_b))

    if not findings:
        print("Too few comparable ratings to find a pattern.")
        return

    print("Standout ratings, with the most unusual gaps under random group assignment first:")
    shown = set()
    for p, _, label, level, a, b, n_a, n_b in sorted(
        findings, key=lambda finding: (finding[0], -finding[1])
    ):
        if label in shown:
            continue
        shown.add(label)
        evidence = "clear gap" if p <= 0.05 / len(findings) else "tentative gap"
        print(f"  {label} rated {RATINGS.get(level, level)} "
              f"({a:.0%} of {n_a} vs {b:.0%} of {n_b}; {evidence}).")
        if len(shown) == 4:
            break
    print("Evidence labels account for the number of ratings compared.")


def budget(rows):
    print("1. What do the most over-budget projects have in common?")
    print("Approved budgets are unavailable. The benchmark averages staff-months")
    print("for up to 25 other projects closest in code size.")
    effort = [row for row in rows if row[EFFORT] is not None]
    scored = []
    for row in effort:
        expected = estimate([other for other in effort if other is not row], row, (SIZE,), EFFORT)
        if expected is not None and expected > 0:
            scored.append((row[EFFORT] / expected, row))
    if len(scored) < 2:
        print("Too few projects to estimate budget gaps.")
        return

    upper = quantiles([ratio for ratio, _ in scored], method="inclusive")[2]
    over = [(ratio, row) for ratio, row in scored if ratio > 1 and ratio >= upper]
    within = [(ratio, row) for ratio, row in scored if ratio <= 1]
    if over and within:
        print(f"Comparing {len(over)} projects in the top quarter of effort relative to benchmark")
        print(f"with {len(within)} at or below benchmark, out of {len(scored)} scored projects.")
        print(f"Median effort was {median(ratio for ratio, _ in over):.2f} times benchmark")
        print(f"in the highest group and {median(ratio for ratio, _ in within):.2f} times in the other group.")
    profile([row for _, row in over], [row for _, row in within])


def defects(rows):
    print("\n2. Why do some projects have far more bugs per 1,000 lines?")
    scored = [(row[BUGS] / row[SIZE], row) for row in rows if row[BUGS] is not None]
    if len(scored) < 2:
        print("Too few projects to compare bug rates.")
        return

    lower, _, upper = quantiles([rate for rate, _ in scored], method="inclusive")
    if lower == upper:
        print("The quartile cutoffs coincide, so they cannot define distinct groups.")
        return
    high = [row for rate, row in scored if rate >= upper]
    low = [row for rate, row in scored if rate <= lower]
    print(f"Among {len(scored)} projects with usable data, the highest quarter had")
    print(f"{upper:.1f} or more recorded bugs per 1,000 lines ({len(high)} projects),")
    print(f"versus {lower:.1f} or fewer in the lowest quarter ({len(low)} projects).")
    profile(high, low)
    print("The dataset does not track which bugs were still present at release.")


def main():
    rows = [
        {key: value.strip() if isinstance(value, str) else value for key, value in row.items()}
        for _, row in read_customers(DATA)
        if row[SIZE] is not None and row[SIZE] > 0
    ]
    budget(rows)
    defects(rows)
    print("\nBoth comparisons show historical associations. Other project differences")
    print("could account for the gaps.")


if __name__ == "__main__":
    main()
