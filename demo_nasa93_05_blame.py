"""Compare NASA93 projects with high effort gaps and high expected defect rates."""

from collections import Counter
from statistics import median, quantiles

from demo_marketing_02_guess import similar_customers
from demo_nasa93_01_remember import read_projects


RATINGS = {
    "pmat": "Process maturity",
    "rely": "Required reliability",
    "data": "Database size relative to code size",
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
    "sced": "Schedule rating",
}
LEVELS = dict(vl="very low", l="low", n="nominal", h="high", vh="very high", xh="extra high")


def effort_gaps(projects):
    """Compare each project's effort with the median of its closest size peers."""
    rows = [row for row in projects if row["Effort"] is not None]
    for row in rows:
        peers, = similar_customers(
            [peer for peer in rows if peer is not row], [row], ("Kloc",), 10
        )
        if peers:
            benchmark = median(peer["Effort"] for peer in peers)
            if benchmark > 0:
                yield row, row["Effort"] / benchmark - 1


def show_ratings(high, reference):
    differences = []
    for column, label in RATINGS.items():
        counts = [
            Counter(row[column].strip() for row, _ in group if row[column] is not None)
            for group in (high, reference)
        ]
        first, second = counts
        n_first, n_second = sum(first.values()), sum(second.values())
        if not n_first or not n_second:
            continue
        matches = [
            (count / n_first - second[level] / n_second, level, count, second[level])
            for level, count in first.items() if count >= 3
        ]
        if matches:
            gap, level, count, other = max(matches)
            if gap > 0:
                differences.append((gap, label, level, count, n_first, other, n_second))

    print("  Ratings most overrepresented in the high group (high group vs. comparison):")
    for _, label, level, count, total, other, other_total in sorted(
        differences, reverse=True
    )[:3]:
        print(f"    {label} rated {LEVELS.get(level, level)} — "
              f"{count}/{total} ({count / total:.0%}) vs. "
              f"{other}/{other_total} ({other / other_total:.0%}).")
    if not differences:
        print("    No overrepresented rating occurred in at least three high-group projects.")


def main():
    projects = [row for row in read_projects() if row["Kloc"] is not None and row["Kloc"] > 0]

    print("What do projects furthest over their effort benchmark have in common?")
    print("  Approved budgets are unavailable. The benchmark is the median staff-months")
    print("  from up to 10 other projects closest in delivered code size.")
    gaps = list(effort_gaps(projects))
    if len(gaps) >= 2:
        cutoff = quantiles([gap for _, gap in gaps], method="inclusive")[2]
        high = [(row, gap) for row, gap in gaps if gap >= cutoff and gap > 0]
        reference = [(row, gap) for row, gap in gaps if gap <= 0]
        if high and reference:
            print(f"  The top quarter ({len(high)} projects, including ties) used at least "
                  f"{cutoff:.0%} more effort than their benchmark.")
            print(f"  The comparison group has {len(reference)} projects at or below benchmark.")
            show_ratings(high, reference)
        else:
            print("  There are too few projects on either side of the benchmark to compare.")

    print("\nWhat stands out in projects with more expected bugs per thousand lines?")
    print("  JPL supplied expected defect counts. The records cannot establish why")
    print("  projects ship with different bug rates.")
    rates = [(row, row["Defects"] / row["Kloc"])
             for row in projects if row["Defects"] is not None]
    if len(rates) >= 2:
        low, _, high_cutoff = quantiles([rate for _, rate in rates], method="inclusive")
        if low < high_cutoff:
            high = [(row, rate) for row, rate in rates if rate >= high_cutoff]
            reference = [(row, rate) for row, rate in rates if rate <= low]
            print(f"  The top quarter ({len(high)} projects) had a median of "
                  f"{median(rate for _, rate in high):.1f} expected bugs per thousand lines.")
            print(f"  The bottom quarter ({len(reference)} projects) had a median of "
                  f"{median(rate for _, rate in reference):.1f}. Cutoffs include ties.")
            show_ratings(high, reference)

    print("\nThese ratings are historical associations. Several may occur on the same projects.")


if __name__ == "__main__":
    main()
