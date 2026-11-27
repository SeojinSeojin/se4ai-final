"""Compare the profiles of high-effort and high-defect-density NASA projects."""

from collections import Counter
from statistics import median, quantiles

from demo_marketing_02_guess import NEIGHBORS, make_neighbor_finder
from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT, SIZE, read_moot

RATINGS = {
    "prec": "precedent for similar work", "flex": "development flexibility",
    "resl": "architecture and risk resolution", "team": "team cohesion",
    "pmat": "process maturity", "rely": "required reliability",
    "data": "database size rating", "cplx": "product complexity",
    "ruse": "required reusability", "docu": "documentation needs",
    "time": "execution-time constraint", "stor": "memory constraint",
    "pvol": "platform volatility", "acap": "analyst capability",
    "pcap": "programmer capability", "pcon": "staff continuity",
    "apex": "application experience", "plex": "platform experience",
    "ltex": "language and tool experience", "tool": "software tool support",
    "site": "multisite development support", "sced": "schedule allowance",
}
LEVELS = dict(vl="very low", l="low", n="nominal", h="high",
              vh="very high", xh="extra high")


def describe(first, second):
    """Show the rating with the largest positive prevalence gap per factor."""
    gaps = []
    for key, label in RATINGS.items():
        counts = [
            Counter(row[key].strip() for row in group if row[key] is not None)
            for group in (first, second)
        ]
        left, right = counts
        n_left, n_right = map(sum, (left.values(), right.values()))
        if not n_left or not n_right:
            continue
        candidates = [
            (count / n_left - right[level] / n_right, label, level, count,
             n_left, right[level], n_right)
            for level, count in left.items() if count >= 3
        ]
        if candidates:
            gaps.append(max(candidates))
    for gap, label, level, count, total, other, other_total in sorted(gaps, reverse=True)[:4]:
        if gap > 0:
            print(f"- {LEVELS.get(level, level).capitalize()} {label} appeared in "
                  f"{count}/{total} vs {other}/{other_total} projects "
                  f"({count / total:.0%} vs {other / other_total:.0%}).")


def main():
    projects = [
        dict(row, record=record)
        for record, row in enumerate(read_moot(DATA), start=1)
        if row[SIZE] is not None and row[SIZE] > 0
    ]
    effort = [row for row in projects if row[EFFORT] is not None]
    for row in effort:
        peers = [peer for peer in effort if peer is not row]
        find = make_neighbor_finder(peers, (SIZE,), EFFORT)
        budget = median(value for _, _, value in find(row))
        row["effort_ratio"] = row[EFFORT] / budget

    cutoff = max(1.2, quantiles([row["effort_ratio"] for row in effort],
                                method="inclusive")[2])
    over = [row for row in effort if row["effort_ratio"] >= cutoff and row["effort_ratio"] > 1.2]
    on = [row for row in effort if 0.8 <= row["effort_ratio"] <= 1.2]

    print("What do the biggest apparent budget overruns have in common?")
    print(f"Approved budgets are unavailable. The benchmark is the median effort of the "
          f"{NEIGHBORS} other projects closest in code size.")
    print(f"Comparing {len(over)} projects in the upper quarter of effort relative to "
          f"benchmark (at least {cutoff:.0%} of benchmark and more than 120%) "
          f"with {len(on)} projects within 20% of benchmark.")
    print(f"The two groups used a median of "
          f"{median(row['effort_ratio'] for row in over):.0%} vs "
          f"{median(row['effort_ratio'] for row in on):.0%} of benchmark effort.")
    describe(over, on)

    print("\nWhat distinguishes projects with the highest estimated bug density?")
    defects = [dict(row, density=row[DEFECTS] / row[SIZE])
               for row in projects if row[DEFECTS] is not None]
    low_cutoff, _, high_cutoff = quantiles([row["density"] for row in defects],
                                           method="inclusive")
    high = [row for row in defects if row["density"] >= high_cutoff]
    low = [row for row in defects if row["density"] <= low_cutoff]
    print(f"Comparing the top quarter ({len(high)} projects, {high_cutoff:.1f} or more) "
          f"with the bottom quarter ({len(low)} projects, {low_cutoff:.1f} or fewer) "
          "in estimated defects per thousand lines of code.")
    print(f"Median density was {median(row['density'] for row in high):.1f} vs "
          f"{median(row['density'] for row in low):.1f} defects per thousand lines. "
          f"Median code size was {median(row[SIZE] for row in high):.1f} vs "
          f"{median(row[SIZE] for row in low):.1f} thousand lines.")
    describe(high, low)
    print("These are expert defect estimates. The records cannot tell us how many bugs "
          "shipped. The largest rating gaps in both comparisons show associations, "
          "and project ratings may move together.")


if __name__ == "__main__":
    main()
