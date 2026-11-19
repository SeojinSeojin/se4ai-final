"""Compare the profiles of NASA projects with high effort and defect rates."""

from statistics import median, quantiles

import ezr
from demo_nasa93_04_flow import DATA, INPUTS, estimate
from demo_nasa93_02_guess import NEIGHBORS


DRIVERS = dict(
    prec="familiarity with similar projects", flex="development flexibility",
    resl="architecture and risk resolution", team="team cohesion", pmat="process maturity",
    rely="required reliability", data="database size", cplx="product complexity",
    ruse="required reusability", docu="documentation", time="execution-time constraint",
    stor="storage constraint", pvol="platform volatility", acap="analyst capability",
    pcap="programmer capability", pcon="personnel continuity", apex="application experience",
    plex="platform experience", ltex="language and tool experience", tool="software tool use",
    site="multisite development", sced="schedule constraint",
)
RATINGS = dict(vl="very low", l="low", n="nominal", h="high", vh="very high", xh="extra high")


def profile(table, first, second, size):
    """Print the largest differences in rating prevalence between the groups."""
    print(f"  Median delivery size {median(row[size] for row, _ in first):g} vs "
          f"{median(row[size] for row, _ in second):g} thousand lines.")
    left, right = (ezr.clone(table, [row for row, _ in group]) for group in (first, second))
    gaps = []
    for a, b in zip(left.x, right.x):
        if not isinstance(a, ezr.Sym) or not (a.n and b.n):
            continue
        for rating in sorted(a.has.keys() | b.has.keys()):
            count_a, count_b = a.has.get(rating, 0), b.has.get(rating, 0)
            gap = count_a / a.n - count_b / b.n
            gaps.append((abs(gap), a.txt, rating, count_a, a.n, count_b, b.n))

    print("  Ratings with the largest differences, first group vs second group")
    shown = set()
    for _, field, rating, count_a, n_a, count_b, n_b in sorted(gaps, reverse=True):
        if field in shown:
            continue
        print(f"  {DRIVERS[field].capitalize()} rated {RATINGS.get(rating, rating)} — "
              f"{count_a}/{n_a} ({count_a / n_a:.0%}) vs "
              f"{count_b}/{n_b} ({count_b / n_b:.0%}).")
        shown.add(field)
        if len(shown) == 3:
            break


def main():
    table = ezr.Tbl(ezr.csv(DATA))
    size, effort, defects = (table.names.index(name) for name in ("Kloc+", "Effort-", "Defects-"))
    sized = [row for row in table.rows if row[size] != "?" and row[size] > 0]

    print("1. What do the projects furthest over their effort benchmark have in common?")
    print(f"The archive has actual effort only. For each project, the stand-in budget is "
          f"the average effort of up to {NEIGHBORS} other projects closest in code size.")
    effort_rows = [row for row in sized if row[effort] != "?"]
    ratios = []
    for row in effort_rows:
        peers = [peer for peer in effort_rows if peer is not row]
        expected, = estimate(table.names, peers, row, INPUTS, ("Effort-",))
        if expected and expected > 0:
            ratios.append((row, row[effort] / expected))

    cutoff = quantiles([ratio for _, ratio in ratios], method="inclusive")[-1]
    high = [(row, ratio) for row, ratio in ratios if ratio >= cutoff and ratio > 1]
    within = [(row, ratio) for row, ratio in ratios if ratio <= 1]
    print(f"The largest overruns ({len(high)} projects) used at least {cutoff:.2f} times "
          f"their benchmark. The comparison group ({len(within)} projects) used their "
          "benchmark or less. Projects between the two groups are omitted.")
    profile(table, high, within, size)
    print("The projects furthest over the benchmark tended to be larger, with tighter "
          "execution-time and storage limits and more very-high or extra-high complexity ratings.")

    print("\n2. What distinguishes projects with far more bugs per thousand lines?")
    # Divide by Kloc directly since the archive already measures size in thousands.
    densities = [(row, row[defects] / row[size]) for row in sized if row[defects] != "?"]
    low_cut, _, high_cut = quantiles([rate for _, rate in densities], method="inclusive")
    high = [(row, rate) for row, rate in densities if rate >= high_cut]
    low = [(row, rate) for row, rate in densities if rate <= low_cut]
    print(f"The upper quarter ({len(high)} projects) recorded at least {high_cut:.1f} "
          f"defects per thousand lines. The lower quarter ({len(low)} projects) "
          f"recorded at most {low_cut:.1f}. Both groups include ties.")
    profile(table, high, low, size)
    print("Higher defect rates went with tighter storage and execution-time limits and "
          "more low or very-low platform experience ratings. Project size and "
          "other ratings can vary together, and the archive cannot establish what caused "
          "the gap or how many defects escaped to users.")


if __name__ == "__main__":
    main()
