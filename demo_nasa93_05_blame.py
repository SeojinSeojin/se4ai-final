"""Compare unusually effort-heavy and defect-heavy NASA93 projects."""

from pathlib import Path
from statistics import median, quantiles

import ezr
from demo_marketing_02_guess import NEIGHBORS
from demo_nasa93_02_guess import OUTCOMES, guess


LABELS = (
    "Familiarity with similar projects", "Development flexibility",
    "Architecture and risk resolution", "Team cohesion", "Process maturity",
    "Required reliability", "Database size rating", "Software complexity",
    "Required reuse", "Documentation needs", "Execution time constraint",
    "Memory constraint", "Platform volatility", "Analyst capability",
    "Programmer capability", "Personnel continuity", "Application experience",
    "Platform experience", "Language and tool experience", "Use of software tools",
    "Multisite development support", "Schedule rating",
)
RATINGS = dict(zip(("vl", "l", "n", "h", "vh", "xh"),
                   ("very low", "low", "nominal", "high", "very high", "extra high")))


def describe(table, first, second, size_at):
    sizes = [median(row[size_at] for row in group) for group in (first, second)]
    print(f"  Median project size was {sizes[0]:,.1f} vs {sizes[1]:,.1f} thousand lines.")
    print("  Ratings with the largest gaps in prevalence (first group vs second):")
    patterns = []
    for col, label in zip(table.x, LABELS, strict=True):
        candidates = []
        known = [[row for row in group if row[col.at] != "?"]
                 for group in (first, second)]
        if not all(known):
            continue
        for rating, matches in ezr.candidates(col, first + second):
            a, b = [sum(map(matches, group)) for group in known]
            if a + b < 5:
                continue
            gap = a / len(known[0]) - b / len(known[1])
            if gap > 0:
                candidates.append((gap, label, rating, a, len(known[0]), b, len(known[1])))
        if candidates:
            patterns.append(max(candidates))
    for _, label, rating, a, n, b, m in sorted(patterns, reverse=True)[:5]:
        print(f"    {label}, rated {RATINGS.get(rating, rating)} — "
              f"{a}/{n} ({a/n:.0%}) vs {b}/{m} ({b/m:.0%}).")


def main():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    table = ezr.Tbl(ezr.csv(str(path)))
    effort, defects = OUTCOMES
    size = "Kloc+"
    size_at, effort_at, defects_at = map(table.names.index, (size, effort, defects))
    sized = [row for row in table.rows if row[size_at] != "?" and row[size_at] > 0]
    effort_rows = [row for row in sized if row[effort_at] != "?"]

    print("What do the biggest apparent effort overruns have in common?")
    print("  NASA93 records actual staff-months. It has no approved budgets.")
    print(f"  For each of {len(effort_rows)} usable projects, the budget benchmark is "
          f"the average effort of the {NEIGHBORS} closest other projects, matched "
          "on code size and available project ratings.")
    overruns = []
    for row in effort_rows:
        inputs = [col.txt for col in table.x if row[col.at] != "?"] + [size]
        peers = [other for other in effort_rows if other is not row]
        estimate, _ = guess(table.names, peers, row, inputs, (effort,))
        overruns.append((row, row[effort_at] / estimate[len(inputs)] - 1))
    cutoff = quantiles([gap for _, gap in overruns], method="inclusive")[2]
    high = [(row, gap) for row, gap in overruns if gap >= cutoff and gap > 0]
    on_budget = [(row, gap) for row, gap in overruns if gap <= 0]
    for label, group in (("Biggest apparent overruns", high),
                         ("At or under benchmark", on_budget)):
        print(f"  {label} ({len(group)} projects) — median effort "
              f"{median(gap for _, gap in group):+.0%} relative to benchmark.")
    print(f"  The top-quarter cutoff was {cutoff:+.1%} relative to benchmark.")
    describe(table, [row for row, _ in high], [row for row, _ in on_budget], size_at)
    print("  The largest apparent overruns were concentrated in bigger projects. "
          "The peer average may underestimate effort for large projects when "
          "their closest available peers are smaller.")

    print("\nWhy do some projects have far more bugs per thousand lines?")
    densities = [(row, row[defects_at] / row[size_at]) for row in sized
                 if row[defects_at] != "?"]
    low, _, high = quantiles([rate for _, rate in densities], method="inclusive")
    groups = ([(row, rate) for row, rate in densities if rate >= high],
              [(row, rate) for row, rate in densities if rate <= low])
    print(f"  Among {len(densities)} usable projects, compare the highest and lowest "
          "quarters by recorded defects per thousand lines, including ties.")
    for label, group in zip(("High density", "Low density"), groups):
        print(f"  {label} ({len(group)} projects) — median "
              f"{median(rate for _, rate in group):.1f} defects per thousand lines.")
    describe(table, *([row for row, _ in group] for group in groups), size_at)
    print("  Low process maturity, tight memory and execution time constraints, "
          "and limited platform experience stood out in the high-density group. "
          "The ratings can overlap, and the data cannot establish what caused "
          "the difference or when the defects were found.")


if __name__ == "__main__":
    main()
