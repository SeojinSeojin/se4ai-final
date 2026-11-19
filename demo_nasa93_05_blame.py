"""Compare historical effort against a size benchmark and examine defect density."""

from collections import Counter
from statistics import median

import ezr
from demo_marketing_02_guess import NEIGHBORS, fit, guess
from demo_nasa93_01_remember import FACTORS, RATINGS


LABELS = {
    **FACTORS,
    "prec": "familiarity with similar projects", "flex": "development flexibility",
    "resl": "architecture and risk resolution", "team": "team cohesion",
    "pmat": "process maturity", "ruse": "required reuse",
    "docu": "documentation requirements", "time": "execution time constraints",
    "stor": "memory constraints", "pvol": "platform volatility",
    "acap": "analyst capability", "pcap": "programmer capability",
    "pcon": "personnel continuity", "plex": "platform experience",
    "ltex": "language and tool experience", "tool": "software tool use",
    "site": "multisite collaboration", "sced": "schedule allowance",
}
LEVELS = {**RATINGS, "vl": "very low", "l": "low", "vh": "very high", "xh": "extra high"}


def describe(projects, high, low, high_label, low_label, format_score):
    print(f"  {high_label} ({len(high)} projects) had a median of "
          f"{format_score(median(score for score, _ in high))}. "
          f"{low_label} ({len(low)} projects) had a median of "
          f"{format_score(median(score for score, _ in low))}.")
    print(f"  Ratings more common in the {high_label.lower()} group:")
    contrasts = []
    for col in projects.x:
        a, b = (Counter(row[col.at] for _, row in group if row[col.at] != "?")
                for group in (high, low))
        na, nb = sum(a.values()), sum(b.values())
        if na and nb:
            for rating, count in a.items():
                gap = count / na - b[rating] / nb
                if gap > 0:
                    contrasts.append((gap, col.txt, rating, count, na, b[rating], nb))
    shown = set()
    for _, factor, rating, a, na, b, nb in sorted(contrasts, reverse=True):
        if factor in shown:
            continue
        print(f"    {LEVELS.get(rating, rating).capitalize()} {LABELS[factor]} — "
              f"{a}/{na} vs. {b}/{nb} ({a / na:.0%} vs. {b / nb:.0%}).")
        shown.add(factor)
        if len(shown) == 3:
            break


def main():
    projects = ezr.Tbl(ezr.csv("data/nasa93dem.csv"))
    size, effort, defects = map(projects.names.index, ("Kloc+", "Effort-", "Defects-"))
    comparable = [row for row in projects.rows
                  if row[size] != "?" and row[size] > 0 and row[effort] != "?"]

    print("What do the most over-budget projects have in common?")
    print("  Approved budgets are unavailable. As a stand-in, each project's budget is the")
    print(f"  average effort of the {NEIGHBORS} other projects closest in delivered code size.")
    overruns, on_budget = [], []
    for index, row in enumerate(comparable):
        # Use delivered size as the only input to the historical effort benchmark.
        history = ([other[size], other[effort]]
                   for other in comparable[:index] + comparable[index + 1:])
        model = fit(("Kloc", "Effort-"), history, ("Kloc",), ("Effort-",))
        expected, = guess(model, [row[size]])
        overrun = 100 * (row[effort] / expected - 1)
        (overruns if overrun > 0 else on_budget).append((overrun, row))
    worst = sorted(overruns, key=lambda item: item[0], reverse=True)[:len(comparable) // 4]
    describe(projects, worst, on_budget, "Largest relative overruns",
             "Projects at or below benchmark",
             lambda score: f"{abs(score):.1f}% {'above' if score > 0 else 'below'} benchmark")

    print("\nWhy do some projects ship far more bugs per thousand lines?")
    print("  Compare the highest and lowest quarters by recorded defects per 1,000 lines.")
    density = sorted(((row[defects] / row[size], row) for row in projects.rows
                      if row[size] != "?" and row[size] > 0 and row[defects] != "?"),
                     key=lambda item: item[0])
    quarter = len(density) // 4
    describe(projects, density[-quarter:], density[:quarter],
             "Highest defect density", "Lowest defect density",
             lambda score: f"{score:.1f} defects per 1,000 lines")
    print("  These ratings show historical associations. Project differences and how")
    print("  defects were found or recorded could also contribute to the gap.")


if __name__ == "__main__":
    main()
