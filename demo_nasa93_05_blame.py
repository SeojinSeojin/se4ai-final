"""Compare historical effort overruns against a benchmark and profile defect density."""

from statistics import median, quantiles

import ezr
from demo_nasa93_01_remember import DATA, FIELDS, RATINGS
from demo_nasa93_02_guess import model


LABELS = {
    **FIELDS,
    "prec": "experience with similar projects", "flex": "development flexibility",
    "resl": "architecture and risk resolution", "team": "team cohesion",
    "ruse": "required reuse", "docu": "documentation requirements",
    "time": "runtime constraint", "stor": "memory constraint",
    "pvol": "platform volatility", "acap": "analyst capability",
    "pcap": "programmer capability", "pcon": "personnel continuity",
    "apex": "application experience", "plex": "platform experience",
    "ltex": "language and tool experience", "tool": "software tool support",
    "site": "multisite development support", "sced": "schedule rating",
}


def profile(table, first, second):
    """Print the largest differences in how often a rating appears."""
    differences = []
    for col in table.x:
        for rating, matches in ezr.candidates(col, first + second):
            known = [[row for row in group if row[col.at] != "?"]
                     for group in (first, second)]
            a, b = (sum(map(matches, group)) for group in known)
            if a > 0 and a + b >= 5 and all(known):
                gap = a / len(known[0]) - b / len(known[1])
                if gap > 0:
                    differences.append((gap, col.txt, rating, a, b, *map(len, known)))

    shown = set()
    for _, field, rating, a, b, n, m in sorted(differences, reverse=True):
        if field in shown:
            continue
        print(f"  {LABELS[field].capitalize()}, {RATINGS.get(rating, rating)} "
              f"— {a}/{n} ({a/n:.0%}) vs {b}/{m} ({b/m:.0%}).")
        shown.add(field)
        if len(shown) == 4:
            break


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    size, effort, defects = (table.names.index(name)
                             for name in ("Kloc+", "Effort-", "Defects-"))
    sized = [row for row in table.rows if row[size] != "?" and row[size] > 0]
    history = [row for row in sized if row[effort] != "?"]

    # Treat delivered size as an input for this retrospective effort benchmark.
    header = list(table.names)
    header[size] = "Kloc"
    inputs = [col.txt for col in table.x] + [header[size]]
    overruns = []
    for i, row in enumerate(history):
        predict = model(header, history[:i] + history[i + 1:], inputs, ("Effort-",))
        expected, = predict(row)
        if expected is not None and expected > 0:
            overruns.append((row[effort] / expected, row))

    print("What do the projects furthest over budget have in common?")
    print("Approved budgets are unavailable. Instead, each project's benchmark is the")
    print("average effort of 30 other projects most similar in delivered size and ratings.")
    upper = quantiles([ratio for ratio, _ in overruns], method="inclusive")[2]
    worst = [row for ratio, row in overruns if ratio >= upper and ratio > 1]
    within = [row for ratio, row in overruns if ratio <= 1]
    print(f"The highest quarter starts at {upper:.2f} times benchmark effort. "
          f"Below, {len(worst)} projects in that group are compared with "
          f"{len(within)} at or below benchmark.")
    profile(table, worst, within)

    print("\nWhy do some projects have far more bugs per 1,000 lines?")
    densities = [(row[defects] / row[size], row) for row in sized if row[defects] != "?"]
    lower, _, upper = quantiles([rate for rate, _ in densities], method="inclusive")
    high = [(rate, row) for rate, row in densities if rate >= upper]
    low = [(rate, row) for rate, row in densities if rate <= lower]
    print(f"The highest and lowest quarters had median rates of "
          f"{median(rate for rate, _ in high):.1f} and "
          f"{median(rate for rate, _ in low):.1f} defects per 1,000 lines "
          f"({len(high)} vs {len(low)} projects).")
    print("Ratings most overrepresented among the high-density projects:")
    profile(table, [row for _, row in high], [row for _, row in low])
    print("These ratings can occur together. The records show associations and leave")
    print("the causes of the defects, and how many reached users, unknown.")


if __name__ == "__main__":
    main()
