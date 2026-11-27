"""Profile unusually high staffing and defect density in NASA software projects."""

from collections import Counter
from statistics import median, quantiles

from demo_marketing_02_guess import similar_customers
from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT, SIZE, load_customers


DRIVERS = {
    "prec": "familiarity with similar projects",
    "flex": "development flexibility",
    "resl": "architecture and risk resolution",
    "team": "team cohesion",
    "pmat": "process maturity",
    "rely": "required reliability",
    "data": "database size rating",
    "cplx": "product complexity",
    "ruse": "required reusability",
    "docu": "documentation needs",
    "time": "execution time constraint",
    "stor": "memory constraint",
    "pvol": "platform volatility",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "pcon": "personnel continuity",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "use of software tools",
    "site": "multisite development support",
    "sced": "required development schedule",
}
LEVELS = dict(zip(("vl", "l", "n", "h", "vh", "xh"),
                  ("very low", "low", "nominal", "high", "very high", "extra high")))


def staffing_ratios(projects):
    known = [row for row in projects if row[EFFORT] is not None]
    for index, row in enumerate(known):
        peers = next(similar_customers(
            known[:index] + known[index + 1:], [row], (SIZE,), EFFORT, neighbors=5
        ))
        if peers and (baseline := median(peer[EFFORT] for peer in peers)) > 0:
            yield row, row[EFFORT] / baseline


def show_ratings(first, second):
    differences = []
    for field, label in DRIVERS.items():
        counts = []
        for group in (first, second):
            counts.append(Counter(
                rating for row, _ in group
                if (rating := (row.get(field) or "").strip()) not in ("", "?")
            ))
        high, reference = counts
        n_high, n_reference = sum(high.values()), sum(reference.values())
        if not n_high or not n_reference:
            continue
        gap, level = max(
            (high[level] / n_high - reference[level] / n_reference, level)
            for level in high
        )
        if gap > 0:
            differences.append((gap, label, level, high[level], n_high,
                                reference[level], n_reference))

    print("Ratings most overrepresented in the first group")
    for _, label, level, a, n_a, b, n_b in sorted(differences, reverse=True)[:5]:
        print(f"  {label.capitalize()} rated {LEVELS.get(level, level)} "
              f"({a}/{n_a}, {a/n_a:.0%} vs {b}/{n_b}, {b/n_b:.0%}).")
    if not differences:
        print("  No rating was more common in the first group.")


def show_comparison(scores, upper, lower, unit, labels):
    first = [entry for entry in scores if entry[1] >= upper]
    second = [entry for entry in scores if entry[1] <= lower]
    for group, label in zip((first, second), labels):
        if group:
            middle = median(value for _, value in group)
            print(f"{label.capitalize()} ({len(group)} projects) had a median "
                  f"of {middle:,.2f} {unit}.")
    if first and second and upper > lower:
        show_ratings(first, second)
    else:
        print("The available projects do not form two distinct comparison groups.")


def main():
    projects = [row for row in load_customers(DATA) if row[SIZE] and row[SIZE] > 0]
    print("1. What do the most over-budget projects have in common?")
    print("The file has no approved budgets. For each project, a stand-in budget is")
    print("the median staff-months of its five closest peers by delivered size,")
    print("excluding the project itself.")
    staffing = list(staffing_ratios(projects))
    if len(staffing) >= 2:
        upper = quantiles([value for _, value in staffing], method="inclusive")[2]
        if upper > 1:
            print(f"We compare the highest quarter by effort relative to that benchmark "
                  f"({upper:.2f} times or more)")
            print("with projects at or below their benchmark.")
            show_comparison(staffing, upper, 1, "times benchmark effort",
                            ("furthest above benchmark", "at or below benchmark"))
        else:
            print("The upper quarter does not have a cutoff above the benchmark.")
    else:
        print("Too few projects have comparable staffing records.")

    print("\n2. Why do some projects have far more bugs per thousand lines?")
    bugs = [(row, row[DEFECTS] / row[SIZE]) for row in projects if row[DEFECTS] is not None]
    if len(bugs) >= 2:
        lower, _, upper = quantiles([value for _, value in bugs], method="inclusive")
        print(f"We compare the top quarter ({upper:.2f} or more) with the bottom quarter "
              f"({lower:.2f} or fewer).")
        show_comparison(bugs, upper, lower, "recorded bugs per thousand lines",
                        ("highest bug density", "lowest bug density"))
    else:
        print("Too few projects have comparable defect records.")
    print("\nThese patterns show which ratings travel with each outcome in the historical")
    print("records. Several ratings can occur together, so the comparisons cannot tell")
    print("which factors caused higher effort or more bugs. The file provides no")
    print("release timing for the recorded defects.")


if __name__ == "__main__":
    main()
