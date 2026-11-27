"""Check two project planning claims against NASA93 history."""

from random import Random
from statistics import median

from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT, SIZE, load_customers


def compare_rates(projects, factor, rating, outcome, question, groups, unit, direction):
    print(question)
    selected, others = [], []
    for row in projects:
        if row[factor] is None or row[outcome] is None or not row[SIZE]:
            continue
        group = selected if row[factor] == rating else others
        group.append(row[outcome] / row[SIZE])

    if not selected or not others:
        print("There are too few usable records for this comparison.\n")
        return

    first, second = median(selected), median(others)
    gap = first - second
    rates = selected + others
    split = len(selected)
    rng = Random(93)
    trials = 10_000
    extreme = 0
    for _ in range(trials):
        rng.shuffle(rates)
        shuffled_gap = median(rates[:split]) - median(rates[split:])
        extreme += abs(shuffled_gap) >= abs(gap)
    p_value = (extreme + 1) / (trials + 1)

    print(f"Median {unit} per 1,000 lines of code was {first:,.2f} for "
          f"{groups[0]} ({split} projects) and {second:,.2f} for "
          f"{groups[1]} ({len(others)} projects).")
    print(f"Gap {gap:+,.2f}. Randomly reassigning the ratings produced a gap "
          f"at least this large in either direction about {p_value:.1%} of the time.")
    if p_value > 0.025:
        print(f"The evidence is inconclusive on whether {groups[0]} had {direction}.")
    else:
        actual = ("lower" if gap < 0 else "higher") + f" {unit} per 1,000 lines"
        print(f"The historical comparison supports {actual} for {groups[0]}.")
    print()


def main():
    projects = [row for _, row in load_customers(DATA)]
    compare_rates(
        projects, "acap", "vh", EFFORT,
        "Do projects with top-rated analysts use less effort?",
        ("very-high-rated analyst teams", "high- or normal-rated analyst teams"),
        "staff-months", "lower effort per 1,000 lines",
    )
    compare_rates(
        projects, "sced", "l", DEFECTS,
        "Do projects on compressed schedules have more bugs?",
        ("projects rated low on schedule (compressed)", "normal-schedule projects"),
        "defects", "more defects per 1,000 lines",
    )
    print("The two checks use a 2.5% cutoff each to keep the overall false-alarm "
          "rate at 5%. These historical comparisons account for size by using "
          "rates per 1,000 lines. Project complexity and other differences "
          "could still influence the results, so the comparisons cannot establish cause.")


if __name__ == "__main__":
    main()
