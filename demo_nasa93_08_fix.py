"""Find small planning changes suggested by comparable NASA software projects."""

from itertools import product
from math import log1p
from statistics import median, quantiles

from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT, SIZE, load_customers
from demo_nasa93_05_blame import FACTORS, RATINGS

LEVERS = ("resl", "pmat", "pcon", "apex", "plex", "ltex", "tool")
LEVEL = {rating: index for index, rating in enumerate(RATINGS)}
CONTEXT = tuple(field for field in FACTORS if field not in LEVERS)


def profile(row, fields):
    return tuple(LEVEL[row[field].strip()] for field in fields)


def find_fix(example, history, outcome, limit):
    line, size, context, current, _, _ = example
    peers = [row for row in history if row[0] != line]

    context_distances = [
        4 * abs(log1p(size) - log1p(peer[1]))
        + sum(abs(a - b) for a, b in zip(context, peer[2]))
        for peer in peers
    ]

    def forecast(settings):
        distances = [
            fixed + sum(abs(a - b) for a, b in zip(settings, peer[3]))
            for fixed, peer in zip(context_distances, peers)
        ]
        closest = sorted(range(len(peers)), key=distances.__getitem__)[:5]
        return median(peers[index][outcome] for index in closest)

    baseline = forecast(current)
    if baseline <= limit:
        return baseline, None

    candidates = {
        settings
        for peer in peers
        for settings in product(*[(old, new) if new > old else (old,)
                                  for old, new in zip(current, peer[3])])
    }
    candidates.discard(current)

    def change_cost(settings):
        return (sum(settings) - sum(current),
                sum(a != b for a, b in zip(current, settings)), settings)

    for settings in sorted(candidates, key=change_cost):
        estimate = forecast(settings)
        if estimate <= limit:
            return baseline, (change_cost(settings)[0], estimate, current, settings)
    return baseline, None


def show_fix(result, baseline, scale, unit):
    steps, estimate, current, settings = result
    names = tuple(RATINGS.values())
    for field, old, new in zip(LEVERS, current, settings):
        if old != new:
            print(f"  Raise {FACTORS[field].lower()} from {names[old]} to {names[new]}.")
    print(f"Total change is {steps} rating {'step' if steps == 1 else 'steps'}. "
          f"The estimate moves from {baseline * scale:,.1f} to "
          f"{estimate * scale:,.1f} {unit}.")


def main():
    history = []
    for line, row in load_customers(DATA):
        size, effort, defects = (row[field] for field in (SIZE, EFFORT, DEFECTS))
        if (size and size > 0 and None not in (effort, defects)
                and all((row[field] or "").strip() in LEVEL for field in FACTORS)):
            history.append((line, size, profile(row, CONTEXT), profile(row, LEVERS),
                            effort / size, defects / size))
    if len(history) < 6:
        print("Too few complete projects to estimate either change.")
        return

    print("Using historical projects as stand-ins because no proposal or team was identified.")
    print("Estimates use the middle rate of five other projects closest in size and ratings. "
          "Each search keeps project size and requirements fixed and tests planning and staffing "
          "improvements taken from one historical project at a time, including partial changes.")
    print("One rating step counts as one unit of change. For the team, that is a proxy "
          "for cost because the archive has no prices for making changes.")

    print("Each example comes from the worst-performing quarter. We show the highest "
          "recorded rate in that group for which the search finds a change that reaches the target.")

    for title, outcome, unit in (
        ("Smallest change to bring the proposal within budget", 4, "staff-months"),
        ("Cheapest change to reach the best teams’ defect benchmark", 5,
         "defects per 1,000 lines"),
    ):
        print(f"\n{title}")
        ranked = sorted(history, key=lambda row: -row[outcome])
        for example in ranked[:(len(ranked) + 3) // 4]:
            line, size, *_ = example
            rates = [peer[outcome] for peer in history if peer[0] != line]
            limit = median(rates) if outcome == 4 else quantiles(
                rates, n=4, method="inclusive")[0]
            baseline, result = find_fix(example, history, outcome, limit)
            if result:
                scale = size if outcome == 4 else 1
                benchmark = ("median historical effort rate scaled to this proposal"
                             if outcome == 4 else "lowest-quarter historical defect cutoff")
                print(f"Example from CSV line {line}, with {size:,.1f} thousand lines of code. "
                      f"The target is {limit * scale:,.1f} {unit} "
                      f"using the {benchmark}.")
                show_fix(result, baseline, scale, unit)
                break
        else:
            print("No change tested brought a high-rate example within the target.")

    print("\nThe estimates reflect historical comparisons. The effect of implementing "
          "these changes and their actual cost are unknown.")


if __name__ == "__main__":
    main()
