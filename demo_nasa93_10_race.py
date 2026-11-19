"""Backtest NASA93 budget estimates and compare historical staffing precedents."""

from random import Random
from statistics import mean, median

import ezr
from demo_marketing_02_guess import NEIGHBORS, fit, guess
from demo_nasa93_06_justify import TARGETS
from demo_nasa93_08_fix import STEPS


GROUPS = 5
RATE_TARGETS = ("EffortPerKloc-", "DefectsPerKloc-")


def main():
    projects = ezr.Tbl(ezr.csv("data/nasa93dem.csv"))
    names = projects.names
    size, effort, defects, analyst, programmer = map(
        names.index, ("Kloc+", *TARGETS, "acap", "pcap")
    )
    features = [col.txt for col in projects.x]
    inputs = [names.index(feature) for feature in features]
    rows = [row for row in projects.rows
            if all(row[at] != "?" for at in (size, effort, defects))
            and row[size] > 0 and row[analyst] in STEPS and row[programmer] in STEPS]
    Random(42).shuffle(rows)

    def rates(row):
        return row[effort] / row[size], row[defects] / row[size]

    def staffing(row):
        return STEPS[row[analyst]] + STEPS[row[programmer]]

    errors = []
    advised, top_staffed = [], []
    for group in range(GROUPS):
        held_out = rows[group::GROUPS]
        history = [row for i, row in enumerate(rows) if i % GROUPS != group]
        estimator = fit(names, history, features, ("Effort-",))
        staff_rate, defect_rate = map(median, zip(*map(rates, history)))
        advice = fit([*names, *RATE_TARGETS],
                     [row + list(rates(row)) for row in history], features, RATE_TARGETS)
        ranked = []
        for row in held_out:
            profile = [row[at] for at in inputs]
            estimate, = guess(estimator, profile)
            errors.append((abs(estimate - row[effort]),
                           abs(staff_rate * row[size] - row[effort])))
            predicted_effort, predicted_defects = guess(advice, profile)
            ranked.append(predicted_effort / staff_rate + predicted_defects / defect_rate)

        budget = max(1, len(held_out) // 4)
        advised.extend(held_out[i] for i in sorted(range(len(held_out)), key=ranked.__getitem__)[:budget])
        top_staffed.extend(sorted(held_out, key=staffing, reverse=True)[:budget])

    ratings_error, size_error = map(mean, zip(*errors))
    verdict = "Yes" if ratings_error < size_error else "No" if ratings_error > size_error else "Tie"
    print(f"Historical check on {len(rows)} projects in {GROUPS} groups. Each project was "
          "tested using only records from the other groups.")
    print(f"\nDoes our effort estimate beat estimating from size alone? {verdict}.")
    print("  Average absolute budget error in staff-months")
    print(f"    Similar projects ({NEIGHBORS} closest by planning ratings)  {ratings_error:,.1f}")
    print(f"    Size alone (median staff-months per 1,000 lines × size)  {size_error:,.1f}")
    print("  The size rule uses recorded delivered size as a stand-in for planned size.")

    observed_advice = tuple(map(mean, zip(*map(rates, advised))))
    observed_staff = tuple(map(mean, zip(*map(rates, top_staffed))))
    print("\nIs our advice better than staffing every project with top-rated people?")
    print(f"  We compared {len(advised)} historical precedents per rule, selecting the same "
          "number from each held-out group.")
    print("  The advice favors low predicted effort and defects per 1,000 lines, giving "
          "both equal weight relative to their typical levels in the training records.")
    print("  The staffing rule favors the highest combined analyst and programmer ratings "
          "available in each group. Ties follow the shuffled project order.")
    for i, unit in enumerate(("staff-months", "defects")):
        a, b = observed_advice[i], observed_staff[i]
        result = "lower" if a < b else "higher" if a > b else "the same"
        print(f"  Recorded average {unit} per 1,000 lines was {result} with the advice "
              f"({a:,.2f} vs. {b:,.2f} for top staffing).")
    print("  The archive shows how these selection rules performed on completed projects. "
          "It cannot tell us what would happen if we assigned different staff to the same project.")


if __name__ == "__main__":
    main()
