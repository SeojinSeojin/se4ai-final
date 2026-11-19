"""Compare NASA effort forecasts and staffing rules on held-out projects."""

from math import isfinite, log
from random import Random
from statistics import mean

import ezr
from demo_nasa93_02_guess import NEIGHBORS, estimate
from demo_nasa93_04_flow import DATA, INPUTS, TARGETS
from demo_nasa93_05_blame import RATINGS


CAPABILITY = ("acap", "pcap")
LEVEL = {rating: level for level, rating in enumerate(RATINGS)}
RATE_GOALS = ("EffortRate-", "DefectRate-")


def main():
    source = ezr.csv(DATA)
    header = next(source)
    records = list(source)
    size, effort, defects = (header.index(name) for name in (*INPUTS, *TARGETS))
    capability = [header.index(name) for name in CAPABILITY]
    ratings = tuple(name for name in header if name.islower() and not name.endswith("X"))

    def usable(row):
        return (
            all(isinstance(row[i], (int, float)) and isfinite(row[i]) for i in (size, effort, defects))
            and row[size] > 0 and row[effort] >= 0 and row[defects] >= 0
            and all(row[i] in LEVEL for i in capability)
        )

    def rates(row):
        return [row[effort] / row[size], row[defects] / row[size]]

    eligible = [row for row in records if usable(row)]
    Random(42).shuffle(eligible)
    test_count = 2 * (len(eligible) // 8)
    if test_count < 2:
        print("Too few projects with usable size, outcomes and capability ratings for either comparison.")
        return
    test, history = eligible[:test_count], eligible[test_count:]
    rate_header = [*header, "LogKloc", *RATE_GOALS]
    rate_history = [[*row, log(row[size]), *rates(row)] for row in history]
    scale = ezr.Tbl([list(RATE_GOALS), *(rates(row) for row in history)])
    predictions = [
        estimate(rate_header, rate_history, [*row, log(row[size]), "?", "?"],
                 ("LogKloc", *ratings), RATE_GOALS)
        for row in test
    ]
    baseline = [estimate(header, history, row, INPUTS, TARGETS[:1])[0] for row in test]
    errors = [
        mean(abs(row[effort] - forecast) for row, forecast in zip(test, forecasts))
        for forecasts in ([row[size] * prediction[0] for row, prediction in zip(test, predictions)],
                          baseline)
    ]

    print(f"NASA archive replay using {len(history)} past projects to estimate and "
          f"{len(test)} separate projects to test. Skipped {len(records) - len(eligible)} unusable records.")
    print("Reported code size and ratings stand in for what would be known at planning time.")
    print("\n1. Does the effort estimate beat using code size alone?")
    print(f"The size-only rule averages effort from up to {NEIGHBORS} projects closest in code size. "
          "The new estimate matches on log code size and project ratings, then multiplies "
          "the average effort per thousand lines by the proposed size.")
    print(f"  Size and ratings missed by {errors[0]:,.1f} staff-months on average.")
    print(f"  Size alone missed by {errors[1]:,.1f} staff-months on average.")
    if errors[0] == errors[1]:
        print("They tied on this test.")
    else:
        verdict = "Yes" if errors[0] < errors[1] else "No"
        direction = "smaller" if verdict == "Yes" else "larger"
        print(f"{verdict}. The new estimate had a {abs(errors[0] - errors[1]):,.1f} "
              f"staff-month {direction} average error on this test.")

    print("\n2. Is the advice better than picking the highest-rated people?")
    ranked = sorted(zip(test, predictions), key=lambda item: item[0][size])
    pairs = list(zip(ranked[::2], ranked[1::2]))
    print(f"Each rule picks one project setup from each of {len(pairs)} pairs formed by "
          "sorting the test projects by size and pairing neighbors.")
    print("The staffing rule picks the higher combined analyst and programmer capability rating. "
          "The advice picks the setup with the better predicted effort and defect rates, "
          "giving both equal weight after scaling them to the training archive. "
          "Ties go to the first project in the pair.")

    def staffing(item):
        return -sum(LEVEL[item[0][i]] for i in capability)

    results = []
    for label, score in (
        ("Project-matching advice", lambda item: ezr.ydist(scale, item[1])),
        ("Highest-rated people", staffing),
    ):
        picked = [min(pair, key=score)[0] for pair in pairs]
        staff_rate, bug_rate = map(mean, zip(*(rates(row) for row in picked)))
        results.append((staff_rate, bug_rate))
        print(f"  {label} averaged {staff_rate:,.1f} staff-months and "
              f"{bug_rate:,.1f} recorded defects per thousand lines.")

    comparisons = [(a > b) - (a < b) for a, b in zip(*results)]
    if comparisons == [0, 0]:
        print("The rules tied on both measures.")
    elif comparisons == [-1, -1]:
        print("Yes. The projects picked by the advice used less effort and recorded fewer defects per thousand lines.")
    elif max(comparisons) <= 0:
        print("Yes. The advice improved at least one measure and matched or improved the other.")
    elif min(comparisons) >= 0:
        print("No. The staffing rule improved at least one measure and matched or improved the other.")
    else:
        print("The rules traded off effort and defects. Each did better on one measure.")
    print("This replay compares recorded setups and outcomes. The effect of reassigning "
          "top-rated staff to the same project remains unknown.")


if __name__ == "__main__":
    main()
