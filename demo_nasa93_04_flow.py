"""Replay NASA proposals and check when the estimates settle."""

from math import isclose
from random import Random
from statistics import mean, quantiles

import ezr
from demo_nasa93_01_remember import DATA
from demo_nasa93_02_guess import model


GOALS = ("Effort-", "Defects-")
BATCH = 10
TOLERANCE = 0.10
STABLE_CHECKS = 3


def advice(estimates, limits):
    if None in estimates:
        return "Question"
    if any(value > upper and not isclose(value, upper)
           for value, (_, upper) in zip(estimates, limits)):
        return "Reject"
    if all(value <= limit or isclose(value, limit)
           for value, (limit, _) in zip(estimates, limits)):
        return "Approve"
    return "Question"


def main():
    source = ezr.csv(str(DATA))
    header = next(source)
    positions = [header.index(goal) for goal in GOALS]
    projects = [row for row in source if all(row[i] != "?" for i in positions)]
    Random(42).shuffle(projects)
    audit, history, stream = projects[:13], projects[13:43], projects[43:]
    features = [name for name in header if not name.endswith(("+", "-", "X"))]
    project_id = header.index("idX")

    limits = []
    for i in positions:
        values = [row[i] for row in history]
        _, median, upper = quantiles(values, method="inclusive")
        limits.append((min((median + mean(values)) / 2, upper), upper))

    print("Which proposals should Morgan approve, question, or reject?")
    print(f"This replay shuffles completed projects and starts with {len(history)} past "
          f"projects. It replays {len(stream)} as new proposals.")
    print("Estimates use proposal ratings. After each group of up to ten arrivals, "
          "the replay makes their completed results available for future estimates.")
    print("For this demo, approve when both estimates are at or below the starting "
          "history's approval limits (halfway between the median and average, capped at the upper quartile). Reject when either exceeds its upper quartile. "
          "Question the rest or any proposal with an unavailable estimate.")
    for unit, (approve, upper) in zip(("staff-months", "defects"), limits):
        print(f"  {unit.capitalize()} — approve up to {approve:,.1f}, upper quartile {upper:,.1f}")

    predict = model(header, history, features, GOALS)
    previous = [predict(row) for row in audit]
    checks = []
    streak = 0
    stable_at = None
    for start in range(0, len(stream), BATCH):
        batch = stream[start:start + BATCH]
        for arrival, row in enumerate(batch, start=start + 1):
            estimates = predict(row)
            effort, defects = ["unknown" if value is None else f"{value:,.1f}"
                               for value in estimates]
            print(f"  Proposal {arrival:2} (project {row[project_id]}) — {advice(estimates, limits):7} "
                  f"({effort} staff-months, {defects} defects)")

        history.extend(batch)
        predict = model(header, history, features, GOALS)
        current = [predict(row) for row in audit]
        change = max(
            abs(after - before) / max(abs(before), 1)
            for old, new in zip(previous, current)
            for before, after in zip(old, new)
        )
        checks.append((len(history), change))
        streak = streak + 1 if change <= TOLERANCE else 0
        if streak == STABLE_CHECKS:
            stable_at = len(history)
        elif streak == 0:
            stable_at = None
        previous = current

    print("\nHow many completed projects are enough for steady estimates?")
    print(f"After each update, we re-estimate the same {len(audit)} projects kept "
          "out of training. We call the estimates steady when every effort and "
          "defect estimate moves by at most 10% for three updates in a row.")
    for count, change in checks:
        print(f"  {count} completed projects in the model — largest change {change:.1%}")
    if stable_at is None:
        print(f"The estimates had yet to settle after {len(history)} completed projects.")
    else:
        print(f"The estimates met the stability rule at {stable_at} completed projects "
              "and held through the end of this replay.")


if __name__ == "__main__":
    main()
