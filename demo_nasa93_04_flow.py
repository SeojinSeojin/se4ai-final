"""Screen incoming NASA software proposals and check estimate stability."""

from pathlib import Path
from random import Random
from statistics import quantiles

import ezr
from demo_nasa93_02_guess import OUTCOMES, guess


BATCH_SIZE = 10
TOLERANCE = 0.10
STEADY_CHECKS = 3


def estimate(table, history, proposal):
    inputs = [col.txt for col in table.x if proposal[col.at] != "?"]
    values, count = guess(table.names, history, proposal, inputs, OUTCOMES)
    return tuple(values[len(inputs) + offset] for offset in range(len(OUTCOMES))), count


def review(estimates, limits):
    if any(value > upper for value, (_, upper) in zip(estimates, limits)):
        return "Reject"
    if all(value <= typical for value, (typical, _) in zip(estimates, limits)):
        return "Approve"
    return "Question"


def main():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    table = ezr.Tbl(ezr.csv(str(path)))
    outcome_columns = [table.names.index(name) for name in OUTCOMES]
    project_id = table.names.index("idX")
    projects = table.rows[:]
    Random(1).shuffle(projects)
    usable = [row for row in projects
              if all(row[at] != "?" for at in outcome_columns)]
    probes, history = usable[:8], usable[8:33]
    reserved = {row[project_id] for row in (*probes, *history)}
    arrivals = [row for row in projects if row[project_id] not in reserved]
    limits = [quantiles([row[at] for row in history], method="inclusive")[1:]
              for at in outcome_columns]

    print("Which proposals should Morgan approve, question, or reject?")
    print("  This shuffled replay uses project ratings to estimate effort and defects "
          "from similar completed projects. Each arrival gets advice before its "
          "outcomes enter the history.")
    print("  Approve if both estimates are at or below the starting-history medians. "
          "Reject if either exceeds its 75th percentile. Question the rest.")
    for unit, (typical, upper) in zip(("staff-months", "defects"), limits):
        print(f"  {unit.capitalize()} cutoffs are {typical:,.1f} and {upper:,.1f}.")
    print("  These historical cutoffs serve as screening rules for this replay.")
    start_size = len(history)
    previous = [estimate(table, history, row)[0] for row in probes]
    checks = []
    steady = 0
    for arrival, row in enumerate(arrivals, 1):
        prediction, count = estimate(table, history, row)
        effort, defects = prediction
        print(f"  Project {row[project_id]:>2} — {review(prediction, limits)}. "
              f"Estimate {effort:,.1f} staff-months and {defects:,.0f} defects "
              f"from {count} similar projects.")
        if all(row[at] != "?" for at in outcome_columns):
            history.append(row)
        added = len(history) - start_size
        if added > len(checks) * BATCH_SIZE and (
            added % BATCH_SIZE == 0 or arrival == len(arrivals)
        ):
            current = [estimate(table, history, probe)[0] for probe in probes]
            largest_change = max(
                abs(after - before) / max(abs(before), 1)
                for old, new in zip(previous, current)
                for before, after in zip(old, new)
            )
            checks.append((len(history), largest_change))
            steady = steady + 1 if largest_change <= TOLERANCE else 0
            previous = current

    print("\nHow many completed projects does it take for estimates to settle?")
    print(f"  Starting with {start_size} completed projects, check the same {len(probes)} "
          f"reserved proposals every {BATCH_SIZE} additional completed projects and at the end. "
          f"Require both estimates on every proposal to move by at most "
          f"{TOLERANCE:.0%} at each of {STEADY_CHECKS} consecutive checks.")
    for size, change in checks:
        print(f"  {size:>2} completed projects — largest estimate change {change:.1%}.")
    if steady >= STEADY_CHECKS:
        enough = checks[len(checks) - steady + STEADY_CHECKS - 1][0]
        print(f"  Estimates met the stability rule at {enough} completed projects "
              "and stayed within tolerance through the end of the replay.")
    else:
        print(f"  After {len(history)} completed projects, estimates had yet to "
              f"hold steady for {STEADY_CHECKS} consecutive checks through the end.")
    print("  In practice, add a project to the history when effort and defect counts are available.")


if __name__ == "__main__":
    main()
