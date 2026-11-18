"""Replay NASA93 proposals and monitor estimates as completed projects accumulate."""

from math import log2
from pathlib import Path
from statistics import median

import ezr


MIN_HISTORY = 12
NEIGHBORS = 7
CHECK_EVERY = 5
STABILITY_WINDOW = 4
TOLERANCE = 0.10
REJECT_MARGIN = 1.25


def estimates(history, proposal, size, outcomes):
    """Estimate from similar projects and benchmark against similarly sized ones."""
    if len(history.rows) < MIN_HISTORY or proposal[size] == "?" or proposal[size] <= 0:
        return None

    def size_gap(row):
        return abs(log2(row[size] / proposal[size]))

    size_peers = sorted(history.rows, key=size_gap)
    similar = sorted(size_peers, key=lambda row: ezr.xdist(history, proposal, row)
                     + min(1, size_gap(row) / 2))

    def typical(rows):
        return tuple(median(row[at] for row in rows[:NEIGHBORS]) for at in outcomes)

    return typical(similar), typical(size_peers)


def decision(predicted, benchmarks):
    if all(value <= typical for value, typical in zip(predicted, benchmarks)):
        return "APPROVE"
    if all(value > REJECT_MARGIN * typical for value, typical in zip(predicted, benchmarks)):
        return "REJECT"
    return "QUESTION"


def is_stable(checks):
    if len(checks) < STABILITY_WINDOW:
        return False
    recent = [values for _, values in checks[-STABILITY_WINDOW:]]
    return all(max(series) - min(series) <= TOLERANCE * max(1, min(series))
               for series in zip(*recent))


def main():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    rows = ezr.csv(str(path))
    header = next(rows)
    project_id, year, size, effort, defects = map(
        header.index, ("idX", "YearX", "Kloc+", "Effort-", "Defects-")
    )
    outcomes = (effort, defects)
    # The data provides years only. Keep file order for projects in the same year.
    projects = sorted(rows, key=lambda row: (row[year] == "?", row[year]))
    history = ezr.Tbl([header])
    probes = []
    checks = []
    first_stable = None

    print("NASA93 proposal decisions")
    print("Replay assumption: projects arrive by recorded year, in file order within each year.")
    print("Each decision uses only projects whose results were revealed earlier in the replay.")
    print("Estimates use project size and ratings to find seven similar completed projects.")
    print("We compare estimated staff-months and defects with typical results for seven projects closest in size.")
    print("Approve if both estimates are at or below typical. Reject if both are more than 25% above typical.")
    print("Question all other cases, including proposals with fewer than 12 completed examples.")
    for row in projects:
        proposal = row.copy()
        for at in outcomes:
            proposal[at] = "?"
        result = estimates(history, proposal, size, outcomes)
        label = f"Project {row[project_id]} ({row[year]}, {len(history.rows)} completed)"
        if result:
            predicted, typical = result
            print(f"{label}: {decision(*result)}. Staff-months {predicted[0]:,.1f} "
                  f"(typical {typical[0]:,.1f}), defects {predicted[1]:,.0f} "
                  f"(typical {typical[1]:,.0f}).")
        else:
            reason = "too few completed examples" if len(history.rows) < MIN_HISTORY else "size is missing or invalid"
            print(f"{label}: QUESTION. {reason.capitalize()}.")

        # Reveal outcomes only after making the decision. Incomplete cases cannot be benchmarks.
        if row[size] == "?" or row[size] <= 0 or any(row[at] == "?" for at in outcomes):
            continue
        ezr.addRow(history, row)
        count = len(history.rows)
        if count == MIN_HISTORY:
            by_size = sorted(history.rows, key=lambda record: record[size])
            probes = [by_size[i] for i in (0, len(by_size) // 2, -1)]
        if count >= MIN_HISTORY + 1 and (count % CHECK_EVERY == 0 or row is projects[-1]):
            values = []
            for probe in probes:
                training = ezr.clone(history, [record for record in history.rows if record is not probe])
                predicted, _ = estimates(training, probe, size, outcomes)
                values.extend(predicted)
            checks.append((count, values))
            if first_stable is None and is_stable(checks):
                first_stable = count

    print("\nWhen do the estimates settle?")
    print("We track estimated staff-months and defects on three fixed examples of different sizes, "
          "leaving each example out of its own estimate.")
    print("We call estimates steady when all six estimates stay within 10% of their lowest value "
          "over four checks. We check every five completed projects and again at the end.")
    if first_stable is None:
        print(f"No sustained stability was observed with {len(history.rows)} completed projects.")
    else:
        print(f"The estimates first met the stability rule after {first_stable} completed projects.")
        status = "still met" if is_stable(checks) else "no longer met"
        print(f"They {status} that rule at the end, with {len(history.rows)} completed projects.")
    print("This measures how much estimates change as examples are added. "
          "It does not measure how close they are to actual results.")


if __name__ == "__main__":
    main()
