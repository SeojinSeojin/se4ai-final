"""Replay NASA software proposals and check when effort and defect estimates settle."""

from pathlib import Path
from random import Random
from statistics import median

import ezr
from demo_marketing_02_guess import fit, guess
from demo_nasa93_01_remember import DRIVERS


INPUTS = ("Kloc", *DRIVERS)
TARGETS = ("Effort-", "Defects-")
START = 25
PANEL_SIZE = 15
CHECK_EVERY = 5
TOLERANCE = 0.10
MIN_STEADY = 0.90
CONFIRMATIONS = 3


def estimate(history, profile):
    return tuple(guess(history, profile, target) for target in history.y)


def decision(size, estimates, limits):
    if size == "?" or size <= 0 or None in estimates:
        return "Question (insufficient information)"
    exceeded = [label for label, value, limit in
                zip(("effort", "defect"), estimates, limits) if value / size > limit]
    if len(exceeded) == 2:
        return "Reject (both limits exceeded)"
    if exceeded:
        return f"Question ({exceeded[0]} limit exceeded)"
    return "Approve (within both limits)"


def report_stability(checks):
    print("\nHow many past projects are enough?")
    print(f"Every {CHECK_EVERY} added projects and at the end, we re-estimate the same "
          f"{PANEL_SIZE} proposals kept out of training.")
    print(f"We call estimates steady when at least {MIN_STEADY:.0%} of those proposals "
          f"have both estimates within {TOLERANCE:.0%} of their checkpoint values "
          f"at every later check, with at least {CONFIRMATIONS} later checks.")
    for index, (count, baseline) in enumerate(checks[:-CONFIRMATIONS]):
        agreement = min(
            sum(all(a is not None and b is not None and abs(a - b) <= TOLERANCE * abs(a)
                    for a, b in zip(before, after))
                for before, after in zip(baseline, later)) / PANEL_SIZE
            for _, later in checks[index + 1:]
        )
        if agreement >= MIN_STEADY:
            print(f"Estimates were steady from {count} past projects in this replay. "
                  f"At least {agreement:.0%} stayed within tolerance through "
                  f"{checks[-1][0]} projects.")
            return
    print(f"The replay reached {checks[-1][0]} past projects without confirming "
          "that the estimates had settled.")


def main():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    source = ezr.csv(str(path))
    names = next(source)
    names[names.index("Kloc+")] = "Kloc"
    project_id = names.index("idX")
    columns = [names.index(name) for name in (*INPUTS, *TARGETS)]
    projects = [(row[project_id], [row[i] for i in columns]) for row in source]
    Random(42).shuffle(projects)
    panel = [row[:len(INPUTS)] for _, row in projects[:PANEL_SIZE]]
    seed = [row for _, row in projects[PANEL_SIZE:PANEL_SIZE + START]]
    stream = projects[PANEL_SIZE + START:]
    history = fit([*INPUTS, *TARGETS], seed, INPUTS, TARGETS)
    limits = tuple(
        median(row[target.at] / row[0] for row in seed
               if row[0] != "?" and row[0] > 0 and row[target.at] != "?")
        for target in history.y
    )

    print("Should I approve this software proposal?")
    print(f"This shuffled replay starts with {START} past projects and treats recorded "
          "code size as proposed size.")
    print("Effort and defects are estimated from up to 25 similar past projects using "
          "size, complexity, reliability, team experience, and database size rating.")
    print(f"Working limits per 1,000 lines are {limits[0]:.4g} staff-months and "
          f"{limits[1]:.4g} defects, the starting history's median rates.")
    print("Approve within both limits, question above one, and reject above both. "
          "Each project's recorded results enter the history after its decision.\n")

    checks = [(len(history.rows), [estimate(history, profile) for profile in panel])]
    for seen, (number, row) in enumerate(stream, start=1):
        estimates = estimate(history, row[:len(INPUTS)])
        effort, defects = ("unknown" if value is None else f"{value:,.0f}"
                           for value in estimates)
        print(f"Arrival {seen:>2}, project {number:>2} — {decision(row[0], estimates, limits)}. "
              f"Estimated {effort} staff-months and {defects} defects.")
        ezr.addRow(history, row)
        if seen % CHECK_EVERY == 0 or seen == len(stream):
            checks.append((len(history.rows), [estimate(history, profile) for profile in panel]))

    report_stability(checks)


if __name__ == "__main__":
    main()
