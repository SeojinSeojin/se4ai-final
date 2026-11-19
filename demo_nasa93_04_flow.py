"""Replay proposal reviews and check how estimates change as history grows."""

from random import Random
from statistics import quantiles

import ezr
from demo_marketing_02_guess import NEIGHBORS, fit, guess


TARGETS = ("Kloc+", "Effort-", "Defects-")
START, PANEL_SIZE, STEP = 30, 15, 5
TOLERANCE, MIN_CHECKS = 0.10, 3


def review(model, profile, benchmark, cutoffs):
    """Return budget advice and estimates using the ratings available at intake."""
    estimates = guess(model, profile)
    if all(value == "?" for value in profile) or None in estimates:
        return "Question", None
    score = ezr.ydist(benchmark, [*profile, *estimates])
    low, high = cutoffs
    decision = "Approve" if score <= low else "Reject" if score >= high else "Question"
    return decision, estimates


def main():
    projects = ezr.Tbl(ezr.csv("data/nasa93dem.csv"))
    features = [col.txt for col in projects.x]
    project_id = projects.names.index("idX")
    rows = projects.rows[:]
    Random(42).shuffle(rows)
    panel, history = rows[:PANEL_SIZE], rows[PANEL_SIZE:]
    model = fit(projects.names, history[:START], features, TARGETS)
    benchmark = ezr.clone(model, model.rows[:])
    cutoffs = quantiles(
        [ezr.ydist(benchmark, row) for row in benchmark.rows
         if all(row[col.at] != "?" for col in benchmark.y)],
        n=3,
    )

    print("What should I do when a software proposal arrives?")
    print(f"This shuffled replay starts with {START} completed projects. Each proposal gets "
          f"an immediate estimate from up to {NEIGHBORS} past projects with similar ratings. "
          "Its recorded results enter the history after its review.")
    print("The rule gives equal weight to delivering more code, using fewer staff-months "
          "and shipping fewer defects after putting them on a common scale. "
          "Approve if the estimated balance matches the best third of the starting history, "
          "reject if it matches the worst third, and question the middle or missing estimates.")
    print("These historical cutoffs stand in for budget and quality limits.")

    arrivals = fit(projects.names, history[START:], features, TARGETS)
    profiles = fit(projects.names, panel, features, ()).rows
    snapshots = []

    def checkpoint():
        estimates = [review(model, profile, benchmark, cutoffs)[1] for profile in profiles]
        snapshots.append((len(model.rows), estimates))

    checkpoint()
    for number, (original, row) in enumerate(zip(history[START:], arrivals.rows), start=1):
        profile = row[:len(features)]
        decision, estimates = review(model, profile, benchmark, cutoffs)
        detail = "insufficient ratings or history"
        if estimates is not None:
            size, effort, bugs = estimates
            detail = f"{effort:,.0f} staff-months, {bugs:,.0f} defects, {size:,.1f} thousand lines"
        print(f"  Arrival {number:>2} (project ID {original[project_id]}) — {decision} ({detail})")
        ezr.addRow(model, row)
        if (len(model.rows) - START) % STEP == 0 or len(model.rows) == len(history):
            checkpoint()

    print("\nHow many completed projects are enough for steady estimates?")
    print(f"Every {STEP} completed projects and at the end, we recheck the same "
          f"{PANEL_SIZE} proposals kept out of the history. We call size, effort and defect estimates "
          f"steady if all three stay within {TOLERANCE:.0%} of their starting estimates for every "
          f"proposal across at least {MIN_CHECKS} checks, including the starting check.")

    since, anchor = snapshots[0]
    checks = 0
    for count, estimates in snapshots:
        moved = sum(
            before is None or after is None
            or any(abs(new - old) > TOLERANCE * abs(old)
                   for old, new in zip(before, after))
            for before, after in zip(anchor, estimates)
        )
        print(f"  {count:>2} completed projects | {moved:>2} of {PANEL_SIZE} proposals "
              f"outside tolerance or missing estimates against the check at {since}")
        if moved:
            since, anchor, checks = count, estimates, 0
        checks += 1

    if checks >= MIN_CHECKS:
        print(f"Estimates stayed steady from {since} through {count} completed projects "
              f"({checks} checks).")
    else:
        print(f"Even {count} completed projects did not establish steady estimates under this rule.")


if __name__ == "__main__":
    main()
