"""Replay NASA93 proposals and track when effort and defect estimates settle."""

import numpy as np
import pandas as pd

from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT
from demo_nasa93_02_guess import make_estimator, proposal_drivers


START, PANEL_SIZE, BATCH = 25, 15, 5
MAX_CHANGE, MIN_STABLE_SHARE, STABLE_CHECKS = 0.10, 0.90, 3
TARGETS = [EFFORT, DEFECTS]


def decision(estimate, typical, high):
    if (estimate >= high).any():
        return "Reject"
    if (estimate <= typical).all():
        return "Approve"
    return "Question"


def main():
    projects = pd.read_csv(DATA, skipinitialspace=True, na_values="?")
    projects.index += 2  # The header is on CSV line 1.
    drivers = proposal_drivers(projects)
    projects = projects.dropna(subset=TARGETS).sample(frac=1, random_state=42)
    panel, history = projects.iloc[:PANEL_SIZE], projects.iloc[PANEL_SIZE:]
    initial = history.iloc[:START][TARGETS]
    typical, high = initial.quantile([0.50, 0.75]).to_numpy()
    models = [make_estimator(drivers) for _ in TARGETS]

    print("1. Should I approve, question, or reject each proposal?")
    print(f"This simulated stream starts with {START} completed projects and replays")
    print("historical proposals in a shuffled order. Estimates use proposal ratings.")
    print("The defect figures estimate expert assessments of expected defects.")
    print("No budget or defect caps were supplied, so this demo uses fixed benchmarks")
    print("from the starting projects as stand-ins for your funding and quality limits.")
    print(f"  Approve at or below {typical[0]:,.1f} staff-months AND {typical[1]:,.1f} defects.")
    print(f"  Reject at or above {high[0]:,.1f} staff-months OR {high[1]:,.1f} defects.")
    print("  Question anything in between. The reject rule takes priority.")
    print(f"Decisions are immediate. Models update after every {BATCH} completed projects")
    print("with recorded results, or after the final partial batch in this replay.")
    print(f"{'CSV line':>8}  {'Decision':<9} {'Staff-months':>14} {'Expected defects':>17}")

    previous = None
    consecutive = 0
    settled_at = None
    for seen in range(START, len(history) + BATCH, BATCH):
        completed = history.iloc[:seen]
        arrivals = history.iloc[seen:seen + BATCH]
        profiles = pd.concat([panel[drivers], arrivals[drivers]])
        estimates = np.column_stack([
            model.fit(completed[drivers], completed[target]).predict(profiles)
            for target, model in zip(TARGETS, models)
        ])
        current = estimates[:PANEL_SIZE]
        if previous is not None:
            relative_change = np.abs(current - previous) / np.maximum(np.abs(previous), 1)
            stable_share = (relative_change <= MAX_CHANGE).all(axis=1).mean()
            if stable_share >= MIN_STABLE_SHARE:
                consecutive += 1
                if consecutive == STABLE_CHECKS:
                    settled_at = len(completed)
            else:
                consecutive = 0
                settled_at = None
        previous = current

        for line, estimate in zip(arrivals.index, estimates[PANEL_SIZE:]):
            print(f"{line:>8}  {decision(estimate, typical, high):<9} "
                  f"{estimate[0]:>14,.1f} {estimate[1]:>17,.1f}")

    print("\n2. How many completed projects before the estimates settle?")
    print(f"On {PANEL_SIZE} held-back projects, both estimates must move by at most")
    print(f"{MAX_CHANGE:.0%} on at least {MIN_STABLE_SHARE:.0%} of projects at each of "
          f"{STABLE_CHECKS} updates in a row.")
    if settled_at is None:
        print(f"The estimates had yet to settle after all {len(history)} completed projects.")
    else:
        print(f"The estimates settled at {settled_at} completed projects and continued")
        print("to meet the rule through the end of the replay.")
    print(f"At the final update, {stable_share:.0%} of held-back projects met the limit.")


if __name__ == "__main__":
    main()
