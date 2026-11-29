"""Replay proposal decisions and check when effort and defect estimates settle."""

import numpy as np
from sklearn.model_selection import train_test_split

from demo_nasa93_01_remember import GOALS, load_customers
from demo_nasa93_02_guess import proposal_model


STARTER = 25
BATCH = 5
MAX_CHANGE = 0.10
QUIET_CHECKS = 3


def recommendation(estimate, routine, escalation):
    if np.any(estimate > escalation):
        return "Reject as submitted"
    if np.all(estimate <= routine):
        return "Approve"
    return "Question"


def main():
    targets = GOALS[1:]
    projects = load_customers("nasa93dem.csv").dropna(subset=targets)
    stream, panel = train_test_split(projects, test_size=15, random_state=42)
    inputs, model = proposal_model(projects)
    outcomes = projects[targets]
    starter = stream.iloc[:STARTER]
    routine, escalation = outcomes.loc[starter.index].quantile([0.50, 0.90]).to_numpy()

    def update(history):
        model.fit(inputs.loc[history.index], outcomes.loc[history.index])
        return model.predict(inputs.loc[panel.index])

    print("1. What should Morgan do when each proposal arrives?")
    print(f"This replay starts with {STARTER} completed projects and uses a shuffled arrival order.")
    print(f"Each proposal gets an immediate decision from planned size and project ratings. "
          f"Actual effort and defects become available after each group of up to {BATCH}.")
    print("The archive has no approval limits, so this demo uses two cutoffs from the starter projects.")
    print(f"Approve if both estimates are at or below the historical medians "
          f"({routine[0]:,.0f} staff-months and {routine[1]:,.0f} defects).")
    print(f"Reject as submitted if either estimate exceeds its historical 90th percentile "
          f"({escalation[0]:,.0f} staff-months or {escalation[1]:,.0f} defects).")
    print("Question everything in between. Defect counts reflect recorded defects.")

    previous = update(starter)
    quiet = 0
    stable_at = None
    checks = []
    for start in range(STARTER, len(stream), BATCH):
        batch = stream.iloc[start:start + BATCH]
        for line, estimate in zip(batch.index, model.predict(inputs.loc[batch.index])):
            effort, defects = estimate
            action = recommendation(estimate, routine, escalation)
            print(f"Project {projects.at[line, 'idX']} (CSV line {line}): {action}. "
                  f"About {effort:,.0f} staff-months and {defects:,.0f} recorded defects.")

        seen = start + len(batch)
        current = update(stream.iloc[:seen])
        change = np.median(np.abs(current - previous) / np.maximum(previous, 1), axis=0)
        checks.append((seen, *change))
        previous = current
        quiet = quiet + 1 if np.all(change <= MAX_CHANGE) else 0
        if quiet == 0:
            stable_at = None
        elif quiet == QUIET_CHECKS:
            stable_at = seen

    print("\n2. How many completed projects did it take for estimates to settle?")
    print(f"After each update, we re-estimate the same {len(panel)} projects held out from training.")
    print(f"Estimates count as settled after {QUIET_CHECKS} updates in a row where the median "
          f"absolute change across those projects is at most {MAX_CHANGE:.0%} for both measures.")
    print("Completed projects    Effort change    Defect change")
    for seen, effort_change, defect_change in checks:
        print(f"{seen:>18}    {effort_change:>13.1%}    {defect_change:>13.1%}")
    if stable_at is None:
        print(f"The estimates had yet to settle after {len(stream)} completed projects in this replay.")
    else:
        print(f"The estimates settled at {stable_at} completed projects and stayed within "
              f"the limit through {len(stream)} in this replay.")


if __name__ == "__main__":
    main()
