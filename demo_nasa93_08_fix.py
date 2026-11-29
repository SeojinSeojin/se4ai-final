"""Find small staffing and process changes for two example NASA93 projects."""

import pandas as pd

from demo_nasa93_01_remember import DEFECTS, EFFORT, RATINGS, SIZE
from demo_nasa93_02_guess import load_projects, make_estimator
from demo_nasa93_05_blame import LABELS
from demo_nasa93_07_choose import OUTCOMES, PLANNED_SIZE, SETUP, estimates


BUDGET = 230
MIN_PROJECTS = 3


def compare(model, setups, baseline):
    options = pd.DataFrame([baseline] * len(setups)).assign(**setups)
    scores = estimates(model, options)
    scores["changes"] = setups.ne(baseline[SETUP]).sum(axis=1)
    current = estimates(model, baseline.to_frame().T).iloc[0]
    return current, scores


def show_change(baseline, setup, current, estimate):
    for field in SETUP:
        if baseline[field] != setup[field]:
            print(f"  Change {LABELS[field]} from {RATINGS[baseline[field]]} "
                  f"to {RATINGS[setup[field]]}.")
    print(f"  Estimated effort goes from {current[EFFORT]:,.1f} to "
          f"{estimate[EFFORT]:,.1f} staff-months. Estimated recorded defects go "
          f"from {current[DEFECTS]:,.0f} to {estimate[DEFECTS]:,.0f}.")


def main():
    projects, ratings = load_projects()
    history = projects.dropna(subset=OUTCOMES)
    model = make_estimator(ratings).fit(history[[SIZE, *ratings]], history[OUTCOMES])
    counts = projects.groupby(SETUP).size()
    setups = counts[counts.ge(MIN_PROJECTS)].reset_index()[SETUP]
    team = pd.Series({SIZE: PLANNED_SIZE, **dict.fromkeys(ratings, "n"),
                      "team": "vh", "pmat": "l", "acap": "h", "pcap": "h"})
    proposal = team.copy()
    proposal[["rely", "cplx", "time"]] = "vh"

    print(f"Two examples at {PLANNED_SIZE:,},000 planned lines of code. Both start with "
          "low process maturity, high analyst and programmer capability, and "
          "nominal tool support. The proposal also assumes very high reliability, "
          "complexity and runtime constraints.")
    print(f"We hold scope and requirements fixed and compare {len(setups)} staffing "
          f"and process setups seen on at least {MIN_PROJECTS} past projects each.")

    print(f"\n1. Smallest change to meet a {BUDGET:,} staff-month budget")
    current, scores = compare(model, setups, proposal)
    affordable = scores.loc[scores[EFFORT].le(BUDGET)]
    if current[EFFORT] <= BUDGET:
        print(f"  The current estimate of {current[EFFORT]:,.1f} staff-months meets the cap.")
    elif affordable.empty:
        print(f"  No tested setup meets the cap. The lowest estimate is "
              f"{scores[EFFORT].min():,.1f} staff-months.")
    else:
        choice = affordable.sort_values(["changes", EFFORT]).index[0]
        print(f"  The current estimate is {current[EFFORT] - BUDGET:,.1f} staff-months "
              f"over budget. The smallest fix changes {scores.at[choice, 'changes']} "
              "planning rating(s). For ties, we favor lower estimated effort.")
        show_change(proposal, setups.loc[choice], current, scores.loc[choice])

    print("\n2. Lowest-effort change to reach the best teams' quality range")
    current, scores = compare(model, setups, team)
    cutoff = scores[DEFECTS].quantile(0.25)
    print(f"  At this scope, the best quarter of comparable setups are estimated at "
          f"about {cutoff:,.0f} recorded defects or fewer.")
    if current[DEFECTS] <= cutoff:
        print(f"  The current estimate of {current[DEFECTS]:,.0f} defects already qualifies.")
    else:
        choice = scores.loc[scores[DEFECTS].le(cutoff)].sort_values(
            [EFFORT, "changes", DEFECTS]
        ).index[0]
        show_change(team, setups.loc[choice], current, scores.loc[choice])
    print("  We use estimated development staff-months as the cost measure. "
          "Training, hiring and switching costs would need separate quotes.")
    print("\nThese estimates reflect patterns in past projects. The effect of making "
          "the changes on a new project is uncertain.")


if __name__ == "__main__":
    main()
