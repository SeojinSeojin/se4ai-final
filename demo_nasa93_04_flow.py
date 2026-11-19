"""Replay proposal decisions and check forecast stability on NASA93."""

from itertools import groupby
from math import ceil
from pathlib import Path
from statistics import median, quantiles

import ezr


START_AFTER = 1978
PROBE_FROM = 1984
NEIGHBORS = 5
TOLERANCE = 0.10
REQUIRED_SHARE = 0.90
REQUIRED_UPDATES = 3
OUTCOMES = {"Kloc+": "thousand lines", "Effort-": "staff-months",
            "Defects-": "defects"}


def proposal_inputs(history, row):
    proposal = ["?"] * len(history.names)
    for col in history.x:
        proposal[col.at] = row[col.at]
    return proposal


def predict(history, proposal):
    """Estimate outcomes from the nearest completed projects by driver ratings."""
    if sum(proposal[col.at] != "?" for col in history.x) < ceil(len(history.x) / 2):
        return None

    neighbors = sorted(((ezr.xdist(history, proposal, row), row)
                        for row in history.rows), key=lambda pair: pair[0])
    if len(neighbors) < NEIGHBORS or neighbors[0][0] ** 2 > 0.5:
        return None

    # Include every tie at the cutoff so file order cannot pick the estimates.
    cutoff = neighbors[NEIGHBORS - 1][0]
    estimate = list(proposal)
    for col in history.y:
        values = [row[col.at] for distance, row in neighbors
                  if distance <= cutoff and row[col.at] != "?"]
        if not values:
            return None
        estimate[col.at] = median(values)
    return estimate


def decision(history, estimate, bands):
    if estimate is None:
        return "QUESTION", "too little comparable history or too few known ratings"
    if bands is None:
        return "QUESTION", "too few completed projects with all outcomes for comparison"
    score = ezr.ydist(history, estimate)
    lower, upper = bands
    if score < lower:
        return "APPROVE", "favorable compared with past projects"
    if score > upper:
        return "REJECT", "unfavorable compared with past projects"
    return "QUESTION", "falls in the middle of the historical range"


def replay(names, years):
    history = ezr.Tbl([names])
    id_at = names.index("idX")
    print("Proposal decisions")
    print(f"Projects through {START_AFTER} provide the starting history.")
    print("Each proposal is scored before its year's outcomes enter the history.")
    print("Estimates use the median outcomes of the five closest projects, including ties.")
    print("The decision gives equal weight to delivering more code, using fewer")
    print("staff-months, and shipping fewer defects. The best historical third sets")
    print("the approval cutoff and the worst third sets the rejection cutoff.")
    print("Treat these relative cutoffs as a demo screening policy.\n")

    for year, rows in years:
        if year > START_AFTER:
            scores = [ezr.ydist(history, row) for row in history.rows
                      if all(row[col.at] != "?" for col in history.y)]
            bands = quantiles(scores, n=3, method="inclusive") if len(scores) >= 3 else None
            for row in rows:
                estimate = predict(history, proposal_inputs(history, row))
                action, reason = decision(history, estimate, bands)
                detail = ", ".join(
                    f"{estimate[col.at]:,.1f} {OUTCOMES[col.txt]}" for col in history.y
                ) if estimate else "estimate unavailable"
                print(f"{year} project {row[id_at]:>2}  {action:<8}  {detail} ({reason})")
        for row in rows:
            ezr.addRow(history, row)


def stable_share(previous, current, targets):
    return sum(
        old is not None and new is not None and all(
            abs(new[at] - old[at]) <= TOLERANCE * max(abs(old[at]), 1)
            for at in targets
        )
        for old, new in zip(previous, current, strict=True)
    ) / len(current)


def stability(names, years):
    history = ezr.Tbl([names])
    probes = [
        proposal_inputs(history, row)
        for year, rows in years if year >= PROBE_FROM
        for row in rows
    ]
    targets = [names.index(name) for name in ("Effort-", "Defects-")]
    print("\nWhen have we seen enough projects?")
    print(f"We kept {len(probes)} proposals from {PROBE_FROM} onward out of this check's")
    print("training history and re-estimated the same proposals after each earlier year.")
    print(f"Stable means at least {REQUIRED_SHARE:.0%} of those proposals have both estimates")
    print(f"move by at most {TOLERANCE:.0%} from the previous check for {REQUIRED_UPDATES}")
    print("consecutive updates. An unavailable estimate counts against stability.\n")

    previous = None
    streak = 0
    first_confirmed = None
    for year, rows in years:
        if year >= PROBE_FROM:
            break
        for row in rows:
            ezr.addRow(history, row)
        if year < START_AFTER:
            continue
        current = [predict(history, proposal) for proposal in probes]
        count = len(history.rows)
        if previous is None:
            print(f"Through {year}, {count:2} completed projects  starting estimates")
        else:
            share = stable_share(previous, current, targets)
            streak = streak + 1 if share >= REQUIRED_SHARE else 0
            if not streak:
                first_confirmed = None
            if streak == REQUIRED_UPDATES:
                first_confirmed = count
            print(f"Through {year}, {count:2} completed projects  {share:6.1%} within tolerance")
        previous = current

    if first_confirmed is None:
        print(f"\nThe estimates had not settled by {len(history.rows)} completed projects "
              "under this rule.")
    else:
        print(f"\nThe estimates met the stability rule after {first_confirmed} completed projects.")
    print("This check measures how much forecasts move as history grows.")


def main():
    source = ezr.csv(str(Path(__file__).resolve().parent / "data" / "nasa93dem.csv"))
    names = next(source)
    year_at = names.index("YearX")
    projects = sorted(source, key=lambda row: row[year_at])
    years = [(year, list(rows)) for year, rows in groupby(projects, key=lambda row: row[year_at])]
    replay(names, years)
    stability(names, years)


if __name__ == "__main__":
    main()
