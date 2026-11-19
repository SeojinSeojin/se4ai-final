"""Replay proposal decisions and measure forecast stability on NASA93."""

from pathlib import Path
from statistics import median, quantiles

import ezr


NEIGHBORS = 7
PROBES = 15
CHECK_EVERY = 5
TOLERANCE = 0.10
STABLE_SHARE = 0.90
CONFIRM_BATCHES = 3


def proposal(history, row):
    """Expose only the predictors available before project outcomes arrive."""
    return [value if i in history.cols and history.cols[i] in history.x else "?"
            for i, value in enumerate(row)]


def forecast(history, profile):
    """Estimate each goal from the nearest completed projects with that outcome."""
    if not any(profile[col.at] != "?" for col in history.x):
        return None

    ranked = sorted(history.rows, key=lambda row: ezr.xdist(history, profile, row))
    estimates = {}
    for col in history.y:
        known = [row[col.at] for row in ranked if row[col.at] != "?"]
        if len(known) < NEIGHBORS:
            return None
        estimates[col.txt] = median(known[:NEIGHBORS])
    return estimates


def decision(history, estimate, goal_indices):
    """Compare projected staff and defect rates to completed projects."""
    if estimate is None or estimate["Kloc+"] <= 0:
        return "QUESTION", "too little comparable data"

    size_at, effort_at, defects_at = goal_indices
    rates = [
        (row[effort_at] / row[size_at], row[defects_at] / row[size_at])
        for row in history.rows
        if all(row[i] != "?" for i in goal_indices) and row[size_at] > 0
    ]
    if len(rates) < NEIGHBORS:
        return "QUESTION", "too few completed projects with all three outcomes"

    projected = [estimate[name] / estimate["Kloc+"] for name in ("Effort-", "Defects-")]
    bands = [quantiles(values, n=4, method="inclusive") for values in zip(*rates)]
    high = [label for label, value, (_, _, upper) in
            zip(("staff effort", "defect count"), projected, bands) if value > upper]
    if high:
        return "REJECT", f"{' and '.join(high)} per 1,000 lines above the historical upper quartile"
    if all(value <= middle for value, (_, middle, _) in zip(projected, bands)):
        return "APPROVE", "both rates at or below historical medians"
    return "QUESTION", "one or both rates above the historical median"


def close(before, after):
    return before is not None and after is not None and all(
        abs(after[goal] - value) <= TOLERANCE * abs(value)
        for goal, value in before.items()
    )


def report_stability(names, rows, profiles):
    """Check fixed proposals against growing histories, without their outcomes."""
    history = ezr.Tbl([names])
    baseline = None
    baseline_size = confirmations = 0
    print("\nWhen do the estimates settle?")
    print(f"At each check, at least {STABLE_SHARE:.0%} of {len(profiles)} held-out "
          f"proposals must have all three estimates within {TOLERANCE:.0%} of the "
          f"starting forecast. This must hold for at least {CONFIRM_BATCHES} later "
          "checks, including the final check.")
    for count, row in enumerate(rows, 1):
        ezr.addRow(history, row)
        if count < NEIGHBORS or (count % CHECK_EVERY and count != len(rows)):
            continue
        current = [forecast(history, profile) for profile in profiles]
        if baseline is None:
            baseline, baseline_size = current, count
            continue
        steady = sum(close(old, new) for old, new in zip(baseline, current))
        print(f"  {count:2} completed projects: {steady:2}/{len(profiles)} within range "
              f"of the forecast at {baseline_size} projects")
        if steady / len(profiles) >= STABLE_SHARE:
            confirmations += 1
        else:
            baseline, baseline_size, confirmations = current, count, 0

    if confirmations >= CONFIRM_BATCHES:
        print(f"Estimates held steady from {baseline_size} completed projects onward "
              "under this rule.")
    else:
        print(f"Stability was not established with the {len(rows)} completed projects "
              "available for this check.")


def main():
    source = ezr.csv(str(Path(__file__).resolve().parent / "data" / "nasa93dem.csv"))
    names = next(source)
    rows = list(source)
    history = ezr.Tbl([names])
    goal_indices = tuple(names.index(name) for name in ("Kloc+", "Effort-", "Defects-"))
    id_at = names.index("idX")

    print("Proposal decisions in file order")
    print("This replay treats each earlier project as completed before the next arrives.")
    print("Forecasts use seven similar completed projects. The triage rule uses historical "
          "staff-months and defects per 1,000 lines as benchmarks.")
    for row in rows:
        estimate = forecast(history, proposal(history, row))
        verdict, reason = decision(history, estimate, goal_indices)
        detail = ""
        if estimate is not None:
            detail = (f" | estimated {estimate['Kloc+']:,.1f} thousand lines, "
                      f"{estimate['Effort-']:,.1f} staff-months, "
                      f"{estimate['Defects-']:,.0f} defects")
        print(f"Project {row[id_at]:>2}  {verdict:8}  {reason}{detail}")
        ezr.addRow(history, row)

    profiles = [proposal(history, row) for row in rows[-PROBES:]]
    report_stability(names, rows[:-PROBES], profiles)


if __name__ == "__main__":
    main()
