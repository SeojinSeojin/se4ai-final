"""Replay NASA proposals and check whether effort and defect estimates settle."""

from pathlib import Path
from random import Random
from statistics import median, quantiles

import ezr
from demo_marketing_02_guess import fit, predict


TARGETS = ("Effort-", "Defects-")
START = 35
PANEL = 12
CHECK_EVERY = 5
CONFIRMATIONS = 3
TOLERANCE = 0.10


def recommendation(estimates, size, benchmarks):
    if size == "?" or size <= 0 or None in estimates.values():
        return "Question", "need a positive size and both estimates"

    rates = [estimates[target] / size for target in TARGETS]
    if any(rate > upper for rate, (_, upper) in zip(rates, benchmarks)):
        return "Reject", "effort or defect rate exceeds the historical upper quartile"
    if all(rate <= typical for rate, (typical, _) in zip(rates, benchmarks)):
        return "Approve", "both rates are at or below their historical medians"
    return "Question", "at least one rate is above its historical median"


def largest_change(before, after):
    """Largest relative change across both estimates for every panel proposal."""
    if None in before or None in after:
        return float("inf")
    return max(abs(old - new) / max(abs(old), abs(new)) if old != new else 0
               for old, new in zip(before, after))


def main():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    source = ezr.Tbl(ezr.csv(str(path)))
    records = list(enumerate(source.rows, start=1))
    Random(42).shuffle(records)
    history = [row for _, row in records[:START]]
    panel = records[START:START + PANEL]
    stream = records[START + PANEL:]
    size_at = source.names.index("Kloc+")
    features = {col.txt for col in source.x} | {"Kloc+"}
    model = fit(source, history, features, TARGETS)

    benchmarks = []
    for target in TARGETS:
        at = source.names.index(target)
        rates = [row[at] / row[size_at] for row in history
                 if row[at] != "?" and row[size_at] != "?" and row[size_at] > 0]
        benchmarks.append((median(rates), quantiles(rates, method="inclusive")[2]))

    def panel_estimates():
        estimates = [predict(model, row) for _, row in panel]
        return tuple(result[target] for result in estimates for target in TARGETS)

    print("Which proposals should Morgan approve, question, or reject?")
    print(f"This replay uses a shuffled arrival order and starts with {START} completed projects.")
    print("Estimates use proposal ratings and planned size to find up to 30 similar projects.")
    print("The decision uses predicted effort and defects per thousand lines of code.")
    print("Approve if both rates are at or below the starting medians. Reject if either")
    print("exceeds its starting upper quartile, the cutoff for the highest 25%.")
    print("Question the rest, including proposals with missing size or estimates.")
    print("These historical cutoffs stand in for budget and quality limits in the demo.")
    for (typical, upper), unit in zip(benchmarks, ("staff-months", "defects")):
        print(f"  {unit.capitalize()} per thousand lines: median {typical:,.1f}, "
              f"upper quartile {upper:,.1f}.")
    print("Record numbers count data rows from 1. Outcomes enter the history after each decision.")

    checks = [(START, panel_estimates())]
    for seen, (record, row) in enumerate(stream, start=1):
        estimates = predict(model, row)
        action, reason = recommendation(estimates, row[size_at], benchmarks)
        effort, defects = (estimates[target] for target in TARGETS)
        effort_text = "unknown" if effort is None else f"{effort:,.1f}"
        defect_text = "unknown" if defects is None else f"{defects:,.0f}"
        print(f"Proposal {seen:2} (record {record:2}) — {action}. "
              f"Estimated {effort_text} staff-months and {defect_text} defects. {reason.capitalize()}.")
        ezr.addRow(model, row)
        if seen % CHECK_EVERY == 0 or seen == len(stream):
            checks.append((START + seen, panel_estimates()))

    print("\nHow many completed projects were enough for estimates to settle?")
    print(f"After every {CHECK_EVERY} completions and at the end, we re-estimate the same "
          f"{PANEL} proposals,")
    print("whose outcomes stay out of training. We call estimates steady when every effort")
    print(f"and defect estimate is within {TOLERANCE:.0%} of its value at each of the previous")
    print(f"{CONFIRMATIONS} checks, measured against the larger of the two estimates.")
    for index, (count, current) in enumerate(checks):
        recent = checks[max(0, index - CONFIRMATIONS):index]
        if len(recent) == CONFIRMATIONS and all(
                largest_change(previous, current) <= TOLERANCE for _, previous in recent):
            print(f"Estimates first met that standard with {count} completed projects "
                  f"({count - START} added during the replay).")
            later = checks[index + 1:]
            if later:
                drift = max(largest_change(current, subsequent) for _, subsequent in later)
                print(f"The largest later change from that checkpoint was {drift:.1%}.")
            break
    else:
        print(f"Estimates had yet to meet that standard after {checks[-1][0]} completed projects.")


if __name__ == "__main__":
    main()
