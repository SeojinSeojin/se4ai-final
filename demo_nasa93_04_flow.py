"""Replay NASA93 proposals and track the stability of their estimates."""

from pathlib import Path
from statistics import median, quantiles

import ezr


NEIGHBORS = 5
CHECK_EVERY = 5
STABLE_CHECKS = 3
AUDIT_SIZE = 12
# Minimum meaningful changes, in KLOC, staff-months, and defects.
TOLERANCE_FLOORS = {"Kloc+": 1, "Effort-": 5, "Defects-": 50}


def proposal(history, row):
    """Hide outcomes and ignored fields before making a recommendation."""
    inputs = ["?"] * len(history.names)
    for col in history.x:
        inputs[col.at] = row[col.at]
    return inputs


def analogs(history, inputs):
    return sorted(history.rows, key=lambda row: ezr.xdist(history, inputs, row))[
        :NEIGHBORS
    ]


def estimates(history, neighbors):
    return {col.txt: median(row[col.at] for row in neighbors) for col in history.y}


def screen(history, inputs):
    if len(history.rows) < NEIGHBORS:
        return "QUESTION", "too few completed projects for an estimate"

    neighbors = analogs(history, inputs)
    forecast = estimates(history, neighbors)
    lower, upper = quantiles(
        [ezr.ydist(history, row) for row in history.rows], n=3, method="inclusive"
    )
    scores = [ezr.ydist(history, row) for row in neighbors]
    favorable = sum(score < lower for score in scores)
    unfavorable = sum(score > upper for score in scores)
    if favorable > NEIGHBORS // 2:
        decision, reason = "APPROVE", f"{favorable}/5 similar projects in the top third"
    elif unfavorable > NEIGHBORS // 2:
        decision, reason = "REJECT", f"{unfavorable}/5 similar projects in the bottom third"
    else:
        decision, reason = "QUESTION", "similar projects give mixed evidence"

    return (
        decision,
        f"{forecast['Effort-']:,.1f} staff-months, "
        f"{forecast['Defects-']:,.0f} defects, {forecast['Kloc+']:,.1f} KLOC "
        f"({reason})",
    )


def within_tolerance(baseline, current):
    return all(
        abs(after[name] - value) <= max(0.10 * abs(value), TOLERANCE_FLOORS[name])
        for before, after in zip(baseline, current, strict=True)
        for name, value in before.items()
    )


def main():
    source = ezr.Tbl(ezr.csv(str(Path(__file__).with_name("data") / "nasa93dem.csv")))
    history = ezr.clone(source)
    # Reserve the final cases for repeated comparisons at each history size.
    audit_rows = source.rows[-AUDIT_SIZE:]
    audit_inputs = [proposal(source, row) for row in audit_rows]

    print("NASA93 | Budget screening for incoming software proposals")
    print("Recommendations use the five most similar completed projects and their median outcomes.")
    print("The ranking gives equal weight to more delivered code, less effort, and fewer defects.")
    print("Approve or reject when most comparable projects fall in the best or worst third, respectively.")
    print(f"The replay screens {len(source.rows) - AUDIT_SIZE} proposals in file order.")
    print("A project's actual outcomes enter the history only after its recommendation.\n")

    baseline, stable_checks, stable_at = None, 0, None
    stability_results = []
    for row in source.rows[:-AUDIT_SIZE]:
        decision, detail = screen(history, proposal(source, row))
        print(f"Project {row[0]:>2}  {decision:<8}  {detail}")
        if any(row[col.at] == "?" for col in history.y):
            continue
        ezr.addRow(history, row)
        count = len(history.rows)
        if count % CHECK_EVERY:
            continue

        current = [estimates(history, analogs(history, inputs)) for inputs in audit_inputs]
        if baseline is None or not within_tolerance(baseline, current):
            baseline, stable_checks, stable_at = current, 0, None
            stability_results.append(f"{count} completed projects | new baseline")
        else:
            stable_checks += 1
            if stable_checks == STABLE_CHECKS:
                stable_at = count
            stability_results.append(
                f"{count} completed projects | within tolerance ({stable_checks} in a row)"
            )

    # Any projects after the last scheduled check can invalidate the finding.
    count = len(history.rows)
    if baseline is not None and count % CHECK_EVERY:
        current = [estimates(history, analogs(history, inputs)) for inputs in audit_inputs]
        if not within_tolerance(baseline, current):
            stable_at = None
            stability_results.append(f"{count} completed projects | estimates moved beyond tolerance")

    print("\nWhen can we count on the estimates staying roughly the same?")
    print(f"Every {CHECK_EVERY} completed projects, we re-estimate the same {AUDIT_SIZE} reserved proposals.")
    print(f"All three estimates for every reserved proposal must stay within tolerance for {STABLE_CHECKS} checks")
    print("against the same baseline. Tolerance is 10% or a minimum of 1 KLOC, 5 staff-months,")
    print("and 50 defects for the respective estimates.")
    for result in stability_results:
        print(f"  {result}")
    if stable_at is None:
        print(f"Estimates have not settled after {count} completed projects under this rule.")
    else:
        print(f"Estimates settled at {stable_at} completed projects and held through {count}.")
    print("This measures how much estimates move as cases are added. Accuracy is a separate question.")


if __name__ == "__main__":
    main()
