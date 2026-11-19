"""Replay NASA software proposals and monitor estimate stability."""

from pathlib import Path
from statistics import median, quantiles

import ezr


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
WARMUP = 20
PANEL_SIZE = 12
NEIGHBORS = 5
CHECK_EVERY = 5
TOLERANCE = 0.15
PANEL_AGREEMENT = 0.80
MIN_LATER_CHECKS = 3


def proposal(row, table, size_at):
    """Keep proposal ratings and declared size. Hide the completed outcomes."""
    visible = ["?"] * len(row)
    for col in table.x:
        visible[col.at] = row[col.at]
    visible[size_at] = row[size_at]
    return visible


def estimate(history, incoming, size_at, outcomes):
    """Scale the median outcome per KLOC from the closest completed projects."""
    size = incoming[size_at]
    if size == "?" or size <= 0:
        return None

    ranked = sorted(
        (ezr.xdist(history, incoming, row), row_number, row)
        for row_number, row in enumerate(history.rows)
    )
    estimates = []
    for at in outcomes:
        usable = [
            (distance, row[at] / row[size_at])
            for distance, _, row in ranked
            if row[size_at] != "?" and row[size_at] > 0 and row[at] != "?"
        ]
        if len(usable) < NEIGHBORS:
            return None
        cutoff = usable[NEIGHBORS - 1][0]
        estimates.append(size * median(rate for distance, rate in usable if distance <= cutoff))
    return tuple(estimates)


def decision(prediction, size, bands):
    rates = [value / size for value in prediction]
    if any(rate > upper for rate, (_, upper) in zip(rates, bands)):
        return "REJECT", "at least one estimate exceeds the upper benchmark for its size"
    if all(rate <= lower for rate, (lower, _) in zip(rates, bands)):
        return "APPROVE", "both estimates meet the lower benchmarks for its size"
    return "QUESTION", "review the staff-month and defect estimates against the benchmarks"


def agreement(baseline, current):
    within = sum(
        earlier is not None and later is not None
        and all(abs(new - old) <= TOLERANCE * abs(old) for old, new in zip(earlier, later))
        for earlier, later in zip(baseline, current)
    )
    return within / len(baseline)


def report_stability(checkpoints):
    print("\nWhen do the estimates settle?")
    print(
        f"Every {CHECK_EVERY} completed projects and at the end, I re-estimate the same "
        f"{PANEL_SIZE} reserved proposals. Both estimates must stay within {TOLERANCE:.0%} "
        f"of their starting values on at least {PANEL_AGREEMENT:.0%} of that panel "
        f"at each of at least {MIN_LATER_CHECKS} later checks."
    )
    for i, (count, baseline) in enumerate(checkpoints[:-MIN_LATER_CHECKS]):
        later = checkpoints[i + 1:]
        if all(agreement(baseline, current) >= PANEL_AGREEMENT for _, current in later):
            confirmed = later[MIN_LATER_CHECKS - 1][0]
            print(
                f"The estimates settled by {count} completed projects under this rule. "
                f"I could first confirm that at {confirmed}, and the estimates stayed "
                f"within the rule through {checkpoints[-1][0]}."
            )
            return
    print(
        f"After {checkpoints[-1][0]} completed projects, the estimates still lack "
        "enough sustained agreement to call them settled."
    )


def main():
    source = ezr.csv(str(DATA))
    history = ezr.Tbl([next(source)])
    id_at, year_at, size_at, effort_at, defects_at = (
        history.names.index(name)
        for name in ("idX", "YearX", "Kloc+", "Effort-", "Defects-")
    )
    outcomes = (effort_at, defects_at)
    rows = sorted(source, key=lambda row: (row[year_at], row[id_at]))
    for row in rows[:WARMUP]:
        ezr.addRow(history, row)

    bands = []
    for at in outcomes:
        lower, _, upper = quantiles(
            [row[at] / row[size_at] for row in history.rows
             if row[size_at] != "?" and row[size_at] > 0 and row[at] != "?"],
            n=4, method="inclusive",
        )
        bands.append((lower, upper))

    panel = [proposal(row, history, size_at) for row in rows[-PANEL_SIZE:]]
    checkpoints = []

    def checkpoint():
        checkpoints.append((
            len(history.rows),
            [estimate(history, incoming, size_at, outcomes) for incoming in panel],
        ))

    print("NASA software proposals in year order, using project ID to break ties")
    print(
        f"The first {WARMUP} completed projects set the starting benchmarks. I assume "
        "the proposed size is known in thousands of lines of code (KLOC). For this replay, "
        "each project's actuals become available after its decision. The last "
        f"{PANEL_SIZE} proposals are reserved for the stability check and scored with "
        "the final training history."
    )
    print(
        "Approve when both estimates per KLOC are at or below the starting lower quartiles. "
        "Reject when either exceeds its upper quartile. Question the rest or proposals "
        "without enough information to estimate."
    )
    print(
        f"Lower and upper benchmarks per KLOC are {bands[0][0]:.2f} and "
        f"{bands[0][1]:.2f} staff-months, and {bands[1][0]:.2f} and "
        f"{bands[1][1]:.2f} defects.\n"
    )
    checkpoint()
    for i, row in enumerate(rows[WARMUP:], start=WARMUP):
        incoming = proposal(row, history, size_at)
        prediction = estimate(history, incoming, size_at, outcomes)
        label = f"Project {row[id_at]:>2} ({row[year_at]})"
        if prediction is None:
            print(f"{label}  QUESTION  Need size and enough completed comparisons.")
        else:
            verdict, reason = decision(prediction, incoming[size_at], bands)
            effort, defects = prediction
            print(f"{label}  {verdict:<8}  {effort:,.1f} staff-months, "
                  f"{defects:,.0f} defects ({reason}).")
        if i < len(rows) - PANEL_SIZE:
            ezr.addRow(history, row)
            if (len(history.rows) - WARMUP) % CHECK_EVERY == 0:
                checkpoint()

    if checkpoints[-1][0] != len(history.rows):
        checkpoint()
    report_stability(checkpoints)


if __name__ == "__main__":
    main()
