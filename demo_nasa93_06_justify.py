"""Explain NASA software staffing estimates and show evidence for rejections."""

from random import Random
from statistics import median

from demo_marketing_02_guess import nearest_examples
from demo_nasa93_04_flow import (
    BUGS, DATA, EFFORT, PANEL_SIZE, SIZE, TARGETS, advice, benchmarks, estimate, read_moot,
)
from demo_nasa93_05_blame import LEVELS


UNITS = {EFFORT: "staff-months", BUGS: "recorded defects"}


def closest(proposal, history, target):
    peers = [row for row in history if row["cplx"] == proposal["cplx"]]
    return nearest_examples(proposal, peers, (SIZE,), target)[:5]


def outcome(row, target):
    value = row[target]
    unit = UNITS[target]
    if value is None:
        return f"{unit} unknown"
    return f"{value:,.{1 if target == EFFORT else 0}f} {unit}"


def main():
    projects = list(read_moot(DATA))
    Random(42).shuffle(projects)
    for _, row in projects:
        row["cplx"] = (row["cplx"] or "").strip()
    past = [(record, row) for record, row in projects[PANEL_SIZE:]
            if row[SIZE] is not None and row[SIZE] > 0]
    history = [row for _, row in past]
    records = {id(row): record for record, row in past}
    limits = benchmarks(history)
    typical_effort = median(row[EFFORT] for row in history if row[EFFORT] is not None)

    print("Why would we expect a proposal to be expensive, and why would we reject it?")
    print(f"We treat {PANEL_SIZE} NASA records as example proposals and use {len(history)}")
    print("other records as history. The proposals' actual results are held out.")
    print(f"We flag total staffing above the historical median of {typical_effort:,.1f} staff-months.")
    print("We reject if estimated staffing or defects per 1,000 lines exceed the")
    print("level that 75% of historical results were at or below. These are review")
    print("thresholds. Record numbers count from 1 after the CSV header.")
    print("Below are proposals flagged for high total staffing or recommended for rejection.")

    for record, proposal in projects[:PANEL_SIZE]:
        estimates = estimate(proposal, history)
        if estimates is None:
            continue
        effort, defects = estimates
        decision = advice(proposal, estimates, limits).split(" — ")[0]
        expensive = effort > typical_effort
        if not expensive and decision != "Reject":
            continue

        size = proposal[SIZE]
        complexity = LEVELS.get(proposal["cplx"], proposal["cplx"])
        print(f"\nProposal from record {record} | {decision} | "
              f"{size:g} thousand lines, {complexity} complexity")
        print(f"  Estimate of {effort:,.1f} staff-months and {defects:,.0f} defects.")
        if expensive:
            staff = [row[EFFORT] for row in closest(proposal, history, EFFORT)]
            print(f"  High total staffing. The {len(staff)} projects closest in code size")
            print(f"  at {complexity} complexity took {min(staff):,.1f} to {max(staff):,.1f} "
                  f"staff-months. Their middle result was {effort:,.1f}.")
            if effort / size <= limits[0][0]:
                print("  The total is high because of the amount of code in scope.")
            print(f"  This is {effort / size:.2f} staff-months per 1,000 lines, compared "
                  f"with a historical median of {limits[0][0]:.2f}.")

        if decision == "Reject":
            for target, value, (_, upper) in zip(TARGETS, estimates, limits):
                rate = value / size
                if rate <= upper:
                    continue
                print(f"  Reject because the estimate of {rate:,.2f} {UNITS[target]} "
                      f"per 1,000 lines exceeds the review limit of {upper:,.2f}.")
                print(f"  Past projects at {complexity} complexity with this outcome recorded,")
                print("  closest in code size first")
                for row in closest(proposal, history, target):
                    print(f"    Record {records[id(row)]} | {row[SIZE]:g} thousand lines | "
                          f"{outcome(row, EFFORT)} | {outcome(row, BUGS)}")


if __name__ == "__main__":
    main()
