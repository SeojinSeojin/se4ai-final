"""Explain a NASA software budget and rejection using completed projects."""

from random import Random
from statistics import median

from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT, SIZE, customers
from demo_nasa93_02_guess import PEER_COUNT, nearest
from demo_nasa93_03_certify import per_kloc
from demo_nasa93_04_flow import (
    PANEL_COUNT, REJECT_MARGIN, SEED_COUNT, TARGETS, advice, estimates, profile,
)
from demo_nasa93_05_blame import RATINGS


def amount(value):
    return "unrecorded" if value is None else f"{value:,.1f}".removesuffix(".0")


def main():
    records = list(customers(DATA))
    Random(42).shuffle(records)
    history = [row for _, row in records[:SEED_COUNT]]
    lines = {id(row): line for line, row in records}
    limits = [
        median(rate for row in history if (rate := per_kloc(row, target)) is not None)
        for target in TARGETS
    ]

    for line, row in records[SEED_COUNT + PANEL_COUNT:]:
        proposal = profile(row)
        predictions, counts = estimates(proposal, history)
        effort, bugs = predictions
        decision = advice(proposal, predictions, counts, limits)
        if decision.startswith("Reject") and effort > proposal[SIZE] * limits[0] * (1 + REJECT_MARGIN):
            break
        history.append(row)
    else:
        print("The replay found no rejection driven by high staff-months.")
        return

    size = proposal[SIZE]
    complexity = proposal["cplx"]
    effort_limit, bug_limit = (size * limit for limit in limits)
    comparable = [
        past for past in history
        if past[SIZE] is not None and past[SIZE] > 0
        and profile(past)["cplx"] == complexity
    ]

    print(f"NASA budget review for Morgan | proposal from CSV line {line}")
    print(f"This replay treats {size * 1000:,.0f} lines of delivered code as the planned size.")
    print(f"The proposal has a {RATINGS.get(complexity, complexity)} complexity rating.")
    print("Only earlier projects in the shuffled replay inform this decision.")
    print()
    print("Why the staff-month estimate is high")
    print(f"Budget estimate is {amount(effort)} staff-months, "
          f"{effort / effort_limit - 1:.0%} above the {amount(effort_limit)} staff-month benchmark.")
    print(f"The {PEER_COUNT} projects closest in size with the same complexity and recorded effort")
    print("typically needed that much work. The estimate is the middle of their recorded values.")
    print("The benchmark uses the typical staff-months per 1,000 lines in the starting")
    print("history, scaled to this proposal's size. The comparison shows what similar")
    print("work took and cannot establish what caused the extra effort.")
    print()
    print("Recommendation to reject and the projects behind it")
    print(f"The effort estimate exceeds the benchmark by more than {REJECT_MARGIN:.0%},")
    print("which triggers rejection under the demo rule.")
    print(f"The bug estimate is {amount(bugs)} against a benchmark of {amount(bug_limit)} bugs,")
    print("using the typical bug rate in the same starting history.")
    if bugs > bug_limit * (1 + REJECT_MARGIN):
        print(f"The bug estimate also exceeds its benchmark by more than {REJECT_MARGIN:.0%}.")
    effort_peers, bug_peers = [
        nearest(proposal, comparable, (SIZE,), target)[:PEER_COUNT] for target in TARGETS
    ]
    if effort_peers == bug_peers:
        groups = [("both effort and bugs", effort_peers)]
    else:
        groups = [("effort", effort_peers), ("bugs", bug_peers)]
    for label, peers in groups:
        print(f"Closest projects with recorded {label}, ordered by size difference")
        for past in peers:
            print(f"  CSV line {lines[id(past)]} | {past[SIZE] * 1000:,.0f} lines | "
                  f"{amount(past[EFFORT])} staff-months | {amount(past[DEFECTS])} bugs")


if __name__ == "__main__":
    main()
