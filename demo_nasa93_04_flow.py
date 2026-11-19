"""Screen software proposals and track how historical estimates change."""

from argparse import ArgumentParser
from math import isfinite
from random import Random

import ezr
from demo_nasa93_02_guess import estimate

DATA = "data/nasa93dem.csv"
TARGETS = ("Effort-", "Defects-")
INPUTS = ("Kloc+",)
DEMO_LIMITS = (500, 1600)
REJECT_RATIO = 1.25
PANEL_SIZE = 8
BATCH = 10
TOLERANCE = 0.10
STABLE_CHECKS = 3


def review(label, estimates, limits):
    if any(value is None for value in estimates):
        print(f"  {label}: Question. Past projects provide insufficient data.")
        return
    ratio = max(value / limit for value, limit in zip(estimates, limits))
    if ratio > REJECT_RATIO:
        verdict = "Reject"
    elif ratio > 1:
        verdict = "Question"
    else:
        verdict = "Approve"
    effort, defects = estimates
    print(f"  {label}: {verdict}. Estimated {effort:,.0f} staff-months and "
          f"{defects:,.0f} defects.")


def check_stability(predict, archive, panel):
    print("\nWhen do the estimates settle?")
    print(f"We re-estimate effort and defects for the same {len(panel)} held-out proposals "
          f"as more completed projects become available. Both estimates for every proposal "
          f"must move by at most {TOLERANCE:.0%} for {STABLE_CHECKS} checks in a row.")
    previous = None
    consecutive = 0
    stable_at = None
    for size in (*range(BATCH, len(archive), BATCH), len(archive)):
        current = [value for row in panel for value in predict(archive[:size], row)]
        if previous is None:
            print(f"  {size} completed projects: first check.")
        else:
            changes = [
                abs(new - old) / max(abs(old), 1)
                for old, new in zip(previous, current)
                if old is not None and new is not None
            ]
            if len(changes) != len(current):
                print(f"  {size} completed projects: some estimates unavailable.")
                consecutive = 0
            else:
                largest = max(changes)
                print(f"  {size} completed projects: largest change {largest:.1%}.")
                consecutive = consecutive + 1 if largest <= TOLERANCE else 0
            if consecutive == 0:
                stable_at = None
            elif consecutive == STABLE_CHECKS:
                stable_at = size
        previous = current
    if stable_at is None:
        print(f"Still changing. The latest estimates have yet to pass the stability rule "
              f"with {len(archive)} completed projects.")
    else:
        print(f"The estimates passed the stability rule at {stable_at} completed projects "
              "and held through the final check.")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--kloc", type=float, help="planned size in thousands of lines")
    parser.add_argument("--effort-limit", type=float, help="staff-month budget")
    parser.add_argument("--defect-limit", type=float, help="maximum expected defects")
    args = parser.parse_args()
    proposal = (args.kloc, args.effort_limit, args.defect_limit)
    if any(value is not None for value in proposal) and (
        any(value is None or not isfinite(value) for value in proposal)
        or args.kloc < 0 or min(args.effort_limit, args.defect_limit) <= 0
    ):
        parser.error("provide a finite nonnegative --kloc and finite positive effort and defect limits")

    source = ezr.csv(DATA)
    header = next(source)
    records = list(source)
    shuffled = records.copy()
    Random(42).shuffle(shuffled)
    panel, archive = shuffled[:PANEL_SIZE], shuffled[PANEL_SIZE:]
    size_at = header.index(INPUTS[0])
    id_at = header.index("idX")

    def predict(history, row):
        return estimate(header, history, row, INPUTS, TARGETS)

    limits = DEMO_LIMITS if args.kloc is None else proposal[1:]
    print("Proposal screening")
    print(f"Limits: {limits[0]:,.0f} staff-months and {limits[1]:,.0f} defects. "
          "Approve within both limits. Reject if either estimate exceeds its limit "
          f"by more than {REJECT_RATIO - 1:.0%}. Question other overruns.")
    print("Estimates use historical averages from projects closest in size. The defect "
          "estimate gives a starting point for QA planning.")
    if args.kloc is None:
        print(f"Example limits applied to {len(panel)} archived projects replayed as new "
              f"proposals, using {len(archive)} other projects for comparison.")
        for row in panel:
            label = f"Project {row[id_at]} ({row[size_at]} thousand lines)"
            review(label, predict(archive, row), limits)
    else:
        row = ["?"] * len(header)
        row[size_at] = args.kloc
        review(f"New proposal ({args.kloc:g} thousand lines)", predict(records, row), limits)
    check_stability(predict, archive, panel)


if __name__ == "__main__":
    main()
