"""Review software proposals and check when NASA93 estimates settle."""

import argparse
from random import Random

import ezr
from demo_marketing_02_guess import forecasts
from demo_nasa93_01_remember import DATA, FACTORS, RATINGS

FEATURES = ("Kloc", *FACTORS)
OUTCOMES = ("Effort-", "Defects-")
SEED_SIZE = 25
AUDIT_SIZE = 12
BATCH_SIZE = 10
TOLERANCE = 0.10
STABLE_CHECKS = 3


def print_decision(label, estimate, limits):
    effort, defects = estimate
    over = [name for name, value, limit in zip(("effort", "defects"), estimate, limits)
            if value > limit]
    decision = ("Approve", "Question", "Reject")[len(over)]
    reason = f"{' and '.join(over)} over the limit" if over else "both estimates within limits"
    print(f"  {label} — {decision} ({reason}). "
          f"About {effort:,.1f} staff-months and {defects:,.1f} defects.")


def check_stability(history, training, audit):
    print("\nHow many completed projects before the estimates settle?")
    print(f"  We re-estimate the same {len(audit)} reserved proposals after adding up to "
          f"{BATCH_SIZE} completed projects at a time.")
    print(f"  Both estimates for every reserved proposal must move by at most "
          f"{TOLERANCE:.0%} of the larger of the old and new estimates for "
          f"{STABLE_CHECKS} consecutive checks.")

    previous = list(forecasts(history, training[:SEED_SIZE], audit, FEATURES, OUTCOMES))
    streak = 0
    settled_at = None
    for start in range(SEED_SIZE, len(training), BATCH_SIZE):
        count = min(start + BATCH_SIZE, len(training))
        current = list(forecasts(history, training[:count], audit, FEATURES, OUTCOMES))
        changes = [max(abs(a - b) / max(a, b) if max(a, b) else 0
                       for a, b in zip(old, new))
                   for old, new in zip(previous, current)]
        moved = sum(change > TOLERANCE for change in changes)
        print(f"  {count:>2} completed projects — {moved:>2} of {len(audit)} proposals "
              f"moved more than {TOLERANCE:.0%} (largest change {max(changes):.1%}).")
        streak = streak + 1 if moved == 0 else 0
        if streak == STABLE_CHECKS:
            settled_at = count
        elif streak == 0:
            settled_at = None
        previous = current

    if settled_at is None:
        print(f"  The estimates had yet to settle after {len(training)} completed projects.")
    else:
        print(f"  The estimates met this test at {settled_at} completed projects "
              "and stayed within tolerance through the last check.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kloc", type=float, help="planned size in thousands of lines of code")
    for name, label in FACTORS.items():
        parser.add_argument(f"--{name}", choices=(*RATINGS, "?"), default="n", help=label)
    parser.add_argument("--effort-limit", type=float, default=500, help="allowed staff-months")
    parser.add_argument("--defect-limit", type=float, default=1500, help="allowed defects")
    args = parser.parse_args()
    limits = (args.effort_limit, args.defect_limit)

    rows = ezr.csv(str(DATA))
    names = next(rows)
    # Planned size is an input, as in the earlier NASA estimating demo.
    names[names.index("Kloc+")] = "Kloc"
    history = ezr.Tbl([names, *rows])
    column = names.index
    outcome_columns = [column(name) for name in OUTCOMES]
    completed = [row for row in history.rows if all(row[at] != "?" for at in outcome_columns)]

    print("Should I approve this software proposal?")
    print("  We average effort and defects from the 25 closest completed projects, "
          "using planned size and four project ratings.")
    print(f"  Limits are {limits[0]:g} staff-months and {limits[1]:g} defects. "
          "The default limits are illustrative.")
    print("  Approve if both estimates fit, question if one exceeds its limit, "
          "and reject if both exceed their limits.")
    if args.kloc is not None:
        profile = ["?"] * len(names)
        for name, value in zip(FEATURES, (args.kloc, *(getattr(args, name) for name in FACTORS))):
            profile[column(name)] = value
        estimate = next(forecasts(history, completed, [profile], FEATURES, OUTCOMES))
        print_decision("Your proposal", estimate, limits)
        return

    Random(42).shuffle(completed)
    audit, training = completed[:AUDIT_SIZE], completed[AUDIT_SIZE:]
    print("  Replay in a fixed random order. Each proposal is scored on arrival, "
          "before its outcomes are available.")
    for count in range(SEED_SIZE, len(training)):
        proposal = training[count]
        estimate = next(forecasts(history, training[:count], [proposal], FEATURES, OUTCOMES))
        print_decision(f"Project {proposal[column('idX')]}", estimate, limits)

    check_stability(history, training, audit)


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
