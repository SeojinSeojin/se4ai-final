"""Replay NASA93 proposal decisions and measure how estimates settle."""

from random import Random
from statistics import median

import ezr
from demo_marketing_02_guess import NEIGHBORS, estimate
from demo_nasa93_01_remember import DATA


OUTCOMES = ("Effort-", "Defects-")
AUDIT_SIZE = 15
CHECK_EVERY = 5
TOLERANCE = 0.10
AGREEMENT = 0.90
STREAK = 3


def decision(effort, defects, effort_limit, defect_limit):
    if effort <= effort_limit and defects <= defect_limit:
        return "Approve"
    if effort > effort_limit and defects > defect_limit:
        return "Reject"
    return "Question"


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    project_id, year, *targets = map(table.names.index, ("idX", "YearX", *OUTCOMES))
    features = tuple(col.txt for col in table.x)
    ordered = sorted(table.rows, key=lambda row: row[year])
    audit_indices = set(Random(42).sample(range(len(ordered)), AUDIT_SIZE))
    audit = [row for i, row in enumerate(ordered) if i in audit_indices]
    stream = [row for i, row in enumerate(ordered) if i not in audit_indices]
    complete = [row for row in stream if all(row[at] != "?" for at in targets)]
    history = complete[:NEIGHBORS]
    seed_ids = {row[project_id] for row in history}
    replay = [row for row in stream if row[project_id] not in seed_ids]
    effort_limit, defect_limit = (median(row[at] for row in history) for at in targets)

    def forecast(row):
        return estimate(table.names, history, row, features, OUTCOMES)[0]

    print("What should Morgan do as each proposal arrives?")
    print(f"  Using the first {len(history)} completed records as the starting history,")
    print(f"  average effort and defects from up to {NEIGHBORS} past projects with similar planning ratings.")
    print(f"  Starting-history medians set the screening limits at {effort_limit:,.1f} staff-months")
    print(f"  and {defect_limit:,.1f} defects. Approve if both estimates are at or below")
    print("  their limits, reject if both exceed them, and question if only one does.")
    print("  These limits are for absolute effort and defects across project sizes.")
    print("  This replay follows recorded project year and file order within a year.")
    print("  Each proposal gets advice before its recorded outcomes enter the history.")
    print("  ID identifies the historical project used as the example proposal.\n")

    previous = [forecast(row) for row in audit]
    streak = 0
    stable_at = None
    last_check = len(history)
    for index, row in enumerate(replay, start=1):
        effort, defects = forecast(row)
        advice = decision(effort, defects, effort_limit, defect_limit)
        print(f"  Project {row[project_id]:>3}  {advice:<8}  "
              f"{effort:>8,.1f} staff-months  {defects:>8,.1f} defects")
        if all(row[at] != "?" for at in targets):
            history.append(row)
        added = len(history) - last_check
        if not added or (added < CHECK_EVERY and index < len(replay)):
            continue

        current = [forecast(profile) for profile in audit]
        steady = sum(all(abs(new - old) <= TOLERANCE * abs(old)
                         for old, new in zip(before, after))
                     for before, after in zip(previous, current))
        print(f"  After {len(history)} completed projects, both estimates stayed within "
              f"{TOLERANCE:.0%} on {steady}/{len(audit)} check proposals.")
        previous = current
        last_check = len(history)
        if steady / len(audit) >= AGREEMENT:
            streak += 1
            if streak == STREAK:
                stable_at = len(history)
        else:
            streak = 0
            stable_at = None

    print("\nHow many completed projects before the estimates settle?")
    print(f"  Every {CHECK_EVERY} completed projects and at the end, compare both estimates")
    print(f"  with the previous check on the same {len(audit)} proposals kept out of the history. We call the")
    print(f"  estimates settled after {STREAK} checks in a row where both estimates change")
    print(f"  by at most {TOLERANCE:.0%} for at least {AGREEMENT:.0%} of those proposals.")
    if stable_at is None:
        print(f"  The estimates had yet to settle at the last check, after {last_check} completed projects.")
    else:
        print(f"  The estimates settled after {stable_at} completed projects and met the rule")
        print(f"  through the last check at {last_check} completed projects.")


if __name__ == "__main__":
    main()
