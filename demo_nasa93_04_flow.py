"""Replay NASA proposals and track how effort and defect estimates settle."""

from random import Random
from statistics import median

from demo_marketing_02_guess import similar_customers
from demo_nasa93_01_remember import DEFECTS, EFFORT, SIZE, read_projects

OUTCOMES = (EFFORT, DEFECTS)
LIMITS = (200, 1_000)
CHECK_SIZE, INITIAL_HISTORY, CHECK_EVERY = 10, 20, 5
TOLERANCE, REQUIRED_MATCHES, REQUIRED_CHECKS = 0.10, 8, 3


def estimate(history, size):
    """Return (median, highest observed) for each outcome among size peers."""
    if size is None:
        return (None,) * len(OUTCOMES)
    estimates = []
    for outcome in OUTCOMES:
        find_peers = similar_customers(history, (SIZE,), (outcome,))
        values = [project[outcome] for _, project in find_peers({SIZE: size})[:7]]
        estimates.append((median(values), max(values)) if values else None)
    return tuple(estimates)


def advice(estimates, limits):
    if any(item is None for item in estimates):
        return "Question", "size or comparable outcomes unavailable"
    if any(item[0] > limit for item, limit in zip(estimates, limits)):
        return "Reject", "a typical outcome exceeds its limit"
    if any(item[1] > limit for item, limit in zip(estimates, limits)):
        return "Question", "some comparable projects exceeded a limit"
    return "Approve", "all comparable outcomes fit within the limits"


def check_estimates(history, profiles):
    return [tuple(item[0] if item else None for item in estimate(history, size))
            for size in profiles]


def main():
    projects = list(read_projects())
    Random(93).shuffle(projects)
    reserved = [p for p in projects if p[SIZE] is not None][:CHECK_SIZE]
    profiles = [p[SIZE] for p in reserved]
    reserved_ids = {p["idX"] for p in reserved}
    stream = [p for p in projects if p["idX"] not in reserved_ids]
    history = [(p["idX"], p) for p in stream[:INITIAL_HISTORY] if p[SIZE] is not None]
    baseline = check_estimates(history, profiles)
    checks = []
    streak = 0
    first_settled = settled = None

    print("Should I approve this proposal?")
    print(f"Example limits are {LIMITS[0]:,} staff-months and {LIMITS[1]:,} recorded defects.")
    print("Estimates are the medians of up to seven past projects closest in size.")
    print("This shuffled replay starts with 20 completed projects. Each decision uses")
    print("the proposed size and past outcomes. The replay then reveals that project's actuals.")

    for seen, project in enumerate(stream[INITIAL_HISTORY:], INITIAL_HISTORY + 1):
        estimates = estimate(history, project[SIZE])
        action, reason = advice(estimates, LIMITS)
        effort, defects = (f"{item[0]:,g}" if item else "unknown" for item in estimates)
        print(f"Project {project['idX']:>2}  {action:<8}  "
              f"{effort} staff-months, {defects} defects estimated ({reason}).")
        if project[SIZE] is not None:
            history.append((project["idX"], project))

        if seen % CHECK_EVERY == 0 or seen == len(stream):
            current = check_estimates(history, profiles)
            matches = sum(
                all(old is not None and new is not None and abs(new - old) <= TOLERANCE * abs(old)
                    for old, new in zip(before, after))
                for before, after in zip(baseline, current)
            )
            checks.append((seen, matches))
            if matches >= REQUIRED_MATCHES:
                streak += 1
                if streak == REQUIRED_CHECKS:
                    settled = seen
                    if first_settled is None:
                        first_settled = seen
            else:
                baseline = current
                streak = 0
                settled = None

    print("\nHow much history did it take for the estimates to settle?")
    print("We check 10 proposals kept out of the history. At least 8 must have both")
    print("estimates within 10% of the same baseline for three checks in a row.")
    print("We check every five completed projects and at the end. A failed check sets a new baseline.")
    for seen, matches in checks:
        print(f"After {seen} completed projects, {matches} of 10 proposals were within tolerance.")
    if settled is None:
        if first_settled is not None:
            print(f"Estimates first met the rule at {first_settled} completed projects, then shifted again.")
        print(f"Estimates were still shifting at the end of the replay ({len(stream)} completed projects).")
    else:
        print(f"Estimates met the settling rule at {settled} completed projects "
              f"and stayed within tolerance through project {len(stream)} in the replay.")


if __name__ == "__main__":
    main()
