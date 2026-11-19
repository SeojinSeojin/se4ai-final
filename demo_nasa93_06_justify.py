"""Explain a NASA software budget recommendation using historical projects."""

from statistics import median

from demo_marketing_02_guess import similar_customers
from demo_nasa93_01_remember import SIZE, read_projects
from demo_nasa93_04_flow import LIMITS, OUTCOMES, advice


def main():
    proposed_size = 100  # Hypothetical proposal, in thousands of lines of code.
    history = [(p["idX"], p) for p in read_projects()
               if all(p[field] is not None for field in (SIZE, *OUTCOMES))]
    find_peers = similar_customers(history, (SIZE,), OUTCOMES)
    peers = find_peers({SIZE: proposed_size})[:7]
    if not peers:
        print("The history has no projects with size, effort and defects all recorded.")
        return

    estimates = tuple((median(values), max(values)) for values in
                      ([p[outcome] for _, p in peers] for outcome in OUTCOMES))
    typical_size = median(p[SIZE] for _, p in history)
    action, _ = advice(estimates, LIMITS)

    print("Why do we expect this proposal to be expensive?")
    print(f"The example proposal calls for {proposed_size:g} thousand lines of code. "
          f"A typical project in this history delivered {typical_size:g} thousand.")
    print("More code usually means more work to build, review and test.")
    print(f"The {len(peers)} past projects closest in size typically took "
          f"{estimates[0][0]:,g} staff-months (the median), against a budget "
          f"of {LIMITS[0]:,} staff-months. The estimate uses size as the comparison.")

    print(f"\nBudget recommendation: {action} the proposal as submitted.")
    for (typical, _), limit, unit, outcome in zip(
        estimates, LIMITS, ("staff-months", "recorded defects"), OUTCOMES
    ):
        over = sum(p[outcome] > limit for _, p in peers)
        print(f"  Estimate of {typical:,g} {unit} against a limit of {limit:,}. "
              f"{over} of {len(peers)} comparable projects exceeded that limit.")

    print("\nClosest past projects by size, with their actual outcomes")
    print(f"{'Project ID':>10} {'1,000 lines':>12} {'Staff-months':>14} {'Recorded defects':>17}")
    for project_id, p in peers:
        effort, defects = (p[outcome] for outcome in OUTCOMES)
        print(f"{project_id:>10} {p[SIZE]:>12,g} {effort:>14,g} {defects:>17,g}")


if __name__ == "__main__":
    main()
