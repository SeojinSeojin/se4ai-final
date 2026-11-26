"""Explain a NASA93 budget forecast and show the evidence for a rejection."""

from demo_nasa93_01_remember import load_projects
from demo_nasa93_02_guess import similar_projects
from demo_nasa93_04_flow import estimates, screen
from demo_nasa93_05_blame import LEVELS


def main():
    # Use a historical project's planning inputs and hold its results out.
    (_, size, _, _, complexity), *history = load_projects()
    effort_cap, defect_cap = 100, 500
    peers = similar_projects(size, complexity, history)
    effort, defects = estimates(peers)

    print(f"Example proposal for {size:g} thousand lines of software "
          f"rated {LEVELS[complexity]} in complexity.")
    print(f"Assumed limits are {effort_cap:,} staff-months and {defect_cap:,} defects.")
    print("The example project's own results were held out.")

    print("\n1. Why expect this project to cost more than budgeted?")
    print(f"The {len(peers)} closest past projects had the same complexity rating "
          f"and delivered {min(row[1] for row in peers):g}–"
          f"{max(row[1] for row in peers):g} thousand lines.")
    over_budget = sum(row[2] > effort_cap for row in peers)
    print(f"{over_budget} of {len(peers)} needed more staff time than this proposal allows. "
          f"The middle result was {effort:,.1f} staff-months, "
          f"{effort - effort_cap:,.1f} above budget.")

    print("\n2. Why reject this proposal, and how did the closest projects turn out?")
    print("The screening rule recommends rejection when there are at least three "
          "comparable projects and at most one in five met both limits.")
    screen("Example proposal", size, complexity, effort_cap, defect_cap, history)
    print(f"The middle recorded defect count was {defects:,.0f}, "
          f"above the {defect_cap:,}-defect limit.")
    print("Closest projects first, ranked by proportional difference in size.")
    print(f"{'Project ID':>10}  {'1,000 lines':>12}  {'Staff-months':>13}  "
          f"{'Defects':>9}  Limits exceeded")
    for project_id, kloc, actual_effort, actual_defects, _ in peers:
        exceeded = [
            label for label, actual, cap in (
                ("staff time", actual_effort, effort_cap),
                ("defects", actual_defects, defect_cap),
            ) if actual > cap
        ]
        print(f"{project_id:>10}  {kloc:>12,g}  {actual_effort:>13,g}  "
              f"{actual_defects:>9,g}  {', '.join(exceeded) or 'None'}")


if __name__ == "__main__":
    main()
