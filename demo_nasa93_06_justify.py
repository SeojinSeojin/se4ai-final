"""Explain NASA93 budget estimates and rejection advice with historical projects."""

from statistics import median, quantiles

from demo_marketing_02_guess import similar_customers
from demo_nasa93_01_remember import project_label, read_projects
from demo_nasa93_04_flow import AUDIT, SEED, TARGETS, usable


def main():
    projects = list(read_projects())
    start = AUDIT + SEED
    history = [row for row in projects[AUDIT:start] if usable(row)]
    effort_limit, defect_limit = (
        quantiles([row[target] / row["Kloc"] for row in history], n=3)[1]
        for target in TARGETS
    )

    expensive = rejection = None
    for proposal in projects[start:]:
        size = proposal["Kloc"]
        if size is not None and size > 0:
            peers, = similar_customers(history, [proposal], ("Kloc",), 10)
            effort, defects = (median(row[target] for row in peers) for target in TARGETS)
            if expensive is None or effort > expensive[0]:
                expensive = effort, proposal, peers, median(row["Effort"] for row in history)
            if rejection is None and effort / size > effort_limit and defects / size > defect_limit:
                rejection = proposal, peers, effort / size, defects / size
        if usable(proposal):
            history.append(proposal)

    print("NASA93 budget review using the earlier proposal replay")
    print("Each estimate uses the middle result from up to 10 earlier projects closest")
    print("in code size. The CSV order stands in for review order. Historical bug counts")
    print("are estimates of expected bugs.")

    print("\nWhy will this project take so much staff time?")
    if expensive:
        effort, proposal, peers, typical = expensive
        sizes = [row["Kloc"] for row in peers]
        efforts = [row["Effort"] for row in peers]
        print(f"  Project {project_label(proposal)} has the highest effort estimate in the")
        print(f"  replay at {effort:,.1f} staff-months. The typical earlier project at the")
        print(f"  time of review used {typical:,.1f} staff-months.")
        print(f"  The proposal calls for {proposal['Kloc']:g} thousand lines of code. Its")
        print(f"  {len(peers)} closest size matches delivered {min(sizes):g} to {max(sizes):g}")
        print(f"  thousand lines and used {min(efforts):,.1f} to {max(efforts):,.1f}")
        print(f"  staff-months. Half the matches used at least {effort:,.1f} staff-months.")
    else:
        print("  No proposal had a usable code-size estimate.")

    print("\nWhy recommend rejecting this proposal?")
    if rejection:
        proposal, peers, effort_rate, defect_rate = rejection
        print(f"  Reject project {project_label(proposal)} as submitted under the replay rule.")
        print(f"  For each thousand lines of code, expect {effort_rate:.1f} staff-months")
        print(f"  and {defect_rate:.1f} bugs. Both exceed the screening limits of")
        print(f"  {effort_limit:.1f} staff-months and {defect_limit:.1f} expected bugs")
        print("  per thousand lines. The limits come from the upper third of the starting")
        print("  history for each measure and stand in for budget and quality limits.")
        print("  The five closest past projects, in order of similarity by code size:")
        for peer in peers[:5]:
            print(f"    Project {project_label(peer)} | {peer['Kloc']:g} thousand lines"
                  f" | {peer['Effort']:,.1f} staff-months used"
                  f" | {peer['Defects']:,.0f} expected bugs")
    else:
        print("  No proposal exceeded both screening limits.")


if __name__ == "__main__":
    main()
