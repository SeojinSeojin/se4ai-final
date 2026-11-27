"""Find small changes to NASA software project plans using historical peers."""

from itertools import product
from statistics import median, quantiles

from demo_marketing_02_guess import similar_customers
from demo_nasa93_01_remember import project_label, read_projects
from demo_nasa93_04_flow import AUDIT, SEED, usable
from demo_nasa93_05_blame import LEVELS, RATINGS

ACTIONS = {**RATINGS, "team": "Team cohesion"}
EDITABLE = ("team", "pmat", "tool", "acap", "pcap", "apex", "plex", "ltex")
RANK = {level: index for index, level in enumerate(LEVELS)}


def estimate(history, proposal, target, features):
    peers, = similar_customers(history, [proposal], features, 10)
    return median(row[target] / row["Kloc"] for row in peers)


def find_fix(history, proposal, target, limit, features):
    options = [
        [None] if proposal[name] is None else sorted({proposal[name]} | {row[name] for row in history
                                  if row[name] is not None and row[name] > proposal[name]})
        for name in EDITABLE
    ]
    plans = []
    for values in product(*options):
        changes = {name: value for name, value in zip(EDITABLE, values)
                   if value != proposal[name]}
        if changes:
            steps = sum(value - proposal[name] for name, value in changes.items())
            plans.append((steps, len(changes), values, changes))

    for _, _, _, changes in sorted(plans):
        rate = estimate(history, dict(proposal, **changes), target, features)
        if rate <= limit:
            return changes, rate


def show_fix(history, proposal, target, limit, features, unit, scale=1, result=None):
    before = estimate(history, proposal, target, features)
    print(f"  Example project {project_label(proposal)} ({proposal['Kloc']:g} thousand lines).")
    print(f"  Estimated {before * scale:,.2f} {unit}. Target at most {limit * scale:,.2f}.")
    if result is None:
        result = find_fix(history, proposal, target, limit, features)
    if result is None:
        print("  No improvement in the ratings tested reached that target.")
        return
    changes, after = result
    levels = tuple(LEVELS.values())
    for name, value in changes.items():
        print(f"  Raise {ACTIONS[name].lower()} from {levels[proposal[name]]} to {levels[value]}.")
    print(f"  Revised estimate is {after * scale:,.2f} {unit}.")


def main():
    projects = list(read_projects())
    if not projects:
        print("The archive contains no projects to compare.")
        return
    columns = tuple(name for name in projects[0]
                    if any(row[name] in RANK for row in projects))
    features = ("Kloc", *columns)
    projects = [dict(row, **{name: RANK.get(row[name]) for name in columns})
                for row in projects]
    print("Each estimate uses the median rate among up to 10 other projects")
    print("matched on code size and project ratings. Code size and requirements stay fixed.")
    print("One rating step counts as one unit of change. The archive gives no prices")
    print("for making changes. Estimated bugs and staff time come from historical comparisons.")

    start = AUDIT + SEED
    history = [row for row in projects[AUDIT:start] if usable(row)]
    complete = [row for row in projects if usable(row)]
    if len(history) < 2:
        print("Too few completed projects to set the review benchmarks.")
        return
    budget = quantiles([row["Effort"] / row["Kloc"] for row in history], n=3)[1]
    bug_target, _, high_bugs = quantiles(
        [row["Defects"] / row["Kloc"] for row in complete], method="inclusive"
    )

    print("\nWhat is the smallest change to bring the proposal within budget?")
    print("  Using the earlier review's upper-third effort cutoff as the budget ceiling.")
    for proposal in projects[start:]:
        if proposal["Kloc"] is None or proposal["Kloc"] <= 0:
            continue
        if estimate(history, proposal, "Effort", features) > budget:
            show_fix(history, proposal, "Effort", budget, features, "staff-months",
                     proposal["Kloc"])
            break
        if usable(proposal):
            history.append(proposal)
    else:
        print("  No example proposal exceeded the budget ceiling.")

    print("\nWhat is the cheapest change to match our best teams on bugs?")
    print("  Using the lowest quarter of expected bug rates as the target.")
    print("  With no team named, using the first example in the highest quarter with a feasible change.")
    for proposal in complete:
        if proposal["Defects"] / proposal["Kloc"] < high_bugs:
            continue
        history = [row for row in complete if row is not proposal]
        if estimate(history, proposal, "Defects", features) > bug_target:
            result = find_fix(history, proposal, "Defects", bug_target, features)
            if result is not None:
                show_fix(history, proposal, "Defects", bug_target, features,
                         "expected bugs per thousand lines", result=result)
                break
    else:
        print("  No high-defect example reached the target with the rating changes tested.")


if __name__ == "__main__":
    main()
