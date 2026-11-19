"""Explain a NASA93 budget estimate and show the evidence for a rejection."""

from pathlib import Path
from random import Random
from statistics import median

import ezr
from demo_marketing_02_guess import fit
from demo_nasa93_01_remember import DRIVERS, RATINGS
from demo_nasa93_04_flow import INPUTS, PANEL_SIZE, TARGETS, decision, estimate


def main():
    source = ezr.csv(str(Path(__file__).with_name("data") / "nasa93dem.csv"))
    names = next(source)
    names[names.index("Kloc+")] = "Kloc"
    id_at = names.index("idX")
    input_at = [names.index(name) for name in INPUTS]
    outcome_at = [names.index(name) for name in TARGETS]
    projects = [row for row in source if row[input_at[0]] != "?"
                and row[input_at[0]] > 0]
    Random(42).shuffle(projects)
    panel = projects[:PANEL_SIZE]
    past = [row for row in projects[PANEL_SIZE:]
            if all(row[i] != "?" for i in outcome_at)]
    history = fit(names, past, INPUTS, TARGETS)
    limits = tuple(median(row[col.at] / row[0] for row in history.rows)
                   for col in history.y)

    print(f"NASA93 proposal review using {len(past)} historical projects")
    print("The examples come from a held-out sample. Recorded code size stands in for proposed size.")
    print("We average effort and defects from up to 25 past projects closest in code size,")
    print("product complexity, required reliability, team experience, and database size rating.")
    print(f"The review limits are {limits[0]:.2f} staff-months and {limits[1]:.2f} recorded")
    print("defects per 1,000 lines, based on the historical medians. Reject when both limits are exceeded.")

    rejected = []
    for proposal in panel:
        profile = [proposal[i] for i in input_at]
        size = profile[0]
        effort, defects = estimate(history, profile)
        if decision(size, (effort, defects), limits) == "Reject (both limits exceeded)":
            rejected.append((effort - size * limits[0], proposal, profile, effort, defects))
    if not rejected:
        print("The held-out sample had no proposals above both limits.")
        return

    _, proposal, profile, effort, defects = max(rejected, key=lambda entry: entry[0])
    size = profile[0]
    print("The example has the largest projected effort above its review limit among rejections.")

    print(f"\nWhy does proposal {proposal[id_at]} look expensive?")
    print(f"For {size:g} thousand lines, similar projects put the effort estimate at "
          f"{effort:,.1f} staff-months.")
    print(f"The historical effort limit for that size is {size * limits[0]:,.1f} staff-months.")
    effects = []
    for index, field in enumerate(INPUTS[1:], start=1):
        if profile[index] == "?":
            continue
        inputs = INPUTS[:index] + INPUTS[index + 1:]
        comparison = fit(names, past, inputs, TARGETS)
        comparison_effort, _ = estimate(comparison, profile[:index] + profile[index + 1:])
        effects.append((effort - comparison_effort, field, profile[index], comparison_effort))

    for increase, field, rating, comparison_effort in sorted(effects, reverse=True)[:2]:
        if increase > 0:
            print(f"  {DRIVERS[field]} is {RATINGS.get(rating, rating)}. Leaving out that rating")
            print(f"  changes which projects we compare and lowers the estimate to "
                  f"{comparison_effort:,.1f} staff-months.")
    if not any(increase > 0 for increase, *_ in effects):
        print("Dropping any one known rating leaves the effort estimate as high or higher.")
    print("These comparisons show how the ratings influence the estimate. The cost of each")
    print("rating on its own cannot be inferred from the project records.")

    print(f"\nWhy reject proposal {proposal[id_at]}?")
    print(f"The estimates are {effort / size:.2f} staff-months and {defects / size:.2f} defects")
    print("per 1,000 lines. Both exceed the review limits.")
    print("Here are the five closest past projects, in order of similarity, with recorded outcomes.")
    nearest = sorted(zip(past, history.rows),
                     key=lambda pair: ezr.xdist(history, profile, pair[1]))[:5]
    print(f"{'Project':>7}  {'1,000 lines':>11}  {'Staff-months':>12}  {'Defects':>9}  "
          f"{'Staff-months / 1,000 lines':>25}  {'Defects / 1,000 lines':>21}")
    above_both = 0
    for original, row in nearest:
        peer_size = row[0]
        peer_effort, peer_defects = (row[col.at] for col in history.y)
        above_both += peer_effort / peer_size > limits[0] and peer_defects / peer_size > limits[1]
        print(f"{original[id_at]:>7}  {peer_size:>11,g}  {peer_effort:>12,g}  {peer_defects:>9,g}  "
              f"{peer_effort / peer_size:>25.2f}  {peer_defects / peer_size:>21.2f}")
    print(f"{above_both} of these {len(nearest)} projects exceeded both limits at their own sizes.")
    print("The recommendation uses the average outcomes from the full comparison group.")


if __name__ == "__main__":
    main()
