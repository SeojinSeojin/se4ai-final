"""Explain a NASA93 budget recommendation using earlier projects."""

from pathlib import Path
from statistics import median

import ezr
from demo_marketing_02_guess import NEIGHBORS, neighbor_matches
from demo_nasa93_01_remember import RATINGS
from demo_nasa93_04_flow import LIMITS, TARGETS, advice
from demo_nasa93_05_blame import LABELS


def main():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    table = ezr.Tbl(ezr.csv(str(path)))
    names = table.names
    project_id, year, size, effort, defects = map(
        names.index, ("idX", "YearX", "Kloc+", *TARGETS)
    )
    features = ("Kloc+", *(col.txt for col in table.x))
    records = [(row[project_id], row) for row in table.rows]
    complete = [(number, row) for number, row in records
                if "?" not in (row[size], row[effort], row[defects])]

    def matches(history, proposal, fields):
        return next(neighbor_matches(names, history, [proposal], fields, TARGETS[0]))[2]

    def effort_drivers(history, proposal, baseline):
        effects = []
        for field in features:
            value = proposal[1][names.index(field)]
            if value == "?":
                continue
            comparison = matches(history, proposal, tuple(name for name in features if name != field))
            estimate = median(past[effort] for _, past in comparison)
            if estimate < baseline:
                label = (f"code size ({value:,.1f} thousand lines)" if field == "Kloc+" else
                         f"{LABELS[field]} ({RATINGS.get(value, value)})")
                effects.append((baseline - estimate, label, estimate))
        return sorted(effects, reverse=True)[:3]

    for number, row in sorted(records, key=lambda record: record[1][year]):
        history = [(key, past) for key, past in complete if past[year] < row[year]]
        if row[size] == "?" or len(history) <= NEIGHBORS:
            continue
        inputs = row.copy()
        inputs[effort] = inputs[defects] = "?"
        proposal = number, inputs
        peers = matches(history, proposal, features)
        forecast = tuple(median(past[col] for _, past in peers) for col in (effort, defects))
        if forecast[0] > LIMITS[0]:
            effects = effort_drivers(history, proposal, forecast[0])
            if effects:
                break
    else:
        print("The historical replay found no proposal above the effort limit with a lower estimate after leaving out an input.")
        return

    print("Why do we expect this proposal to be expensive?")
    print("This replay example uses projects from earlier years with both outcomes available.")
    print(f"Project {number} ({row[year]}) proposes {inputs[size]:,.1f} thousand lines "
          f"of code. The median effort among its {len(peers)} closest earlier projects "
          f"was {forecast[0]:,.1f} staff-months, against a limit of {LIMITS[0]:,}.")
    print("We match on proposed code size and project ratings. Leaving out one input "
          "at a time shows which inputs raised the estimate by changing the matches.")
    for _, label, estimate in effects:
        print(f"  Leaving out {label} lowers the estimate to {estimate:,.1f} staff-months.")
    print("These comparisons describe what drives the estimate. Several ratings can vary together.")

    print("\nWhich past projects support the rejection recommendation?")
    print(f"{advice(inputs[size], forecast)} this proposal under the demo limits of "
          f"{LIMITS[0]:,} staff-months and {LIMITS[1]:,} estimated defects. "
          f"The median defect estimate is {forecast[1]:,.0f}.")
    print("The five closest earlier projects are listed in order of similarity. "
          "Defect counts are expert estimates.")
    print("Project | Year | Thousands of lines | Staff-months | Estimated defects")
    for peer_id, past in peers[:5]:
        print(f"{peer_id:>7} | {past[year]:4} | {past[size]:>18,.1f} | "
              f"{past[effort]:>12,.1f} | {past[defects]:>17,}")


if __name__ == "__main__":
    main()
