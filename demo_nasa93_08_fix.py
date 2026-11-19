"""Search historical staffing and process settings for two NASA planning examples."""

from pathlib import Path
from statistics import median, quantiles

import ezr
from demo_marketing_02_guess import fit, predict
from demo_nasa93_04_flow import TARGETS
from demo_nasa93_05_blame import FACTORS, RATINGS


LEVERS = ("team", "pmat", "resl", "acap", "pcap", "pcon", "tool")
LEVEL = {rating: index for index, rating in enumerate(RATINGS)}


def alternatives(model, example, columns, target, limit):
    current = tuple(example[i] for i in columns)
    options = []
    for settings in {tuple(row[i] for i in columns) for row in model.rows}:
        if any(old not in LEVEL or new not in LEVEL or LEVEL[new] < LEVEL[old]
               for old, new in zip(current, settings)):
            continue
        changes = [(name, old, new) for name, old, new in zip(LEVERS, current, settings)
                   if old != new]
        if not changes:
            continue
        scenario = example.copy()
        for i, setting in zip(columns, settings):
            scenario[i] = setting
        estimates = predict(model, scenario)
        steps = sum(abs(LEVEL[old] - LEVEL[new]) for _, old, new in changes)
        if estimates[target] <= limit:
            effort = estimates[TARGETS[0]]
            # Minimize changed ratings for budget and rating steps for quality.
            cost = (len(changes), steps) if target == TARGETS[0] else (steps, len(changes))
            options.append((cost, effort, estimates[target], changes))

    return options


def answer(source, rows, columns, target, benchmark):
    size = source.names.index("Kloc+")
    project = source.names.index("idX")
    outcome = source.names.index(target)
    features = {column.txt for column in source.x} | {"Kloc+"}
    unit = "staff-months" if target == TARGETS[0] else "defects"
    for example in sorted(rows, key=lambda row: row[outcome] / row[size], reverse=True):
        training = [row for row in rows if row is not example]
        limit = benchmark([row[outcome] / row[size] for row in training]) * example[size]
        model = fit(source, training, features, TARGETS)
        baseline = predict(model, example)
        if baseline[target] <= limit or example[outcome] <= limit:
            continue
        options = alternatives(model, example, columns, target, limit)
        if options:
            break
    else:
        print("No above-target example had a tested change that met this benchmark.")
        return

    print(f"Example project {example[project]} at {example[size]:g} thousand lines. "
          f"Forecast {baseline[target]:,.1f} {unit} against a target of {limit:,.1f}.")
    _, effort, estimate, changes = min(options)
    for name, old, new in changes:
        print(f"  Change {FACTORS[name]} from {RATINGS[old]} to {RATINGS[new]}.")
    print(f"Revised forecast is {estimate:,.1f} {unit}.")
    if target == TARGETS[1]:
        before = baseline[TARGETS[0]]
        print(f"Delivery effort forecast goes from {before:,.1f} to {effort:,.1f} staff-months.")


def main():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    source = ezr.Tbl(ezr.csv(str(path)))
    size, effort, defects = map(source.names.index, ("Kloc+", *TARGETS))
    rows = [row for row in source.rows
            if "?" not in (row[size], row[effort], row[defects]) and row[size] > 0]
    if len(rows) < 3:
        print("Too few complete historical projects to estimate budget or defect changes.")
        return
    columns = [source.names.index(name) for name in LEVERS]
    print("These are worked examples from NASA project records. Each forecast averages "
          "up to 30 similar projects, with the example held out. We keep project size "
          "and all other ratings fixed. For each question we show the highest observed "
          "rate among cases forecast to miss the target that have a qualifying change.")
    print("\nWhat is the smallest change that gets the proposal within budget?")
    print("The budget proxy is the median staff-months per thousand lines, scaled to "
          "the proposal. We try observed staffing and process combinations that keep or raise each rating and prefer "
          "changing the fewest ratings.")
    answer(source, rows, columns, TARGETS[0], median)
    print("\nWhat is the cheapest change that gets the team to the best projects' defect levels?")
    print("The target is the lowest-quarter cutoff for defects per thousand lines, "
          "scaled to the team's project. We use total rating steps as a proxy for "
          "implementation cost and use forecast delivery effort to break remaining ties.")
    answer(source, rows, columns, TARGETS[1],
           lambda rates: quantiles(rates, method="inclusive")[0])
    print("\nThese forecasts describe historical comparisons. The records contain no "
          "implementation prices or evidence that the changes cause the forecast improvements.")


if __name__ == "__main__":
    main()
