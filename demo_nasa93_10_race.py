"""Replay NASA93 budgeting and staffing decisions against Morgan's rules."""

from math import log
from pathlib import Path
from statistics import mean, median

import ezr
from demo_marketing_02_guess import fit, guess
from demo_nasa93_04_flow import INPUTS, TARGETS, estimate
from demo_nasa93_07_choose import SETUP


def effort_race(names, projects):
    inputs = [names.index(name) for name in INPUTS]
    effort = names.index(TARGETS[0])
    errors = []
    for i, project in enumerate(projects):
        past = projects[:i] + projects[i + 1:]
        history = fit(names, past, INPUTS, TARGETS[:1])
        proposal = [project[j] for j in inputs]
        baseline = proposal[0] * median(row[effort] / row[inputs[0]] for row in past)
        predicted = guess(history, proposal, history.y[0])
        errors.append((predicted - project[effort], baseline - project[effort]))

    advice, size_only = (mean(map(abs, column)) for column in zip(*errors))
    answer = ("Yes" if advice < size_only else "No" if advice > size_only else "They tied")
    print("Does our effort estimate beat the code-size rule?")
    print(f"{answer}. Across {len(errors)} projects, the average miss was "
          f"{advice:,.1f} staff-months with our estimate and {size_only:,.1f} with size alone.")
    print("We estimated each project using the other projects. The size rule multiplies "
          "code size by their median staff-months per thousand lines. Our estimate averages "
          "up to 25 projects closest in size, complexity, required reliability, application "
          "experience and database size rating. Delivered size stands in for proposed size.")


def staffing_race(names, projects):
    size, reliability, analyst, programmer = map(names.index, ("Kloc", "rely", "acap", "pcap"))
    outcomes = [names.index(name) for name in TARGETS]
    inputs = (*INPUTS, *(field for field in SETUP if field not in INPUTS))
    profile_columns = [names.index(name) for name in inputs]

    def rates(project):
        return [project[i] / project[size] for i in outcomes]

    eligible = [row for row in projects if all(row[i] != "?" for i in
                (*outcomes, reliability, analyst, programmer))]
    groups = [(row, [row]) for row in eligible if row[analyst] == row[programmer] == "vh"]
    for row in eligible:
        if row[analyst] == row[programmer] == "vh":
            continue
        matches = [(top, pool) for top, pool in groups if top[reliability] == row[reliability]
                   and top[size] / 2 <= row[size] <= top[size] * 2]
        if matches:
            _, pool = min(matches, key=lambda pair: abs(log(pair[0][size] / row[size])))
            pool.append(row)

    print("\nDoes our advice beat staffing with top-rated people?")
    print("Top-rated means very high analyst and programmer capability. Each such project "
          "competes with alternatives at the same required reliability and within a factor "
          "of two in code size. Alternatives go to the closest eligible group by size.")
    results = []
    for top, pool in groups:
        past = [row for row in eligible if row not in pool]
        if len(pool) < 2 or not past:
            continue
        training = [[*row, *rates(row)] for row in past]
        rate_names = ("EffortRate-", "DefectRate-")
        history = fit([*names, *rate_names], training, inputs, rate_names)
        scales = [median(row[col.at] for row in history.rows) or 1 for col in history.y]

        def score(row):
            predictions = estimate(history, [row[i] for i in profile_columns])
            return sum(value / scale for value, scale in zip(predictions, scales))

        pick = min(pool, key=score)
        results.append((rates(pick), rates(top), pick is not top))

    if not results:
        print("The records have too few comparable projects to answer.")
        return
    print("For each group, we used only projects outside that group to predict effort "
          "and defects per thousand lines. We picked the lowest combined prediction "
          "after dividing each rate by its typical value in those other projects.")
    print(f"The advice chose a different setup in {sum(change for _, _, change in results)} "
          f"of {len(results)} comparable groups, out of {len(groups)} top-rated projects.")
    comparisons = []
    for i, unit in enumerate(("staff-months", "defects")):
        advice = mean(pick[i] for pick, _, _ in results)
        baseline = mean(top[i] for _, top, _ in results)
        comparisons.append(advice - baseline)
        print(f"  Recorded {unit} per thousand lines — {advice:,.2f} with our advice "
              f"versus {baseline:,.2f} with top-rated staffing.")
    if max(comparisons) <= 0 and min(comparisons) < 0:
        print("Yes in this replay. The advice improved at least one outcome and matched or improved the other.")
    elif min(comparisons) < 0:
        print("Mixed results. The advice improved one outcome and worsened the other.")
    else:
        print("The advice showed no improvement in this replay.")
    print("The staffing comparison covers a small set of historical projects. "
          "It cannot tell us what would happen if we restaffed a project.")


def main():
    source = ezr.csv(str(Path(__file__).with_name("data") / "nasa93dem.csv"))
    names = next(source)
    size, effort = map(names.index, ("Kloc+", TARGETS[0]))
    names[size] = "Kloc"
    projects = [row for row in source if row[size] != "?" and row[size] > 0 and row[effort] != "?"]
    if len(projects) < 2:
        print("Too few projects with recorded code size and effort to run the comparisons.")
        return
    effort_race(names, projects)
    staffing_race(names, projects)


if __name__ == "__main__":
    main()
