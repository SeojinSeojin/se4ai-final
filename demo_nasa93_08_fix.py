"""Find small planning changes for staffing and software quality."""

from itertools import product

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_predict, train_test_split

from demo_marketing_01_remember import load_customers
from demo_nasa93_02_guess import estimate, size_model
from demo_nasa93_05_blame import LEVELS, RATINGS

LEVERS = ["team", "pmat", "tool", "ltex", "plex"]
GRADE = {level: rank for rank, level in enumerate(LEVELS)}


def fix_budget(history, size, budget):
    effort, typical_miss = estimate(history, "Effort", size)
    print(f"The example proposal calls for {size:g} thousand lines and has "
          f"{budget:,} staff-months. The estimate is {effort:,} staff-months.")
    if effort <= budget:
        print("Keep the proposed scope. The staffing estimate fits.")
        return

    # Search every feasible scope at the proposal's planning precision.
    sizes = np.arange(int(np.ceil(history["Kloc"].min() * 10)), round(size * 10)) / 10
    model = size_model().fit(history[["Kloc"]].to_numpy(), history["Effort"])
    estimates = np.ceil(model.predict(sizes.reshape(-1, 1)))
    affordable = np.flatnonzero(estimates <= budget)
    if affordable.size:
        best = affordable[-1]
        print(f"Defer about {(size - sizes[best]) * 1000:,.0f} lines of work. "
              f"At {sizes[best]:g} thousand lines, the estimate is "
              f"{estimates[best]:,.0f} staff-months. This is the smallest cut that "
              "fits the estimate when planning in 100-line increments.")
    else:
        print("No scope cut within the historical size range fits this budget.")
    print(f"The staffing estimate typically missed by {typical_miss:,.0f} staff-months "
          "in tests on past projects.")


def fix_quality(projects, history, examples):
    density = projects["Defects"] / projects["Kloc"]
    features = projects[LEVERS].assign(log_size=np.log(projects["Kloc"]))
    history_features = features.loc[history.index]
    history_density = density.loc[history.index]
    target = history_density.quantile(0.25)
    model = Ridge().fit(history_features, history_density)
    checks = cross_val_predict(Ridge(), history_features, history_density,
                               cv=KFold(5, shuffle=True, random_state=42))
    miss = np.median(np.abs(history_density - checks))

    # Use a high-defect reserved project as the example team.
    line = density.loc[examples.index].idxmax()
    current = features.loc[[line]]
    baseline = max(0, model.predict(current)[0])
    print(f"The example team (CSV line {line}) recorded {density[line]:.1f} defects "
          f"per thousand lines. The best quarter of past projects reached "
          f"{target:.1f} or fewer.")
    print(f"At the current ratings the model estimates {baseline:.1f} per thousand lines.")
    if baseline <= target:
        print("The model already puts this team's ratings in range, so it cannot "
              "identify a change that explains the observed defect rate.")
        return

    ratings = current[LEVERS].iloc[0]
    levels = [sorted(set(history_features[lever]) | {ratings[lever]}) for lever in LEVERS]
    candidates = pd.DataFrame(product(*levels), columns=LEVERS)
    steps = candidates - ratings
    candidates = candidates.loc[steps.ge(0).all(axis=1)].assign(log_size=current["log_size"].iloc[0])
    predictions = model.predict(candidates)
    ranked = candidates.assign(cost=steps.loc[candidates.index].sum(axis=1),
                               defects=predictions).sort_values(["cost", "defects"])
    affordable = ranked.loc[ranked["defects"].le(target)]
    print("Cost means total rating steps across team cohesion, process maturity, "
          "tool support, language and tool experience, and platform experience. "
          "Each step counts equally "
          "because upgrade prices are unavailable. Code size stays fixed. "
          "Each proposed rating was seen in the history.")
    if affordable.empty:
        print("No combination of upgrades in the search reaches the best-quarter rate.")
        return

    best = affordable.iloc[0]
    grades = list(LEVELS.values())
    for lever in LEVERS:
        if best[lever] > ratings[lever]:
            print(f"Raise {RATINGS[lever].lower()} from {grades[int(ratings[lever])]} "
                  f"to {grades[int(best[lever])]}.")

    print(f"That costs {best['cost']:g} rating steps and brings the estimate to "
          f"{max(0, best['defects']):.1f} defects per thousand lines. "
          f"The model typically missed by {miss:.1f} per thousand lines on past projects.")
    print("Use the estimate to choose what to trial. Past projects show associations "
          "and leave the effect of an upgrade uncertain.")


def main():
    projects = load_customers("nasa93dem.csv")
    projects[LEVERS] = projects[LEVERS].apply(lambda values: values.str.strip().map(GRADE))
    projects = projects.loc[projects["Kloc"].gt(0)].dropna(subset=[*LEVERS, "Effort", "Defects"])
    history, examples = train_test_split(projects, test_size=0.2, random_state=42)

    print("WHAT IS THE SMALLEST SCOPE CUT THAT FITS THE STAFFING BUDGET?")
    fix_budget(history, size=100, budget=300)
    print("\nWHAT IS THE CHEAPEST CHANGE TO REACH TOP-QUARTER QUALITY?")
    fix_quality(projects, history, examples)


if __name__ == "__main__":
    main()
