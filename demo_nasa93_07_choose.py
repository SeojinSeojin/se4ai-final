"""Choose a NASA93 team and process setup with a small outcome lookup budget."""

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsRegressor

from demo_marketing_01_remember import load_customers
from demo_nasa93_04_flow import TARGETS
from demo_nasa93_05_blame import LEVELS

SETUP = ["team", "pmat"]
FILES_PER_SETUP = 3
FLIGHT_BUDGET = 2500


def compare_setups(profiles, outcomes, size, opened):
    results = []
    for (team, maturity), group in profiles.groupby(SETUP):
        # Pick precedents from the project index before opening their outcomes.
        distance = np.log(group["Kloc"] / size).abs()
        closest = distance[distance <= np.log(3)].nsmallest(FILES_PER_SETUP)
        if len(closest) < 2:
            continue
        for line in closest.index:
            if line not in opened:
                opened[line] = outcomes.loc[line]
        history = pd.DataFrame([opened[line] for line in closest.index]).dropna()
        if len(history) < 2:
            continue
        sizes = group.loc[history.index, "Kloc"].to_numpy()
        rates = history.to_numpy() / sizes[:, None]
        model = KNeighborsRegressor(n_neighbors=len(history), weights="distance").fit(
            np.log(sizes).reshape(-1, 1), rates
        )
        effort, defects = model.predict([[np.log(size)]])[0] * size
        results.append({
            "Setup": f"{LEVELS[team].capitalize()} team cohesion, {LEVELS[maturity]} process maturity",
            "Effort": effort, "Defects": defects, "High effort": rates[:, 0].max() * size,
            "Files": len(history),
        })
    return pd.DataFrame(results, columns=["Setup", "Effort", "Defects", "High effort", "Files"])


def show_choice(choice):
    print(f"  {choice['Setup']}.")
    print(f"  Estimated {choice['Effort']:,.0f} staff-months and {choice['Defects']:,.0f} "
          f"recorded defects, based on {choice['Files']} historical projects.")


def main():
    projects = load_customers("nasa93dem.csv")
    profiles = projects[[*SETUP, "rely", "Kloc"]].copy()
    profiles[[*SETUP, "rely"]] = profiles[[*SETUP, "rely"]].apply(
        lambda values: values.str.strip().replace("?", np.nan)
    )
    profiles = profiles.loc[profiles["Kloc"].gt(0)]
    size = profiles["Kloc"].median()
    opened = {}
    general = compare_setups(profiles, projects[list(TARGETS)], size, opened)
    flight = compare_setups(profiles.loc[profiles["rely"].eq("vh")],
                            projects[list(TARGETS)], size, opened)

    print(f"Both choices assume {size:g} thousand lines of code, the historical median.")
    print(f"I used outcomes from {len(opened)} of {len(projects)} project files across both choices.")
    print("For each setup, I looked up at most three projects closest in size, "
          "within a factor of three, and required two complete records.")
    print("The estimates scale each precedent's effort and defects to the planned size, "
          "giving more weight to projects closer in size.")

    print("\nWHICH TEAM AND PROCESS SETUP HAS THE BEST OVERALL RESULTS?")
    if general.empty:
        print("  No setup had enough comparable projects.")
    else:
        # Compare effort and defects on equal footing at the same delivery size.
        rank = general[list(TARGETS)].rank().sum(axis=1)
        leaders = general.loc[rank.eq(rank.min())]
        show_choice(leaders.sort_values(list(TARGETS)).iloc[0])
        print(f"  Compared {len(general)} setups by giving effort and defects equal "
              "weight in the ranking and breaking ties on effort.")

    print("\nWHICH SETUP KEEPS DEFECTS LOW ON A CRITICAL FLIGHT PROJECT?")
    print(f"  I assumed a planning cap of {FLIGHT_BUDGET:,} staff-months and used very high "
          "required reliability as a proxy for flight-critical work.")
    affordable = flight.loc[flight["High effort"].le(FLIGHT_BUDGET)]
    print(f"  Setups with enough comparable records: {len(flight)}. Of those, {len(affordable)} "
          "fit the cap even at their highest size-adjusted historical effort.")
    if affordable.empty:
        print("  No setup has enough evidence to recommend within this cap.")
    else:
        choice = affordable.sort_values(["Defects", "High effort"]).iloc[0]
        show_choice(choice)
        print(f"  Its highest size-adjusted historical effort was "
              f"{choice['High effort']:,.0f} staff-months.")
    print("  These few precedents support a planning estimate. Flight readiness requires "
          "separate evidence about defects that could escape testing.")


if __name__ == "__main__":
    main()
