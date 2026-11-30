"""Choose NASA team and process ratings with a limited outcome lookup budget."""

import numpy as np
import pandas as pd

from demo_nasa93_01_remember import DATA, DEFECTS, DRIVERS, EFFORT, RATINGS, SIZE
from demo_nasa93_02_guess import effort_defect_model
from demo_nasa93_04_flow import FEATURES

PROJECT = "idX"
SETUP = ["team", "pmat", "acap", "pcap", "tool", "sced"]
GOALS = [SIZE, EFFORT, DEFECTS]
FLIGHT_SIZE = 50  # Illustrative scope in thousands of lines of code.
LOOKUP_LIMIT = 30


def scenarios(profiles):
    """Compare observed setups against the same project ratings in each scenario."""
    context = profiles[FEATURES].mode().iloc[0]
    setups = profiles.dropna(subset=SETUP).drop_duplicates(SETUP)[SETUP]
    return setups.reindex(columns=FEATURES).assign(
        **context.drop(SETUP).to_dict()
    )


def choose(profiles, lookup):
    rng = np.random.default_rng(42)
    flight = profiles.loc[profiles["rely"].eq("vh")]
    flight_ids = flight[PROJECT].unique()
    other_ids = profiles.loc[~profiles[PROJECT].isin(flight_ids), PROJECT].unique()
    batch = np.r_[rng.choice(flight_ids, 3, replace=False),
                  rng.choice(other_ids, 9, replace=False)]
    general_options, flight_options = scenarios(profiles), scenarios(flight)
    opened = set()
    history = pd.DataFrame()
    budget = None
    previous, repeats = None, 0
    model = effort_defect_model()

    while len(batch):
        opened.update(batch)
        outcomes = lookup(batch).dropna(subset=GOALS)
        history = pd.concat([history, outcomes.loc[outcomes[SIZE].gt(0)]])
        rates = history[[EFFORT, DEFECTS]].div(history[SIZE], axis=0)
        if budget is None:
            # Fix the planning ceiling from the initial files before ranking setups.
            flight_rates = rates.loc[history["rely"].eq("vh"), EFFORT]
            budget = (flight_rates.groupby(history[PROJECT]).median()
                      .quantile(0.75) * FLIGHT_SIZE)
        model.fit(history[FEATURES], np.column_stack([history[GOALS], rates]))
        overall = pd.DataFrame(model.predict(general_options)[:, :3],
                               index=general_options.index, columns=GOALS).clip(lower=0)
        # Give each goal equal weight by averaging its percentile rank.
        score = balance(overall)
        general_pick = score.idxmin()
        estimates = flight_estimates(model, flight_options)
        affordable = estimates.loc[estimates[EFFORT].le(budget)]
        flight_pick = (None if affordable.empty else
                       affordable.sort_values([DEFECTS, EFFORT]).index[0])

        current = (general_pick, flight_pick)
        repeats = repeats + 1 if current == previous else 0
        if repeats == 2 or len(opened) >= LOOKUP_LIMIT:
            break
        previous = current

        remaining = profiles.loc[~profiles[PROJECT].isin(opened)]
        if remaining.empty:
            break
        # Review a promising general project, a relevant flight analogue, and
        # one random file so early predictions do not determine every lookup.
        predictions = pd.DataFrame(model.predict(remaining[FEATURES])[:, :3],
                                   index=remaining.index, columns=GOALS)
        next_ids = [remaining.at[balance(predictions).idxmin(), PROJECT]]
        analogues = remaining.loc[remaining["rely"].eq("vh") &
                                  ~remaining[PROJECT].isin(next_ids)]
        if not analogues.empty:
            analogue = flight_estimates(model, analogues[FEATURES])
            analogue = analogue.assign(over_budget=analogue[EFFORT].gt(budget))
            best = analogue.sort_values(["over_budget", DEFECTS, EFFORT]).index[0]
            next_ids.append(remaining.at[best, PROJECT])
        unexplored = remaining.loc[~remaining[PROJECT].isin(next_ids), PROJECT].unique()
        if len(unexplored):
            next_ids.append(rng.choice(unexplored))
        batch = next_ids[:LOOKUP_LIMIT - len(opened)]

    return len(opened), repeats == 2, overall.loc[general_pick], estimates, flight_pick, budget


def balance(estimates):
    return estimates.assign(**{SIZE: -estimates[SIZE]}).rank(pct=True).mean(axis=1)


def flight_estimates(model, options):
    return pd.DataFrame(model.predict(options)[:, 3:].clip(min=0) * FLIGHT_SIZE,
                        index=options.index, columns=[EFFORT, DEFECTS])


def print_setup(row):
    print("  " + ", ".join(f"{DRIVERS[field]} {RATINGS[row[field]]}" for field in SETUP[:3]))
    print("  " + ", ".join(f"{DRIVERS[field]} {RATINGS[row[field]]}" for field in SETUP[3:]))


def main():
    records = pd.read_csv(DATA, skipinitialspace=True, na_values="?")
    profiles = records[[PROJECT, *FEATURES]]
    count, stable, general, flight, pick, budget = choose(
        profiles, lambda ids: records.loc[records[PROJECT].isin(ids), [PROJECT, *FEATURES, *GOALS]]
    )

    print("Which team and process setup gives the best overall results?")
    print_setup(profiles.loc[general.name])
    print(f"  Estimated delivery of {general[SIZE]:,.1f} thousand lines, "
          f"{general[EFFORT]:,.0f} staff-months and {general[DEFECTS]:,.0f} recorded defects.")
    print("  We compare setups at typical project ratings and give equal weight to")
    print("  more code delivered, fewer staff-months and fewer defects.")
    print(f"  The archive replay opened {count} of {profiles[PROJECT].nunique()} project "
          f"files for outcomes, with a limit of {LOOKUP_LIMIT}.")
    if stable:
        print("  Both choices held through two successive rounds of additional files.")
    else:
        print("  The file review ended before both choices held through two successive rounds.")

    print("\nWhich setup gives the fewest defects within the flight budget?")
    print(f"  Assume {FLIGHT_SIZE} thousand lines and use very high required reliability")
    print("  as the proxy for mission-critical flight work. Hold other project ratings")
    print("  at typical values for that group and compare its historically observed setups.")
    print(f"  Use {budget:,.0f} staff-months as a planning ceiling, based on the upper")
    print("  quartile of effort per thousand lines in the three initial very-high-reliability")
    print("  files. The model scales effort and defects per thousand lines to the assumed scope.")
    if pick is None:
        cheapest = flight.sort_values(EFFORT).iloc[0]
        print("  Every setup exceeds the ceiling. The least expensive setup is shown below.")
        print_setup(profiles.loc[cheapest.name])
        print(f"  It is estimated at {cheapest[EFFORT]:,.0f} staff-months and "
              f"{cheapest[DEFECTS]:,.0f} recorded defects.")
    else:
        print_setup(profiles.loc[pick])
        print(f"  Lowest predicted defect count within the ceiling is {flight.at[pick, DEFECTS]:,.0f} "
              f"recorded defects at {flight.at[pick, EFFORT]:,.0f} staff-months.")
    print("  Treat these historical estimates as planning inputs. The archive gives")
    print("  total recorded defects and does not identify which ones shipped.")


if __name__ == "__main__":
    main()
