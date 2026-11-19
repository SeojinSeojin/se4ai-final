"""Choose software setups by simulating selective lookups of past results."""

import pandas as pd

from demo_nasa93_01_remember import BUGS, EFFORT, RATINGS, SIZE
from demo_nasa93_02_guess import load_projects, make_estimator
from demo_nasa93_06_justify import DRIVER_NAMES

OUTCOMES = [EFFORT, BUGS]
SETUP = ["team", "pmat", "resl", "acap", "pcap", "apex", "pcon", "tool"]
FLIGHT_SIZE = (50, 80)
FLIGHT_BUDGET = 1800
SEED_SIZE = 8
BATCH_SIZE = 3
LOOKUP_LIMIT = 20
PATIENCE = 2


def describe(row):
    print(f"  Project {row['idX']} (CSV line {row.name + 2}) delivered "
          f"{row[SIZE]:g} thousand lines in {row[EFFORT]:,.1f} staff-months "
          f"with {row[BUGS]:,.0f} recorded defects.")
    for field in SETUP:
        print(f"    {DRIVER_NAMES[field].capitalize()} rated "
              f"{RATINGS.get(row[field], row[field])}")


def find_setup(profiles, inputs, lookup):
    seed = profiles.sample(n=min(SEED_SIZE, len(profiles)), random_state=42)
    reviewed = lookup(seed.index).dropna(subset=OUTCOMES)
    rates = reviewed[OUTCOMES].div(reviewed[SIZE], axis=0)
    baseline = rates.median().where(lambda values: values > 0, 1)
    opened = seed.index
    scores = rates.div(baseline).max(axis=1)
    stale = 0

    # Prioritize files the models expect to do well on both outcomes per KLOC.
    while not scores.empty and len(opened) < min(LOOKUP_LIMIT, len(profiles)):
        pool = profiles.drop(index=opened)
        predicted = pd.DataFrame(index=pool.index)
        for target in OUTCOMES:
            model = make_estimator(inputs).fit(profiles.loc[rates.index, inputs], rates[target])
            predicted[target] = model.predict(pool[inputs])
        ranked = predicted.div(baseline).max(axis=1)
        batch = ranked.nsmallest(min(BATCH_SIZE, LOOKUP_LIMIT - len(opened))).index
        opened = opened.append(batch)
        new = lookup(batch).dropna(subset=OUTCOMES)
        reviewed = pd.concat([reviewed, new])
        rates = reviewed[OUTCOMES].div(reviewed[SIZE], axis=0)
        updated = rates.div(baseline).max(axis=1)
        stale = stale + 1 if updated.min() >= scores.min() else 0
        scores = updated
        if stale == PATIENCE:
            break
    return reviewed.loc[scores.idxmin()] if not scores.empty else None, opened, baseline


def main():
    projects, inputs = load_projects()
    profiles = projects.loc[projects[SIZE].gt(0), [*inputs, "idX"]]

    def lookup(lines):
        return projects.loc[lines, [SIZE, "idX", *SETUP, *OUTCOMES]]

    winner, opened, baseline = find_setup(profiles, inputs, lookup)
    print("Which team and process setup gave the best balance?")
    print(f"  In the archive replay, I checked results from {len(opened)} of "
          f"{len(profiles)} past project records. "
          "I started with a random sample, then used the results to decide which files to open next.")
    if winner is not None:
        print(f"  I compared staff-months and defects per thousand lines of code, "
              f"using starting benchmarks of {baseline[EFFORT]:.1f} staff-months and "
              f"{baseline[BUGS]:.1f} defects per thousand lines. I divided each measure "
              "by its benchmark and chose the project with the smallest worst ratio. "
              "That favors setups that do well on both measures.")
        describe(winner)
    print("  The search stopped after two batches without a better result or at the lookup limit. "
          "The result covers the files checked.")

    print("\nWhich setup had the fewest defects within the flight budget?")
    print(f"  I assumed {FLIGHT_SIZE[0]}–{FLIGHT_SIZE[1]} thousand lines of code and "
          f"a cap of {FLIGHT_BUDGET:,} staff-months. I used very-high required reliability "
          "to identify analogs because the archive has no flight indicator.")
    flight = profiles.loc[profiles["rely"].eq("vh") & profiles[SIZE].between(*FLIGHT_SIZE)]
    evidence = lookup(flight.index).dropna(subset=OUTCOMES)
    affordable = evidence.loc[evidence[EFFORT].le(FLIGHT_BUDGET)].sort_values([BUGS, EFFORT])
    print(f"  I checked all {len(flight)} matching records. {len(affordable)} had both "
          f"results and met the cap. The two searches used "
          f"{len(opened.union(flight.index))} distinct records in total.")
    if affordable.empty:
        print("  The archive search found no qualifying setup within the assumed budget.")
    else:
        describe(affordable.iloc[0])
        under = FLIGHT_BUDGET - affordable.iloc[0][EFFORT]
        print(f"  That left {under:,.1f} staff-months under the cap on the historical project.")
        print("  Use this setup as a planning starting point. The new project's effort, "
              "defect count, and flight readiness still need project-specific evidence.")


if __name__ == "__main__":
    main()
