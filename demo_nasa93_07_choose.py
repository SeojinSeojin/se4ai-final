"""Choose NASA93 setups with a limited number of historical outcome lookups."""

import csv

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT, SIZE
from demo_nasa93_02_guess import make_estimator, proposal_drivers
from demo_nasa93_05_blame import LEVELS, RATINGS

SETUP = ["resl", "team", "pmat", "acap", "pcap", "pcon", "tool"]
TARGETS = [SIZE, EFFORT, DEFECTS]
DIRECTIONS = [1, -1, -1]
LOOKUPS = 24


def learn(profiles, lookup):
    """Start broadly, then spend each batch on promising general and flight records."""
    flight = profiles["rely"].eq("vh")
    pending, batch = train_test_split(
        profiles.index, test_size=12, stratify=flight, random_state=42
    )
    reviewed = {}
    while True:
        reviewed.update((line, lookup(line)) for line in batch)
        results = pd.DataFrame.from_dict(reviewed, orient="index", columns=TARGETS)
        complete = results.dropna()
        scaler = MinMaxScaler().fit(complete * DIRECTIONS)
        scores = pd.DataFrame(
            scaler.transform(complete * DIRECTIONS), index=complete.index, columns=TARGETS
        )
        model = make_estimator(profiles.columns).fit(profiles.loc[scores.index], scores)
        if len(reviewed) == LOOKUPS:
            return complete, scores.mean(axis=1).idxmax(), model, scaler

        predictions = pd.DataFrame(
            model.predict(profiles.loc[pending]), index=pending, columns=TARGETS
        )
        general = predictions.mean(axis=1).nlargest(3).index
        flight_candidates = predictions.loc[flight].drop(index=general, errors="ignore")
        flight_pick = flight_candidates[[EFFORT, DEFECTS]].mean(axis=1).nlargest(1).index
        batch = general.append(flight_pick)
        if len(batch) < 4:
            batch = batch.append(predictions.mean(axis=1).drop(batch).nlargest(1).index)
        pending = pending.drop(batch)


def show_setup(profile):
    for rating in SETUP:
        level = profile[rating]
        print(f"  {RATINGS[rating].capitalize()} — {LEVELS.get(level, 'unrecorded')}")


def main():
    with DATA.open(newline="") as source:
        reader = csv.reader(source, skipinitialspace=True)
        header = next(reader)
        rows = list(reader)
    drivers = proposal_drivers(header)
    profiles = pd.read_csv(DATA, usecols=drivers, skipinitialspace=True, na_values="?")
    profiles.index += 2
    target_columns = [header.index(target) for target in TARGETS]

    def lookup(line):
        return pd.to_numeric([rows[line - 2][col] for col in target_columns], errors="coerce")

    results, winner, model, scaler = learn(profiles, lookup)
    size, effort, defects = results.loc[winner]
    print("1. Which team and process setup had the best all-around result?")
    print(f"Reviewed outcomes for {LOOKUPS} of {len(profiles)} projects. After 12 initial "
          "files, the model steered each batch toward promising results.")
    print("We gave equal weight to delivering more code, using fewer staff-months, "
          "and having fewer expected defects, relative to the ranges in the reviewed files.")
    print(f"The strongest reviewed example was CSV line {winner}. It delivered "
          f"{size:,.1f} thousand lines in {effort:,.1f} staff-months, "
          f"with {defects:,.0f} expected defects.")
    show_setup(profiles.loc[winner])

    print("\n2. Which setup minimizes defects for a flight project within budget?")
    flight = profiles.loc[profiles["rely"].eq("vh")]
    context = flight.drop(columns=SETUP)
    reference = context.ne(context.mode().iloc[0]).sum(axis=1).idxmin()
    candidates = flight.drop_duplicates(subset=SETUP).copy()
    candidates[context.columns] = context.loc[reference].to_numpy()
    predictions = pd.DataFrame(
        scaler.inverse_transform(model.predict(candidates)) * DIRECTIONS,
        index=candidates.index, columns=TARGETS,
    )
    reviewed_flight = results.loc[results.index.intersection(flight.index)]
    cap = reviewed_flight[EFFORT].quantile(0.75)
    print(f"Assumed very high required reliability as a proxy for flight and kept "
          f"the other project ratings fixed at CSV line {reference}'s profile.")
    print(f"Used {cap:,.1f} staff-months as a planning ceiling, the upper quartile "
          f"of effort across {len(reviewed_flight)} reviewed very-high-reliability projects.")
    affordable = predictions.loc[predictions[EFFORT].le(cap)]
    if affordable.empty:
        print(f"None of the {len(candidates)} setups fit that ceiling. "
              f"The lowest estimate was {predictions[EFFORT].min():,.1f} staff-months.")
    else:
        best = affordable.sort_values([DEFECTS, EFFORT]).iloc[0]
        print(f"Of {len(candidates)} historically used setups, {len(affordable)} fit the "
              f"ceiling. The lowest-defect option is estimated at {best[DEFECTS]:,.0f} "
              f"defects and {best[EFFORT]:,.1f} staff-months.")
        show_setup(candidates.loc[best.name])
    print("Defect counts in NASA93 are expert estimates. Use the modeled comparison "
          "as a planning benchmark. Flight readiness requires independent verification.")


if __name__ == "__main__":
    main()
