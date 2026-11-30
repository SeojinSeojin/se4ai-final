"""Choose NASA software setups under a simulated project-file lookup budget."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import pairwise_distances
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
LOOKUP_BUDGET = 24
SEED_LOOKUPS = 12
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
SETUP = {
    "prec": "Familiarity with similar projects",
    "flex": "Development flexibility",
    "resl": "Architecture and risk resolution",
    "team": "Team cohesion",
    "pmat": "Process maturity",
    "acap": "Analyst capability",
    "pcap": "Programmer capability",
    "pcon": "Staff continuity",
    "apex": "Application experience",
    "plex": "Platform experience",
    "ltex": "Language and tool experience",
    "tool": "Software tool support",
    "site": "Multisite support",
}
RATINGS = dict(vl="very low", l="low", n="nominal", h="high",
               vh="very high", xh="extra high")


def load_archive():
    archive = pd.read_csv(DATA, dtype=str, keep_default_na=False)
    archive = archive.apply(lambda column: column.str.strip())
    archive = archive.replace({"?": np.nan, "": np.nan})
    profiles = archive.loc[:, [not name.endswith(("X", "+", "-")) for name in archive]].copy()
    goals = [name for name in archive if name.endswith(("+", "-"))]
    for name in profiles:
        if name[0].isupper():
            profiles[name] = pd.to_numeric(profiles[name])

    def lookup(row):
        # Interpret outcomes only when a file is requested.
        return pd.to_numeric(archive.loc[row, goals])

    return profiles, archive["idX"], lookup, goals


def encode(profiles):
    numeric = [name for name in profiles if name[0].isupper()]
    symbolic = [name for name in profiles if name[0].islower()]
    return ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("symbolic", make_pipeline(
            SimpleImputer(strategy="constant", fill_value="unknown"),
            OneHotEncoder(handle_unknown="ignore"),
        ), symbolic),
    ], sparse_threshold=0).fit_transform(profiles)


def compromise(outcomes):
    # Equal weight on the worst gap from the best opened result for each goal.
    # Log scaling reduces the influence of exceptionally large projects.
    values = np.log1p(outcomes)
    direction = np.array([1 if name.endswith("+") else -1 for name in outcomes])
    benefits = values * direction
    span = benefits.max() - benefits.min()
    gaps = (benefits.max() - benefits) / span.replace(0, 1)
    return gaps.max(axis=1)


def search_archive(profiles, flight, lookup, goals):
    encoded = encode(profiles)
    distances = pairwise_distances(encoded)
    # Give every distinct very-high-reliability profile one initial file.
    rng = np.random.default_rng(93)
    shuffled = profiles.loc[rng.permutation(flight)]
    seeds = iter(shuffled.drop_duplicates().index)
    opened = {}
    remaining = list(profiles.index)

    for step in range(min(LOOKUP_BUDGET, len(remaining))):
        row = next(seeds, None)
        if row is None:
            outcomes = pd.DataFrame.from_dict(opened, orient="index", columns=goals).dropna()
            if step < SEED_LOOKUPS or step % 3 == 0 or len(outcomes) < 4:
                row = max(remaining, key=lambda candidate: distances[candidate, list(opened)].min()) if opened else remaining[0]
            else:
                model = RandomForestRegressor(n_estimators=120, min_samples_leaf=2, random_state=93)
                model.fit(encoded[outcomes.index], compromise(outcomes))
                row = remaining[np.argmin(model.predict(encoded[remaining]))]
        opened[row] = lookup(row)
        remaining.remove(row)
    return pd.DataFrame.from_dict(opened, orient="index", columns=goals)


def show_setup(profile):
    for name, label in SETUP.items():
        rating = profile[name]
        print(f"  {label}: {RATINGS.get(rating, rating) if pd.notna(rating) else 'unknown'}")


def choose_flight(profiles, flight, outcomes, project_ids):
    history = outcomes.reindex(flight)[[SIZE, EFFORT, DEFECTS]].dropna()
    history = history.loc[history[SIZE].gt(0)]
    if len(history) < 2:
        print("Too few opened high-reliability files have recorded size, effort and defects.")
        return

    # Compare entire archived profiles, including their workload constraints.
    # Pool the size trend and shrink estimates for sparsely represented profiles.
    features = encode(profiles)
    scope = history[SIZE].median()
    training = np.column_stack([features[history.index], np.log(history[SIZE] / scope)])
    model = Ridge(alpha=1).fit(training, np.log1p(history[[EFFORT, DEFECTS]]))
    candidates = profiles.loc[history.index].drop_duplicates().index
    at_scope = np.column_stack([features[candidates], np.zeros(len(candidates))])
    estimates = pd.DataFrame(np.expm1(model.predict(at_scope)).clip(min=0),
                             index=candidates, columns=[EFFORT, DEFECTS])
    budget = estimates[EFFORT].median()
    eligible = estimates.loc[estimates[EFFORT].le(budget)]
    winner = eligible.sort_values([DEFECTS, EFFORT]).index[0]
    effort, defects = estimates.loc[winner]
    print("Very high or extra high required reliability stands in for critical flight work.")
    print(f"Compared {len(candidates)} historical profiles using {len(history)} opened files "
          f"at a common scope of {scope:g} thousand lines of code.")
    print(f"Planning cap: {budget:,.1f} staff-months, the median estimated effort across "
          "those profiles at that scope.")
    print(f"Use the setup from project {project_ids[winner]} as the starting point. "
          f"It has the lowest estimated defects within the cap among "
          f"{len(eligible)} qualifying profiles.")
    print(f"Estimated effort: {effort:,.1f} staff-months. Estimated defects: {defects:,.0f}.")
    show_setup(profiles.loc[winner])
    print("Estimates reflect each precedent’s workload and constraints. "
          "The archive cannot isolate the effect of changing the team or process.")


def main():
    profiles, project_ids, lookup, goals = load_archive()
    flight = profiles.index[profiles["rely"].isin(["vh", "xh"])]
    outcomes = search_archive(profiles, flight, lookup, goals)
    complete = outcomes.dropna()

    print("1. Best overall setup with a limited file search")
    print(f"Opened {len(outcomes)} of {len(profiles)} project files "
          f"({len(outcomes) / len(profiles):.0%}) using a shared cap for both decisions.")
    print("The search sampled different profiles and used early results to target promising files.")
    if complete.empty:
        print("No opened file recorded all three outcomes.")
    else:
        winner = compromise(complete).idxmin()
        size, effort, defects = complete.loc[winner, [SIZE, EFFORT, DEFECTS]]
        print(f"Use project {project_ids[winner]} as the best observed overall precedent.")
        print(f"It delivered {size:g} thousand lines of code in {effort:,.1f} staff-months "
              f"with {defects:,.0f} recorded defects.")
        print("We chose the project with the smallest worst shortfall across delivered size, "
              "effort and defects, giving each goal equal weight on a scaled basis.")
        show_setup(profiles.loc[winner])

    print("\n2. Critical flight project within a staff-month cap")
    choose_flight(profiles, flight, outcomes, project_ids)


if __name__ == "__main__":
    main()
