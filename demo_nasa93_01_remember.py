"""Report NASA project trade-offs and historical budget profiles."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits

DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, BUGS = "Kloc+", "Effort-", "Defects-"
DRIVERS = {
    "pmat": "process maturity", "rely": "required reliability",
    "data": "database size", "cplx": "product complexity",
    "time": "runtime constraints", "stor": "memory constraints",
    "pvol": "platform volatility", "acap": "analyst capability",
    "pcap": "programmer capability", "apex": "application experience",
    "plex": "platform experience", "ltex": "language and tool experience",
    "tool": "software tool use", "sced": "schedule allowance",
}
RATINGS = {"vl": "very low", "l": "low", "n": "nominal", "h": "high",
           "vh": "very high", "xh": "extra high"}


def print_tradeoffs(projects):
    goals = [c for c in projects if c.endswith(("+", "-"))]
    complete = projects.dropna(subset=goals)
    directions = [1 if c.endswith("+") else -1 for c in goals]
    scores = complete[goals].to_numpy(dtype=float) * directions
    better = scores[:, None, :] > scores[None, :, :]
    dominates = better.any(axis=2) & ~better.transpose(1, 0, 2).any(axis=2)
    leaders = complete.loc[~dominates.any(axis=0)].sort_values(SIZE)

    print("Which projects delivered the best trade-offs?")
    print(f"  {len(leaders)} of {len(complete)} projects with complete results made the shortlist.")
    print("  Each is unbeaten. No other project delivered at least as much code with")
    print("  at most as much effort and as few bugs, while improving at least one measure.")
    for goal, description, best in (
        (SIZE, "Most code", "max"),
        (EFFORT, "Least effort", "min"),
        (BUGS, "Fewest defects", "min"),
    ):
        winners = complete.loc[complete[goal].eq(complete[goal].agg(best)), "idX"]
        print(f"  {description} | Project " + ", ".join(winners))
    print("  CSV line numbers include the header and distinguish repeated project IDs.")
    for line, row in leaders.iterrows():
        print(f"  Project {row['idX']} (line {line}) | {row[SIZE]:g} thousand lines of code | "
              f"{row[EFFORT]:g} staff-months | {row[BUGS]:g} recorded defects")


def print_budget_profiles(projects):
    drivers = projects[list(DRIVERS)].fillna("unknown")
    encoded = OneHotEncoder().fit_transform(drivers)
    with threadpool_limits(limits=1):
        labels = KMeans(n_clusters=4, n_init=10, random_state=42).fit_predict(encoded)

    print("\nWhat types of projects can we budget for differently?")
    print("  Four groups based on project ratings such as reliability and team experience.")
    print("  Use each group's historical median effort as a starting reference and the")
    print("  middle half of its effort records to see how much budgets have varied.")
    baseline = drivers.stack().groupby(level=1).value_counts(normalize=True)
    groups = projects.groupby(labels)
    for label in groups[EFFORT].median().sort_values().index:
        group = groups.get_group(label)
        ratings = drivers.loc[group.index].stack().groupby(level=1).value_counts(normalize=True)
        distinctive = ratings.sub(baseline, fill_value=0).nlargest(2)
        name = " / ".join(f"{RATINGS.get(rating, rating).capitalize()} {DRIVERS[field]}"
                          for field, rating in distinctive.index)
        size, effort, bugs = group[[SIZE, EFFORT, BUGS]].median()
        low, high = group[EFFORT].quantile([0.25, 0.75])
        print(f"  {name} ({len(group)} projects)")
        print(f"    Medians | {size:g} thousand lines of code | {effort:g} staff-months | "
              f"{bugs:g} recorded defects")
        print(f"    Middle half of effort records | {low:g} to {high:g} staff-months")
        print("    CSV lines " + ", ".join(map(str, group.index)))


def main():
    projects = pd.read_csv(DATA, dtype=str, skipinitialspace=True).apply(
        lambda column: column.str.strip()
    ).replace("?", np.nan)
    for column in projects:
        if column[0].isupper() and not column.endswith("X"):
            projects[column] = pd.to_numeric(projects[column])
    projects.index = pd.RangeIndex(2, len(projects) + 2)
    print_tradeoffs(projects)
    print_budget_profiles(projects)


if __name__ == "__main__":
    main()
