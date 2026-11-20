"""Summarize historical NASA project trade-offs and budgeting groups."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, BUGS = "Kloc+", "Effort-", "Defects-"
DRIVERS = dict(zip(
    "prec flex resl team pmat rely data cplx ruse docu time stor pvol "
    "acap pcap pcon apex plex ltex tool site sced".split(),
    [
        "precedent", "development flexibility", "architecture and risk resolution",
        "team cohesion", "process maturity", "required reliability", "database size",
        "product complexity", "required reuse", "documentation requirements",
        "execution-time constraint", "storage constraint", "platform volatility",
        "analyst capability", "programmer capability", "personnel continuity",
        "application experience", "platform experience", "language and tool experience",
        "software tool support", "multisite development", "schedule rating",
    ],
))
RATINGS = dict(vl="very low", l="low", n="nominal", h="high", vh="very high",
               xh="extra high")


def read_projects():
    projects = pd.read_csv(DATA, dtype=str)
    for name in projects:
        values = projects[name].str.strip().replace("?", np.nan)
        projects[name] = pd.to_numeric(values) if name[0].isupper() else values
    # The source repeats an ID. Preserve both records and identify their CSV lines.
    projects["Project labelX"] = projects["idX"]
    repeated = projects["idX"].duplicated(keep=False)
    projects.loc[repeated, "Project labelX"] += projects.index[repeated].map(
        lambda index: f" (line {index + 2})"
    )
    return projects


def show_tradeoffs(projects):
    goals = [name for name in projects if name.endswith(("+", "-"))]
    complete = projects.dropna(subset=goals)
    directions = np.array([1 if name.endswith("+") else -1 for name in goals])
    scores = complete[goals].to_numpy() * directions
    # A row dominates another if it matches or beats it on every goal
    # and strictly improves at least one goal.
    dominates = (scores[:, None] >= scores).all(axis=2)
    dominates &= (scores[:, None] > scores).any(axis=2)
    frontier = complete.loc[~dominates.any(axis=0)].sort_values(SIZE, ascending=False)

    print("1. Which projects delivered the best trade-offs?")
    print("Each project below has a trade-off worth considering. No other project")
    print("matched or beat it on software size, effort and defects while improving")
    print("at least one of the three. The list is ordered by software size.")
    print(f"Compared {len(complete)} of {len(projects)} projects with all three outcomes.")
    print(f"{len(frontier)} projects are on this list.")
    largest = frontier.iloc[0]
    fewest_bugs = frontier.loc[frontier[BUGS].idxmin()]
    min_effort = frontier[EFFORT].min()
    lowest_effort = ", ".join(frontier.loc[frontier[EFFORT].eq(min_effort), "Project labelX"])
    print(f"Project {largest['Project labelX']} delivered the most code "
          f"({largest[SIZE]:,.1f} thousand lines).")
    print(f"Projects {lowest_effort} tied for least effort ({min_effort:,.1f} staff-months).")
    print(f"Project {fewest_bugs['Project labelX']} had the fewest defects "
          f"({fewest_bugs[BUGS]:,.0f}).")
    print(f"{'Project':>14} {'1,000 lines':>12} {'Staff-months':>13} {'Defects':>9}")
    for project, size, effort, bugs in frontier[["Project labelX", SIZE, EFFORT, BUGS]].itertuples(
        index=False, name=None
    ):
        print(f"{project:>14} {size:>12,.1f} {effort:>13,.1f} {bugs:>9,.0f}")


def show_groups(projects):
    inputs = [name for name in projects if not name.endswith(("+", "-", "X"))]
    numeric = [name for name in inputs if name[0].isupper()]
    symbolic = [name for name in inputs if name[0].islower()]
    preprocess = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("symbolic", make_pipeline(
            SimpleImputer(strategy="constant", fill_value="missing"), OneHotEncoder()
        ), symbolic),
    ])
    model = make_pipeline(preprocess, KMeans(n_clusters=4, n_init=30, random_state=93))
    with threadpool_limits(limits=1):
        labels = model.fit_predict(projects[inputs])

    print("\n2. Four project types for budgeting")
    print("Groups use project ratings available for planning. Software size, effort")
    print("and defects are historical outcomes summarized after grouping.")
    print("Use the historical effort median as a starting point for comparable work.")
    print("The middle half of past effort shows how much budgets can vary.")

    groups = sorted(projects.groupby(labels), key=lambda pair: pair[1][EFFORT].median())
    for number, (_, group) in enumerate(groups, 1):
        traits = []
        for name in symbolic:
            shares = group[name].value_counts(normalize=True, dropna=False)
            for rating, share in shares.items():
                if pd.isna(rating) or share < 0.5:
                    continue
                overall_share = projects[name].eq(rating).mean()
                traits.append((share - overall_share, share, name, rating))
        traits.sort(reverse=True)
        # Use the most distinctive majority rating as the group's short name.
        _, _, name, rating = traits[0]
        title = f"{RATINGS.get(rating, rating).capitalize()} {DRIVERS.get(name, name)}"
        low, median, high = group[EFFORT].quantile([0.25, 0.5, 0.75])
        print(f"\n{number}. {title} ({len(group)} projects)")
        for _, share, name, rating in traits[:3]:
            print(f"   {DRIVERS.get(name, name).capitalize()} rated "
                  f"{RATINGS.get(rating, rating)} in {share:.0%} of projects.")
        print(f"   Effort median {median:,.1f} staff-months "
              f"(middle half {low:,.1f} to {high:,.1f}).")
        print(f"   Median size {group[SIZE].median():,.1f} thousand lines "
              f"and median defects {group[BUGS].median():,.0f}.")
        print("   Project IDs " + ", ".join(group["Project labelX"]))


if __name__ == "__main__":
    projects = read_projects()
    show_tradeoffs(projects)
    show_groups(projects)
