"""Identify standout NASA projects and historical budgeting groups."""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from demo_marketing_01_remember import DATA as MARKETING_DATA

DATA = MARKETING_DATA.with_name("nasa93dem.csv")
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
DRIVERS = dict(zip(
    "prec flex resl team pmat rely data cplx ruse docu time stor pvol acap pcap "
    "pcon apex plex ltex tool site sced".split(),
    [
        "similarity to past projects", "development flexibility", "early risk resolution",
        "team cohesion", "process maturity", "required reliability", "database size",
        "product complexity", "required reuse", "documentation needs",
        "runtime constraints", "memory constraints", "platform volatility",
        "analyst capability", "programmer capability", "staff continuity",
        "application experience", "platform experience", "language and tool experience",
        "software tool support", "multisite development rating", "schedule compression",
    ],
))
RATINGS = dict(vl="very low", l="low", n="nominal", h="high", vh="very high", xh="extra high")


def print_standouts(projects):
    goals = [column for column in projects if column.endswith(("+", "-"))]
    complete = projects.dropna(subset=goals)
    directions = np.array([1 if column.endswith("+") else -1 for column in goals])
    scores = complete[goals].to_numpy() * directions
    at_least_as_good = scores[:, None, :] >= scores[None, :, :]
    better = scores[:, None, :] > scores[None, :, :]
    dominated = (at_least_as_good.all(axis=2) & better.any(axis=2)).any(axis=0)
    standouts = complete.loc[~dominated].sort_values(SIZE, ascending=False)

    print("Which past projects delivered the best trade-offs?")
    print(f"  {len(standouts)} of {len(complete)} projects with complete outcomes stand out.")
    print("  Each one would require a trade-off to beat on code delivered, effort or defects.")
    for column, description in [
        (SIZE, "Most code delivered"), (EFFORT, "Least effort"), (DEFECTS, "Fewest defects"),
    ]:
        best = standouts[column].max() if column.endswith("+") else standouts[column].min()
        ids = standouts.loc[standouts[column].eq(best), "idX"].astype(str)
        print(f"  {description} — project IDs {', '.join(ids)}.")
    print(f"  {'Project':>7} | {'1,000 lines of code':>19} | {'Staff-months':>12} | {'Defects':>8}")
    for project, size, effort, defects in standouts[["idX", SIZE, EFFORT, DEFECTS]].itertuples(index=False):
        print(f"  {project:>7} | {size:19,.2f} | {effort:12,.1f} | {defects:8,.0f}")


def print_budget_groups(projects):
    features = [column for column in projects if not column.endswith(("+", "-", "X"))]
    numeric = [column for column in features if column[0].isupper()]
    symbolic = [column for column in features if column[0].islower()]
    preprocessing = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("symbolic", make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder()), symbolic),
    ])
    model = make_pipeline(preprocessing, KMeans(n_clusters=4, n_init=20, random_state=42))
    labels = model.fit_predict(projects[features])
    groups = projects.groupby(labels)
    medians = groups[[SIZE, EFFORT, DEFECTS]].median().sort_values(EFFORT)
    effort_range = groups[EFFORT].quantile([0.25, 0.75]).unstack()

    print(f"\nWhat project types can we budget for? ({len(projects)} projects)")
    print("  Four groups based on project, team and development ratings.")
    print("  Use each group's median staff-months as a starting point for similar work.")
    print("  The middle half of past effort shows how much budgets can vary within a group.")
    repeated_ids = projects["idX"].duplicated(keep=False)
    for label, (size, effort, defects) in medians.iterrows():
        group = groups.get_group(label)
        signals = []
        for column, rating in group[symbolic].mode().iloc[0].dropna().items():
            share = group[column].eq(rating).mean()
            overall = projects[column].eq(rating).mean()
            signals.append((share - overall, DRIVERS.get(column, column), RATINGS.get(rating, rating)))
        traits = [f"{rating} {driver}" for _, driver, rating in sorted(signals, reverse=True)[:3]]
        low, high = effort_range.loc[label]
        print(f"\n  {traits[0].capitalize()} ({len(group)} projects)")
        print(f"    Common ratings include {', '.join(traits[1:])}.")
        print(f"    Median effort {effort:,.1f} staff-months, middle half {low:,.1f}–{high:,.1f}.")
        print(f"    Median delivery {size:,.1f} thousand lines of code and {defects:,.0f} defects.")
        ids = [
            f"{project} (CSV line {index + 2})" if repeated_ids[index] else str(project)
            for index, project in group["idX"].items()
        ]
        print(f"    Project IDs {', '.join(ids)}")


def main():
    projects = pd.read_csv(DATA, skipinitialspace=True, na_values="?")
    print_standouts(projects)
    print_budget_groups(projects)


if __name__ == "__main__":
    main()
