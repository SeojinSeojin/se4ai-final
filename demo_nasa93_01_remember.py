"""Summarize delivery trade-offs and historical budgeting profiles for NASA93."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
DRIVER_NAMES = {
    "prec": "familiarity with similar projects", "flex": "development flexibility",
    "resl": "architecture and risk resolution", "team": "team cohesion",
    "pmat": "process maturity", "rely": "required reliability",
    "data": "database size", "cplx": "product complexity",
    "ruse": "required reuse", "docu": "documentation needs",
    "time": "execution time constraints", "stor": "storage constraints",
    "pvol": "platform volatility", "acap": "analyst capability",
    "pcap": "programmer capability", "pcon": "personnel continuity",
    "apex": "application experience", "plex": "platform experience",
    "ltex": "language and tool experience", "tool": "software tool support",
    "site": "multisite development support", "sced": "schedule rating",
}
RATINGS = {
    "vl": "very low", "l": "low", "n": "nominal", "h": "high",
    "vh": "very high", "xh": "extra high", "missing": "unrecorded",
}


def read_projects():
    projects = pd.read_csv(DATA, dtype=str)
    projects.columns = projects.columns.str.strip()
    for column in projects:
        values = projects[column].str.strip().replace({"?": np.nan, "": np.nan})
        projects[column] = pd.to_numeric(values) if column[0].isupper() else values
    repeated_ids = projects["idX"].duplicated(keep=False)
    projects["projectX"] = projects["idX"].fillna("Unknown")
    for index in projects.index[repeated_ids | projects["idX"].isna()]:
        projects.at[index, "projectX"] += f" [record {index + 1}]"
    return projects


def show_delivery_tradeoffs(projects):
    goals = [column for column in projects if column.endswith(("+", "-"))]
    complete = projects.dropna(subset=goals)
    direction = np.array([1 if column.endswith("+") else -1 for column in goals])
    scores = complete[goals].to_numpy() * direction
    # Entry [i, j] means project i beats j on at least one goal and ties
    # or beats it on every other goal.
    dominates = (scores[:, None] >= scores).all(axis=2) & (
        scores[:, None] > scores
    ).any(axis=2)
    frontier = complete.loc[~dominates.any(axis=0)].sort_values(SIZE, ascending=False)

    print("1. Which projects delivered the strongest trade-offs?")
    print(
        f"{len(frontier)} of {len(complete)} projects with recorded outcomes are on "
        "the Pareto frontier. For each one, no other project delivered at least "
        "as much code with as little effort and as few defects while improving "
        "at least one of those measures."
    )
    if len(complete) < len(projects):
        print(f"Missing outcomes excluded {len(projects) - len(complete)} projects.")
    for column, description, pick in [
        (SIZE, "Most code", frontier[SIZE].max()),
        (EFFORT, "Least effort", frontier[EFFORT].min()),
        (DEFECTS, "Fewest defects", frontier[DEFECTS].min()),
    ]:
        ids = ", ".join(frontier.loc[frontier[column].eq(pick), "projectX"])
        print(f"  {description} among these projects — {ids}")
    print(f"{'Project':>15} {'1,000 lines of code':>19} {'Staff-months':>14} {'Defects':>10}")
    for project_id, size, effort, defects in frontier[
        ["projectX", SIZE, EFFORT, DEFECTS]
    ].itertuples(index=False, name=None):
        print(f"{project_id:>15} {size:>19,.6g} {effort:>14,.6g} {defects:>10,.0f}")


def cluster_projects(drivers):
    numeric = [column for column in drivers if column[0].isupper()]
    symbolic = [column for column in drivers if column[0].islower()]
    features = ColumnTransformer(
        [
            ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
            ("symbolic", make_pipeline(
                SimpleImputer(strategy="constant", fill_value="missing"),
                OneHotEncoder(),
            ), symbolic),
        ],
        # A categorical mismatch changes two one-hot entries. Scale it
        # to contribute one unit of squared distance.
        transformer_weights={"symbolic": 1 / np.sqrt(2)},
    ).fit_transform(drivers)
    candidates = []
    with threadpool_limits(limits=1):
        for count in range(3, 6):
            labels = KMeans(n_clusters=count, n_init=20, random_state=42).fit_predict(features)
            if np.bincount(labels, minlength=count).min() >= 5:
                candidates.append((silhouette_score(features, labels), labels))
    if not candidates:
        raise ValueError("No grouping of three to five types had five projects in every type.")
    return max(candidates, key=lambda candidate: candidate[0])[1]


def describe_type(group, overall, drivers):
    """Find ratings that distinguish the type from the full project history."""
    descriptors = []
    for column in drivers:
        if column[0].isupper():
            continue
        ratings = group[column].fillna("missing").value_counts(normalize=True)
        baseline = overall[column].fillna("missing").value_counts(normalize=True)
        rating = (ratings - baseline.reindex(ratings.index)).idxmax()
        share = ratings[rating]
        descriptors.append((share - baseline[rating], column, rating, share))
    return sorted(descriptors, reverse=True)[:2]


def show_budget_types(projects):
    drivers = projects[[column for column in projects if not column.endswith(("+", "-", "X"))]]
    labels = cluster_projects(drivers)
    groups = [projects.loc[labels == label] for label in np.unique(labels)]
    groups.sort(key=lambda group: group[EFFORT].median())

    print(f"\n2. {len(groups)} project types for budgeting")
    if projects["idX"].duplicated().any():
        print("Record numbers distinguish projects that share an ID in the CSV.")
    print(
        "Types are based on recorded project ratings such as reliability, complexity "
        "and team capability. The grouping used no size, effort or defect outcomes. "
        "Ratings in each name are more common in that type than in the full history."
    )
    print(
        "Use the median effort as a starting point for a similar project and the "
        "middle 50% as historical context. Check typical code size before applying "
        "these staff-month figures to a new project."
    )
    for group in groups:
        descriptors = describe_type(group, projects, drivers)
        name = " / ".join(
            f"{DRIVER_NAMES.get(column, column)} ({RATINGS.get(rating, rating)})"
            for _, column, rating, _ in descriptors
        )
        print(f"\n{name.capitalize()} — {len(group)} projects")
        for _, column, rating, share in descriptors:
            print(
                f"  {share:.0%} rated {RATINGS.get(rating, rating)} for "
                f"{DRIVER_NAMES.get(column, column)}"
            )
        for column, unit in [
            (EFFORT, "staff-months"), (SIZE, "thousand lines of code"),
            (DEFECTS, "defects"),
        ]:
            values = group[column].dropna()
            if values.empty:
                print(f"  {unit.capitalize()} unavailable")
                continue
            low, median, high = values.quantile([0.25, 0.5, 0.75])
            print(f"  Median {median:,.1f} {unit} (middle 50% {low:,.1f}–{high:,.1f})")
        print(f"  Project IDs — {', '.join(group['projectX'])}")


def main():
    projects = read_projects()
    print(f"NASA software project history — {len(projects)} projects\n")
    show_delivery_tradeoffs(projects)
    show_budget_types(projects)


if __name__ == "__main__":
    main()
