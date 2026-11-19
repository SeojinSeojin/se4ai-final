"""Summarize historical trade-offs and budget reference groups for NASA93."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
RATINGS = dict(vl="very low", l="low", n="nominal", h="high", vh="very high", xh="extra high")
DRIVERS = {
    "prec": "precedent", "flex": "development flexibility", "resl": "risk resolution",
    "team": "team cohesion", "pmat": "process maturity", "rely": "required reliability",
    "data": "database size", "cplx": "product complexity", "ruse": "required reuse",
    "docu": "documentation needs", "time": "runtime constraint",
    "stor": "storage constraint", "pvol": "platform volatility",
    "acap": "analyst capability", "pcap": "programmer capability",
    "pcon": "personnel continuity", "apex": "applications experience",
    "plex": "platform experience", "ltex": "language and tool experience",
    "tool": "software tool support", "site": "multisite coordination", "sced": "schedule rating",
}


def load_projects():
    projects = pd.read_csv(DATA, dtype=str, skipinitialspace=True)
    for name in projects:
        values = projects[name].str.strip().replace({"?": np.nan, "": np.nan})
        projects[name] = pd.to_numeric(values) if name[0].isupper() else values

    # The source repeats ID 29. Keep both records and identify them by CSV line.
    duplicates = projects["idX"].duplicated(keep=False)
    projects["idX"] = [
        f"{project_id} (CSV line {row + 2})" if repeated else project_id
        for row, (project_id, repeated) in enumerate(zip(projects["idX"], duplicates))
    ]
    return projects


def report_tradeoffs(projects):
    goals = [name for name in projects if name.endswith(("+", "-"))]
    complete = projects.dropna(subset=goals)
    directions = [1 if name.endswith("+") else -1 for name in goals]
    scores = complete[goals].to_numpy() * directions
    candidates, rivals = scores[:, None, :], scores[None, :, :]
    beaten = ((rivals >= candidates).all(axis=2) & (rivals > candidates).any(axis=2)).any(axis=1)
    frontier = complete.loc[~beaten].sort_values(SIZE, ascending=False)

    print("1. Which projects had the best size, effort and defect trade-offs?")
    print(f"{len(frontier)} of {len(complete)} comparable projects made the shortlist.")
    if len(complete) < len(projects):
        print(f"{len(projects) - len(complete)} projects lacked at least one outcome.")
    print("For each project below, no other project delivered at least as much code")
    print("with at most as much effort and as few defects, while improving one of the three.")
    large_cutoff = complete[SIZE].quantile(0.75)
    large = frontier.loc[frontier[SIZE] >= large_cutoff]
    print(f"Among the largest quarter (at least {large_cutoff:,.1f} thousand lines):")
    for outcome, description in [(EFFORT, "lowest effort"), (DEFECTS, "fewest defects")]:
        best = large.sort_values([outcome, SIZE], ascending=[True, False]).iloc[0]
        print(f"  Project {best['idX']} had the {description}: {best[SIZE]:,.1f} thousand lines,"
              f" {best[EFFORT]:,.1f} staff-months, {best[DEFECTS]:,.0f} defects.")
    print("Pick a reference at a size close to the work you need to deliver.\n")
    print(f"{'Project':24} {'1,000 lines':>12} {'Staff-months':>13} {'Defects':>10}")
    for project, size, effort, defects in frontier[["idX", SIZE, EFFORT, DEFECTS]].itertuples(
        index=False, name=None
    ):
        print(f"{project:24} {size:12,.2f} {effort:13,.1f} {defects:10,.0f}")


def describe_group(group, others, drivers):
    contrasts = []
    for name in drivers:
        if name[0].islower():
            frequencies = group[name].value_counts(normalize=True, dropna=False)
            if frequencies.empty or pd.isna(frequencies.index[0]):
                continue
            rating = frequencies.index[0]
            difference = frequencies.iloc[0] - others[name].eq(rating).mean()
            if difference > 0:
                description = f"{RATINGS.get(rating, rating)} {DRIVERS.get(name, name)}"
                contrasts.append((difference, description))
    return ", ".join(description for _, description in sorted(contrasts, reverse=True)[:3])


def report_groups(projects):
    drivers = [name for name in projects if not name.endswith(("+", "-", "X"))]
    numeric = [name for name in drivers if name[0].isupper()]
    symbolic = [name for name in drivers if name[0].islower()]
    preprocess = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("symbolic", make_pipeline(SimpleImputer(strategy="constant", fill_value="unknown"),
                                   OneHotEncoder(handle_unknown="ignore")), symbolic),
    ])
    model = make_pipeline(preprocess, KMeans(n_clusters=4, n_init=30, random_state=93))
    labels = model.fit_predict(projects[drivers])
    groups = sorted(projects.groupby(labels), key=lambda item: item[1][EFFORT].median())

    print("\n2. Four project types for budget planning")
    print("Groups are based on project ratings available for estimation. Size, effort")
    print("and defects are summarized afterward. Each type is named for its distinguishing ratings.")
    print("Use the median as a historical reference and the middle 50% of effort")
    print("to see the spread before adjusting for the new project's scope.\n")
    for number, (label, group) in enumerate(groups, start=1):
        profile = describe_group(group, projects.loc[labels != label], drivers)
        size, effort, defects = group[[SIZE, EFFORT, DEFECTS]].median()
        lower, upper = group[EFFORT].quantile([0.25, 0.75])
        print(f"{number}. {profile.capitalize()} ({len(group)} projects)")
        print(f"   Medians: {size:,.1f} thousand lines, {effort:,.0f} staff-months,"
              f" {defects:,.0f} defects")
        print(f"   Middle 50% of effort: {lower:,.0f} to {upper:,.0f} staff-months")
        print(f"   Project IDs: {', '.join(group['idX'])}\n")


def main():
    projects = load_projects()
    print(f"NASA93 budget review | {len(projects)} historical project records\n")
    report_tradeoffs(projects)
    report_groups(projects)


if __name__ == "__main__":
    main()
