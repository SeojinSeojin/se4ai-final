"""Report historical NASA software trade-offs and budgeting groups."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
DRIVERS = {
    "pmat": "process maturity",
    "rely": "reliability requirements",
    "data": "database size rating",
    "cplx": "complexity",
    "time": "runtime constraints",
    "stor": "memory constraints",
    "pvol": "platform volatility",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "tool support",
    "sced": "schedule rating",
}
LEVELS = {
    "vl": "very low", "l": "low", "n": "nominal",
    "h": "high", "vh": "very high", "xh": "extra high",
}


def load_projects():
    projects = pd.read_csv(DATA, skipinitialspace=True, dtype=str)
    projects.columns = projects.columns.str.strip()
    for name in projects:
        values = projects[name].str.strip().replace("?", np.nan)
        projects[name] = pd.to_numeric(values) if name[0].isupper() else values
    # Preserve source IDs and distinguish rows that share one.
    for index in projects.index[projects["idX"].duplicated(keep=False)]:
        projects.loc[index, "idX"] += f" (row {index + 1})"
    return projects


def report_tradeoffs(projects, goals):
    print("\n1. Which projects delivered the most software for the least effort and fewest bugs?")
    complete = projects.dropna(subset=goals)
    if len(complete) != len(projects):
        print(f"Skipped {len(projects) - len(complete)} projects with missing outcomes.")
    if complete.empty:
        print("No projects have all three outcomes recorded.")
        return

    directions = np.array([1 if name.endswith("+") else -1 for name in goals])
    outcomes = complete[goals] * directions
    values = outcomes.to_numpy()
    # Compare each project against every other project. Ties do not dominate.
    other = values[None, :, :]
    current = values[:, None, :]
    dominated = ((other >= current).all(axis=2) & (other > current).any(axis=2)).any(axis=1)

    scores = outcomes.rank(pct=True).mean(axis=1)
    ranked_frontier = scores[~dominated].sort_values(ascending=False, kind="stable")
    frontier = complete.loc[ranked_frontier.index]
    best = frontier.iloc[0]
    print(
        f"Project {best['idX']} is the best balanced example by equal weight on the three "
        f"outcome rankings. It delivered {best[SIZE]:g} thousand lines in "
        f"{best[EFFORT]:g} staff-months with {best[DEFECTS]:,.0f} reported defects."
    )
    largest = complete.loc[complete[SIZE].idxmax()]
    cleanest = complete.loc[complete[DEFECTS].idxmin()]
    print(
        f"For maximum delivery, project {largest['idX']} delivered {largest[SIZE]:g} thousand "
        f"lines in {largest[EFFORT]:,.0f} staff-months with {largest[DEFECTS]:,.0f} defects."
    )
    print(
        f"For fewest reported defects, project {cleanest['idX']} had {cleanest[DEFECTS]:,.0f}. "
        f"It also tied for lowest effort at {cleanest[EFFORT]:g} staff-months."
        if cleanest[EFFORT] == complete[EFFORT].min()
        else f"Project {cleanest['idX']} had the fewest reported defects ({cleanest[DEFECTS]:,.0f})."
    )
    print(
        f"Each of the {len(frontier)} projects below has a trade-off worth seeing. "
        "No other project matches or beats it on all three outcomes and beats it on at least one."
    )
    print("The table is ordered by average percentile rank across all complete projects.")
    print(f"{'Project':>7} {'1,000 lines':>12} {'Staff-months':>14} {'Defects':>10}")
    for _, project in frontier.iterrows():
        print(
            f"{project['idX']:>7} {project[SIZE]:>12,.1f} "
            f"{project[EFFORT]:>14,.1f} {project[DEFECTS]:>10,.0f}"
        )


def fit_groups(projects, features):
    varied = [name for name in features if projects[name].nunique() > 1]
    numeric = [name for name in varied if name[0].isupper()]
    symbolic = [name for name in varied if name[0].islower()]
    blocks = []
    if numeric:
        filled = SimpleImputer(strategy="median").fit_transform(projects[numeric])
        blocks.append(StandardScaler().fit_transform(filled))
    if symbolic:
        filled = SimpleImputer(strategy="most_frequent").fit_transform(projects[symbolic])
        blocks.append(OneHotEncoder().fit_transform(filled).toarray())
    encoded = np.hstack(blocks)

    candidates = []
    with threadpool_limits(limits=1):
        for count in range(3, 6):
            model = KMeans(n_clusters=count, n_init=30, random_state=42)
            labels = model.fit_predict(encoded)
            candidates.append((silhouette_score(encoded, labels), labels))
    return max(candidates, key=lambda candidate: candidate[0])


def group_descriptions(group, projects, features):
    descriptions = []
    for name in features:
        if name not in DRIVERS or group[name].dropna().empty:
            continue
        local = group[name].value_counts(normalize=True)
        overall = projects[name].value_counts(normalize=True)
        for value, share in local.items():
            if share >= 0.5 and share > overall[value]:
                label = f"{LEVELS.get(value, value)} {DRIVERS[name]}"
                descriptions.append((share - overall[value], label, share))
    return sorted(descriptions, reverse=True)[:2]


def report_groups(projects, features):
    score, labels = fit_groups(projects, features)
    groups = [projects.loc[labels == label] for label in np.unique(labels)]
    groups.sort(key=lambda group: group[EFFORT].median())

    print("\n2. Project types and historical budgeting baselines")
    print(
        f"Grouped all {len(projects)} projects by their input ratings. "
        f"Of 3 to 5 groups tested, {len(groups)} gave the clearest separation "
        f"(silhouette score {score:.2f} on a scale from -1 to 1)."
    )
    print("Use the median effort as a starting budget and the middle 50% as historical context.")
    print("Where a source ID repeats, the row number identifies its position among the data rows.")
    for group in groups:
        descriptions = group_descriptions(group, projects, features)
        name = " / ".join(label for _, label, _ in descriptions)
        print(f"\n{name.capitalize() or 'Mixed ratings'} ({len(group)} projects)")
        for _, label, share in descriptions:
            print(f"  {share:.0%} with {label}")
        lower, median, upper = group[EFFORT].quantile([0.25, 0.50, 0.75])
        print(f"  Effort baseline {median:,.1f} staff-months (middle 50% {lower:,.1f} to {upper:,.1f})")
        print(
            f"  Median delivery {group[SIZE].median():,.1f} thousand lines "
            f"and {group[DEFECTS].median():,.0f} reported defects"
        )
        print(f"  Project IDs {', '.join(group['idX'])}")


def main():
    projects = load_projects()
    goals = [name for name in projects if name.endswith(("+", "-"))]
    features = [name for name in projects if not name.endswith(("+", "-", "X"))]
    print(f"NASA software project history ({len(projects)} projects)")
    report_tradeoffs(projects, goals)
    report_groups(projects, features)


if __name__ == "__main__":
    main()
