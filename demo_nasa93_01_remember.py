"""Find historical project trade-offs and budget peer groups in NASA93."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder


FACTOR_NAMES = {
    "prec": "similar project experience", "flex": "development flexibility",
    "resl": "architecture and risk resolution", "team": "team cohesion",
    "pmat": "process maturity", "rely": "required reliability",
    "data": "database size", "cplx": "software complexity",
    "ruse": "required reusability", "docu": "documentation",
    "time": "execution time constraints", "stor": "memory constraints",
    "pvol": "platform volatility", "acap": "analyst capability",
    "pcap": "programmer capability", "pcon": "staff continuity",
    "apex": "application experience", "plex": "platform experience",
    "ltex": "language and tool experience", "tool": "software tool support",
    "site": "multisite support", "sced": "schedule rating",
}
RATINGS = {
    "vl": "Very low", "l": "Low", "n": "Nominal",
    "h": "High", "vh": "Very high", "xh": "Extra high",
    "missing": "Unrecorded",
}
OUTCOMES = {
    "Kloc+": "thousand lines delivered",
    "Effort-": "staff-months",
    "Defects-": "recorded defects",
}


def read_projects():
    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    projects = pd.read_csv(path, dtype=str)
    for name in projects:
        projects[name] = projects[name].str.strip().replace("?", np.nan)
        if name[0].isupper():
            projects[name] = pd.to_numeric(projects[name])
    return projects


def print_best_projects(projects, goals):
    complete = projects.dropna(subset=goals)
    values = complete[goals].to_numpy(dtype=float)
    directions = np.array([1 if name.endswith("+") else -1 for name in goals])
    benefit = values * directions
    # A project dominates another if it improves at least one goal and
    # matches or improves every other goal.
    at_least_as_good = benefit[:, None, :] >= benefit[None, :, :]
    strictly_better = benefit[:, None, :] > benefit[None, :, :]
    dominated = (at_least_as_good.all(axis=2) & strictly_better.any(axis=2)).any(axis=0)

    # Equal weight after scaling each goal to its observed range.
    distance = np.sqrt(np.mean((1 - MinMaxScaler().fit_transform(benefit)) ** 2, axis=1))
    frontier = complete.loc[~dominated].assign(distance=distance[~dominated])
    frontier = frontier.sort_values("distance", kind="stable")

    print(f"1. Which projects delivered the best trade-offs? ({len(complete)} compared)")
    if len(complete) < len(projects):
        print(f"Skipped {len(projects) - len(complete)} projects with missing outcomes.")
    print(f"Project {frontier.iloc[0]['project_label']} is the closest to the historical best on all three")
    print("measures when each gets equal weight after scaling to its observed range.")
    for goal in goals:
        best = complete[goal].max() if goal.endswith("+") else complete[goal].min()
        leaders = ", ".join(complete.loc[complete[goal].eq(best), "project_label"])
        direction = "Most" if goal.endswith("+") else "Fewest"
        print(f"{direction} {OUTCOMES[goal]} ({best:,g}) went with project(s) {leaders}.")
    print(f"These {len(frontier)} projects are the trade-off leaders, closest first.")
    print("Improving on any of these projects requires giving up ground on another measure.")
    print()
    print(f"{'Project':>8}  {'Thousand lines':>15}  {'Staff-months':>14}  {'Defects':>10}")
    for _, row in frontier.iterrows():
        print(
            f"{row['project_label']:>8}  {row['Kloc+']:>15,.4g}"
            f"  {row['Effort-']:>14,.6g}  {row['Defects-']:>10,.0f}"
        )


def find_groups(projects, features):
    symbolic = [name for name in features if name[0].islower()]
    numeric = [name for name in features if name[0].isupper()]
    blocks = []
    if symbolic:
        ratings = projects[symbolic].fillna("missing")
        # A change between any two ratings contributes one unit of squared distance.
        blocks.append(OneHotEncoder(sparse_output=False).fit_transform(ratings) / np.sqrt(2))
    if numeric:
        values = projects[numeric]
        blocks.append(MinMaxScaler().fit_transform(values.fillna(values.median()).fillna(0)))
    inputs = np.hstack(blocks)

    candidates = []
    for count in range(2, 6):
        labels = AgglomerativeClustering(n_clusters=count, linkage="ward").fit_predict(inputs)
        if np.bincount(labels).min() >= 5:
            candidates.append((silhouette_score(inputs, labels), labels))
    return max(candidates, key=lambda candidate: candidate[0])[1]


def distinctive_ratings(members, projects, features):
    differences = []
    for name in features:
        if name[0].isupper():
            continue
        local = members[name].fillna("missing").value_counts(normalize=True)
        overall = projects[name].fillna("missing").value_counts(normalize=True)
        rating = local.idxmax()
        description = f"{RATINGS.get(rating, rating)} {FACTOR_NAMES.get(name, name)}"
        differences.append((local[rating] - overall[rating], description, local[rating]))
    return sorted(differences, reverse=True)


def print_budget_groups(projects, features, labels):
    print(f"\n2. Budget peer groups ({len(projects)} projects in {len(set(labels))} groups)")
    print("Groups use project ratings alone. Among two to five groups with at least")
    print("five projects each, this split gives the best balance of similarity within")
    print("groups and separation between groups, measured by the silhouette score.")
    print("Use the historical median effort as a starting point and the middle 50%")
    print("as a planning reference. Compare delivered size and defects for context.")
    grouped = list(projects.groupby(labels))
    grouped.sort(key=lambda item: item[1]["Effort-"].median())
    for number, (_, members) in enumerate(grouped, start=1):
        traits = distinctive_ratings(members, projects, features)
        print(f"\n{number}. {traits[0][1]} ({len(members)} projects)")
        print("   Common ratings: " + "; ".join(
            f"{description} ({share:.0%})" for _, description, share in traits[:3]
        ))
        for name, unit in OUTCOMES.items():
            low, median, high = members[name].quantile([0.25, 0.5, 0.75])
            print(f"   Median {median:,.4g} {unit} (middle 50% {low:,.4g} to {high:,.4g})")
        print("   Project IDs: " + ", ".join(members["project_label"]))


def main():
    projects = read_projects()
    goals = [name for name in projects if name.endswith(("+", "-"))]
    features = [name for name in projects if not name.endswith(("X", "+", "-"))]
    projects["project_label"] = projects["idX"].astype(str)
    repeated = projects["idX"].duplicated(keep=False)
    if repeated.any():
        # Number the occurrences in CSV order without guessing the intended ID.
        occurrence = projects.groupby("idX").cumcount().add(1).astype(str)
        projects.loc[repeated, "project_label"] += "/" + occurrence[repeated]
        print("Repeated project IDs carry an occurrence number in CSV order (for example, 29/1).\n")
    print_best_projects(projects, goals)
    print_budget_groups(projects, features, find_groups(projects, features))


if __name__ == "__main__":
    main()
