"""Summarize delivery trade-offs and historical budget peer groups."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
DRIVERS = {
    "prec": "precedent", "flex": "development flexibility",
    "resl": "architecture and risk resolution", "team": "team cohesion",
    "pmat": "process maturity", "rely": "required reliability",
    "data": "database size", "cplx": "product complexity", "ruse": "required reuse",
    "docu": "documentation", "time": "runtime constraint",
    "stor": "storage constraint", "pvol": "platform volatility",
    "acap": "analyst capability", "pcap": "programmer capability",
    "pcon": "personnel continuity", "apex": "application experience",
    "plex": "platform experience", "ltex": "language and tool experience",
    "tool": "tool use", "site": "multisite development rating",
    "sced": "required schedule rating",
}
RATINGS = {
    "vl": "very low", "l": "low", "n": "nominal", "h": "high",
    "vh": "very high", "xh": "extra high",
}


def read_projects():
    projects = pd.read_csv(DATA, dtype=str).apply(lambda col: col.str.strip())
    projects = projects.replace("?", np.nan)
    for name in projects:
        if name[0].isupper() and not name.endswith("X"):
            projects[name] = pd.to_numeric(projects[name])
    projects["project"] = projects["idX"].copy()
    duplicate = projects["idX"].duplicated(keep=False)
    projects.loc[duplicate, "project"] += " (CSV line " + (
        projects.index[duplicate] + 2
    ).astype(str) + ")"
    return projects


def show_delivery(projects, goals):
    complete = projects.dropna(subset=goals)
    directions = [1 if name.endswith("+") else -1 for name in goals]
    outcomes = complete[goals] * directions
    values = outcomes.to_numpy()
    dominates = (values[:, None] >= values).all(axis=2)
    dominates &= (values[:, None] > values).any(axis=2)
    frontier = complete.loc[~dominates.any(axis=0)].copy()
    frontier["score"] = outcomes.rank(pct=True).mean(axis=1)
    frontier = frontier.sort_values("score", ascending=False, kind="stable")

    print("\nWhich projects delivered the most software for the least effort and fewest bugs?")
    print(f"Compared {len(complete)} projects with all three outcomes recorded.")
    for column, title, unit in [
        ("Kloc+", "Most software", "KLOC"),
        ("Effort-", "Least effort", "staff-months"),
        ("Defects-", "Fewest bugs", "defects"),
    ]:
        best_value = complete.loc[outcomes[column].idxmax(), column]
        ids = ", ".join(complete.loc[complete[column].eq(best_value), "project"])
        print(f"{title}{' ' * (15 - len(title))} {best_value:,g} {unit} (project {ids})")
    best = frontier.loc[np.isclose(frontier["score"], frontier["score"].iloc[0]), "project"]
    print("Best balance with equal weight on all three measures, project " + ", ".join(best))
    print("Each project below has a trade-off worth seeing. No other project")
    print("matched or beat it on all three measures while improving at least one.")
    print("The score averages each project's percentile for size, low effort and few bugs.")
    print(f"{'Project':>7} {'KLOC':>8} {'Staff-months':>13} {'Defects':>9} {'Score / 100':>12}")
    for _, row in frontier.iterrows():
        print(f"{row['project']:>7} {row['Kloc+']:>8,.1f} {row['Effort-']:>13,.1f} "
              f"{row['Defects-']:>9,.0f} {100 * row['score']:>12.1f}")
    print("KLOC means thousands of lines of code. Defects are total counts.")


def find_groups(projects, drivers):
    numeric = [name for name in drivers if name[0].isupper()]
    symbolic = [name for name in drivers if name[0].islower()]
    prep = ColumnTransformer([
        ("numbers", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("ratings", make_pipeline(SimpleImputer(strategy="constant", fill_value="missing"),
                                  OneHotEncoder(sparse_output=False)), symbolic),
    ])
    features = prep.fit_transform(projects[drivers])
    candidates = []
    for count in range(3, 6):
        labels = AgglomerativeClustering(n_clusters=count).fit_predict(features)
        candidates.append((np.bincount(labels).min() >= 5,
                           silhouette_score(features, labels), labels))
    return max(candidates, key=lambda candidate: candidate[:2])[2]


def group_profile(group, projects, drivers):
    """Find common ratings that distinguish this group from its peers."""
    distinctive = []
    for name in drivers:
        if name[0].isupper():
            continue
        shares = group[name].value_counts(normalize=True)
        if shares.empty:
            continue
        rating = shares.index[0]
        lift = shares.iloc[0] - projects[name].eq(rating).mean()
        if lift > 0:
            phrase = f"{RATINGS.get(rating, rating)} {DRIVERS.get(name, name)}"
            distinctive.append((lift, phrase))
    return [phrase for _, phrase in sorted(distinctive, reverse=True)[:2]]


def show_budget_groups(projects, drivers):
    grouped = projects.assign(group=find_groups(projects, drivers))
    groups = sorted(
        (group for _, group in grouped.groupby("group")),
        key=lambda group: group["Effort-"].median(),
    )
    print("\nWhat types of projects should we budget for differently?")
    print(f"{len(groups)} types emerged from project ratings available for planning.")
    print("Software size, staff-months and defects are shown afterward for comparison.")
    print("Use the median effort as a historical starting point and the middle")
    print("half of past effort values to see how much budgets varied within each type.")
    for group in groups:
        profile = group_profile(group, projects, drivers)
        name = " / ".join(profile).capitalize() if profile else "Mixed ratings"
        effort = group["Effort-"].quantile([0.25, 0.5, 0.75])
        per_kloc = group["Effort-"] / group["Kloc+"].where(group["Kloc+"] > 0)
        print(f"\n{name} ({len(group)} projects)")
        print(f"  Median effort {effort.loc[0.5]:,.1f} staff-months "
              f"(middle half {effort.loc[0.25]:,.1f}–{effort.loc[0.75]:,.1f})")
        print(f"  Median size {group['Kloc+'].median():,.1f} KLOC, "
              f"median defects {group['Defects-'].median():,.0f}, "
              f"median effort per KLOC {per_kloc.median():,.1f} staff-months")
        print("  Project IDs " + ", ".join(group["project"]))


def main():
    projects = read_projects()
    goals = [name for name in projects if name.endswith(("+", "-"))]
    drivers = [name for name in projects if name != "project" and not name.endswith(("+", "-", "X"))]
    print(f"NASA software delivery and budget history ({len(projects)} projects)")
    show_delivery(projects, goals)
    show_budget_groups(projects, drivers)


if __name__ == "__main__":
    main()
