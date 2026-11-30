"""Find historical trade-offs and budget reference groups in NASA93."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
MEASURES = {
    SIZE: "thousand lines of code",
    EFFORT: "staff-months",
    DEFECTS: "recorded defects",
}
DRIVERS = {
    "prec": "experience with similar projects",
    "flex": "development flexibility",
    "resl": "architecture and risk resolution",
    "team": "team cohesion",
    "pmat": "process maturity",
    "rely": "required reliability",
    "data": "database size",
    "cplx": "product complexity",
    "ruse": "required reusability",
    "docu": "documentation requirements",
    "time": "execution-time constraint",
    "stor": "storage constraint",
    "pvol": "platform volatility",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "pcon": "personnel continuity",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "use of software tools",
    "site": "multisite development rating",
    "sced": "required schedule rating",
}
RATINGS = {
    "vl": "very low", "l": "low", "n": "nominal",
    "h": "high", "vh": "very high", "xh": "extra high",
}


def load_projects():
    projects = pd.read_csv(DATA, dtype=str, keep_default_na=False)
    for name in projects:
        values = projects[name].str.strip().replace({"?": np.nan, "": np.nan})
        projects[name] = pd.to_numeric(values) if name[0].isupper() else values
    projects["idX"] = projects["idX"].fillna("unknown")
    for index in projects.index[projects["idX"].duplicated(keep=False)]:
        projects.at[index, "idX"] += f" (row {index + 1})"
    return projects


def show_tradeoffs(projects, goals):
    print("1. Which projects delivered the best trade-offs?")
    measured = projects.dropna(subset=goals).copy()
    if len(measured) < len(projects):
        print(f"Skipped {len(projects) - len(measured)} projects with missing outcomes.")
    if measured.empty:
        print("No projects have all three outcomes recorded.")
        return

    directions = pd.Series({name: 1 if name.endswith("+") else -1 for name in goals})
    better = measured[goals].mul(directions)
    values = better.to_numpy()
    dominates = (values[:, None] >= values).all(axis=2) & (
        values[:, None] > values
    ).any(axis=2)
    frontier = measured.loc[~dominates.any(axis=0)]
    scores = better.rank(pct=True).mean(axis=1)
    shortlist = frontier.assign(score=scores).nlargest(5, "score")

    print("More code, less effort and fewer defects pull in different directions.")
    print("These five projects lead when all three outcomes get equal weight by")
    print("percentile rank. Each is among the projects with an unbeaten trade-off.")
    print(f"{'Project':>7} {'Thousand lines':>15} {'Staff-months':>14} {'Defects':>10}")
    for _, row in shortlist.iterrows():
        print(f"{row['idX']:>7} {row[SIZE]:>15,.1f} {row[EFFORT]:>14,.1f} "
              f"{row[DEFECTS]:>10,.0f}")

    print("Leaders on each individual measure:")
    for goal in goals:
        leaders = measured.loc[better[goal].eq(better[goal].max())]
        print(f"  {MEASURES[goal].capitalize()}: {leaders[goal].iloc[0]:,.1f} "
              f"(project IDs {', '.join(leaders['idX'])})")

    print(f"All {len(frontier)} unbeaten projects (IDs):")
    print(", ".join(frontier["idX"]))
    print("For each of these, no other measured project matches or improves all")
    print("three outcomes and strictly improves at least one.")


def describe_drivers(group, projects, symbolic):
    descriptions = []
    for name in symbolic:
        shares = group[name].value_counts(normalize=True)
        if shares.empty:
            continue
        rating = shares.index[0]
        share = shares.iloc[0]
        overall_share = projects[name].value_counts(normalize=True).get(rating, 0)
        descriptions.append((share - overall_share, name, rating, share))
    return sorted(descriptions, key=lambda item: -item[0])[:3]


def show_budget_groups(projects, inputs):
    print("\n2. Which types of projects should we budget for separately?")
    numeric = [name for name in inputs if name[0].isupper()]
    symbolic = [name for name in inputs if name[0].islower()]
    prepare = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), MinMaxScaler()), numeric),
        ("symbolic", make_pipeline(
            SimpleImputer(strategy="constant", fill_value="Unknown"),
            OneHotEncoder(sparse_output=False),
        ), symbolic),
    ], transformer_weights={"symbolic": 1 / np.sqrt(2)})
    model = make_pipeline(prepare, AgglomerativeClustering(n_clusters=4, linkage="ward"))
    labels = model.fit_predict(projects[inputs])
    groups = [group for _, group in projects.groupby(labels)]
    groups.sort(key=lambda group: group[EFFORT].median())

    print(f"Grouped all {len(projects)} projects into four types using project")
    print("ratings such as complexity, reliability and team experience.")
    print("Use the median effort as a starting point for comparable work and the")
    print("middle half of past efforts to see how much staffing needs varied.")

    for number, group in enumerate(groups, start=1):
        ratings = describe_drivers(group, projects, symbolic)
        _, driver, rating, _ = ratings[0]
        name = f"{RATINGS.get(rating, rating)} {DRIVERS.get(driver, driver)}"
        print(f"\nType {number} | {name.capitalize()} ({len(group)} projects)")
        for _, driver, rating, share in ratings:
            print(f"  {DRIVERS.get(driver, driver).capitalize()}: "
                  f"{RATINGS.get(rating, rating)} in {share:.0%} of rated projects")
        for column, unit in MEASURES.items():
            low, median, high = group[column].quantile([0.25, 0.5, 0.75])
            print(f"  {median:,.1f} {unit} at the median "
                  f"(middle half {low:,.1f} to {high:,.1f})")
        print("  Project IDs: " + ", ".join(group["idX"]))


def main():
    projects = load_projects()
    goals = [name for name in projects if name.endswith(("+", "-"))]
    inputs = [name for name in projects if not name.endswith(("+", "-", "X"))]
    print(f"NASA software history | {len(projects)} projects\n")
    show_tradeoffs(projects, goals)
    show_budget_groups(projects, inputs)


if __name__ == "__main__":
    main()
