"""Find historical software delivery benchmarks and budget peer groups."""

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from demo_marketing_01_remember import DATA as MARKETING_DATA


DATA = MARKETING_DATA.with_name("nasa93dem.csv")
MEASURES = {
    "Kloc+": "Thousand lines of code",
    "Effort-": "Staff-months",
    "Defects-": "Defects",
}
DRIVERS = dict(zip(
    "prec flex resl team pmat rely data cplx ruse docu time stor pvol acap pcap pcon apex plex ltex tool site sced".split(),
    ("Familiarity with similar projects", "Development flexibility", "Architecture and risk resolution",
     "Team cohesion", "Process maturity", "Required reliability", "Database size", "Product complexity",
     "Required reuse", "Documentation", "Runtime constraint", "Storage constraint", "Platform volatility",
     "Analyst capability", "Programmer capability", "Staff continuity", "Application experience",
     "Platform experience", "Language and tool experience", "Tool support", "Multisite support", "Schedule pressure"),
))
RATINGS = {"vl": "very low", "l": "low", "n": "nominal", "h": "high", "vh": "very high", "xh": "extra high"}


def print_benchmarks(projects):
    outcomes = projects[list(MEASURES)].dropna()
    directions = [1 if name.endswith("+") else -1 for name in outcomes]
    scores = outcomes.to_numpy() * directions
    # Compare each candidate against every project with complete measurements.
    rivals, candidates = scores[:, None], scores[None, :]
    beaten = ((rivals >= candidates).all(axis=2) & (rivals > candidates).any(axis=2)).any(axis=0)
    best = outcomes.loc[~beaten].sort_values("Kloc+", ascending=False)

    print(f"Which of the {len(projects)} projects set the delivery benchmarks?")
    print(f"{len(best)} of {len(outcomes)} projects with complete results set benchmarks.")
    print("For each benchmark, any project that does better on one measure does worse on another.")
    # Average percentiles make the three measures equally important for this optional shortlist.
    balanced = (outcomes * directions).rank(pct=True).mean(axis=1)
    top = balanced.loc[best.index].nlargest(5)
    print("These five lead when percentile ranks for size, effort and defects get equal weight.")
    print("  Project IDs " + ", ".join(str(project) for project, _ in top.index))
    print("All benchmark projects, largest first. CSV lines include the header.")
    print(best.rename(columns=MEASURES).to_string(
        float_format=lambda value: f"{value:,.1f}"
    ))


def print_budget_groups(projects):
    fields = [name for name in projects if not name.endswith(("X", "+", "-"))]
    numeric = [name for name in fields if name[0].isupper()]
    symbolic = [name for name in fields if name[0].islower()]
    features = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("ratings", make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder()), symbolic),
    ]).fit_transform(projects)
    with threadpool_limits(limits=1):
        labels = KMeans(n_clusters=4, n_init=20, random_state=42).fit_predict(features)

    print("\nFour project types for budget planning")
    print("The groups use project ratings. Historical delivery results show what each group typically cost.")
    groups = list(projects.groupby(labels))
    groups.sort(key=lambda item: item[1]["Effort-"].median())
    ids = projects.index.get_level_values("Project ID")
    repeated = set(ids[ids.duplicated(keep=False)])
    for number, (_, peers) in enumerate(groups, start=1):
        traits = []
        for field in symbolic:
            shares = peers[field].value_counts(normalize=True)
            if not shares.empty:
                value = shares.idxmax()
                lift = shares[value] - projects[field].dropna().eq(value).mean()
                traits.append((lift, field, value))
        profile = ", ".join(
            f"{DRIVERS.get(field, field).lower()} rated {RATINGS.get(value, value)}"
            for _, field, value in sorted(traits, reverse=True)[:2]
        )
        effort = peers["Effort-"]
        print(f"\nType {number} ({len(peers)} projects) with {profile}")
        print(f"  Median delivery was {peers['Kloc+'].median():,.1f} thousand lines of code "
              f"with {peers['Defects-'].median():,.0f} recorded defects.")
        print(f"  Use {effort.median():,.1f} staff-months as a starting benchmark. "
              f"The middle half of historical effort was {effort.quantile(.25):,.1f} "
              f"to {effort.quantile(.75):,.1f} staff-months.")
        print("  Project IDs " + ", ".join(
            f"{project} (line {line})" if project in repeated else str(project)
            for project, line in peers.index
        ))


def main():
    projects = pd.read_csv(DATA, skipinitialspace=True, na_values="?")
    projects.index = (projects.index + 2).rename("CSV line")
    projects = projects.set_index("idX", append=True).swaplevel().rename_axis(
        index=["Project ID", "CSV line"]
    )
    print_benchmarks(projects)
    print_budget_groups(projects)


if __name__ == "__main__":
    main()
