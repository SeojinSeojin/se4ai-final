"""Find strong historical software projects and budgeting reference groups."""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

from demo_marketing_01_remember import load_customers


OUTCOMES = {"Kloc+": "Thousands of lines", "Effort-": "Staff-months",
            "Defects-": "Recorded defects"}
RATINGS = dict(zip(("vl", "l", "n", "h", "vh", "xh"),
                   ("very low", "low", "nominal", "high", "very high", "extra high")))
PROFILE_FIELDS = {"rely": "required reliability", "cplx": "product complexity",
                  "time": "execution-time pressure", "stor": "memory pressure",
                  "pcap": "programmer capability"}
# Names follow the four fitted groups in ascending order of median effort.
GROUP_NAMES = ("Reliability-focused, smaller builds", "Standard platform builds",
               "Memory-constrained builds", "Tight runtime and memory limits")


def report_projects(projects):
    outcomes = projects[list(OUTCOMES)].dropna()
    preferred = outcomes.mul([1 if name.endswith("+") else -1 for name in outcomes])
    scores = preferred.to_numpy()
    at_least_as_good = (scores[:, None] >= scores).all(axis=2)
    better_on_one = (scores[:, None] > scores).any(axis=2)
    frontier = ~(at_least_as_good & better_on_one).any(axis=0)

    # Equal-weight percentile ranks put the three outcomes on a common scale.
    rank = preferred.rank(pct=True).mean(axis=1)
    leaders = rank[frontier].sort_values(ascending=False, kind="stable").index
    table = outcomes.loc[leaders].rename(columns=OUTCOMES)
    table.index = projects.loc[leaders, "idX"].rename("Project ID")
    print("Which projects delivered the most software for the effort and defects?")
    print(f"Project {table.index[0]} leads when all three measures carry equal weight "
          "and each is scored by its rank among past projects.")
    print(f"For each of these {len(table)} benchmarks among {len(outcomes)} projects "
          "with complete outcomes, a project that beats it on one measure fares worse "
          "on at least one other. The table starts with the best overall ranks.")
    print(table.to_string())


def report_groups(projects):
    # The non-ignored inputs in this file are ordered project ratings.
    inputs = [name for name in projects if not name.endswith(("+", "-", "X"))]
    ratings = projects[inputs].apply(lambda column: column.str.strip()).replace("?", np.nan)
    levels = {code: level for level, code in enumerate(RATINGS)}
    features = ratings.apply(lambda column: column.map(levels))
    model = make_pipeline(SimpleImputer(strategy="median"),
                          KMeans(n_clusters=4, n_init=20, random_state=42))
    with threadpool_limits(limits=1):
        groups = model.fit_predict(features)

    print(f"\nFour budgeting reference groups across {len(projects)} projects")
    print("Groups use project ratings such as product complexity, platform constraints "
          "and team experience. Use the historical median as a starting point and the "
          "middle half of past effort as a planning range.")
    grouped = projects.groupby(groups)
    effort_order = grouped["Effort-"].median().sort_values().index
    duplicate_ids = projects["idX"].duplicated(keep=False)
    for name, group in zip(GROUP_NAMES, effort_order):
        members = grouped.get_group(group)
        effort = members["Effort-"]
        print(f"\n{name} ({len(members)} projects)")
        typical = ratings.loc[members.index, list(PROFILE_FIELDS)].mode().iloc[0]
        profile = ", ".join(f"{RATINGS[typical[field]]} {label}"
                            for field, label in PROFILE_FIELDS.items())
        print(f"  Most common ratings include {profile}.")
        print(f"  Plan from {effort.median():,.0f} staff-months. The middle half used "
              f"{effort.quantile(.25):,.0f} to {effort.quantile(.75):,.0f}.")
        print(f"  Median delivery was {members['Kloc+'].median():,.1f} thousand lines "
              f"with {members['Defects-'].median():,.0f} recorded defects.")
        ids = [f"{project} (CSV line {line})" if duplicate_ids.loc[line] else str(project)
               for line, project in members["idX"].items()]
        print("  Project IDs " + ", ".join(ids))


def main():
    projects = load_customers("nasa93dem.csv")
    report_projects(projects)
    report_groups(projects)


if __name__ == "__main__":
    main()
