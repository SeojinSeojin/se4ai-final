"""Find historical NASA software benchmarks and project groups for budgeting."""

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import OneHotEncoder

from demo_marketing_01_remember import DATA, load_customers


NASA_DATA = DATA.with_name("nasa93dem.csv")
OUTCOMES = ["Kloc", "Effort", "Defects"]
DRIVERS = {
    "pmat": "process maturity",
    "rely": "required reliability",
    "data": "database size",
    "cplx": "product complexity",
    "time": "execution-time constraint",
    "stor": "memory constraint",
    "pvol": "platform volatility",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "use of software tools",
    "sced": "schedule rating",
}
LEVELS = {
    "vl": "very low", "l": "low", "n": "nominal",
    "h": "high", "vh": "very high", "xh": "extra high",
    "Unknown": "unknown",
}


def outcome_benchmarks(projects):
    outcomes = projects[OUTCOMES].dropna()
    # A project dominates another if it matches or beats it on all three goals
    # and beats it on at least one.
    goals = outcomes.mul([1, -1, -1])
    contenders = [
        row for row, goal in goals.iterrows()
        if not (goals.ge(goal).all(axis=1) & goals.gt(goal).any(axis=1)).any()
    ]
    scores = goals.rank(pct=True).mean(axis=1)
    shortlist = outcomes.loc[scores.loc[contenders].sort_values(ascending=False).index]
    print("Which past projects delivered the best trade-offs?")
    print(f"Compared {len(outcomes)} of {len(projects)} projects with all three outcomes recorded.")
    print("For each project below, no other project delivered at least as much code")
    print("with at most as much effort and as few defects while improving at least one measure.")
    print("The list starts with the strongest overall balance, giving equal weight to")
    print("each project's rank for code delivered, low effort, and few defects.")
    print("CSV row numbers identify projects, counting the header as row 1.")
    print(shortlist.set_axis(["Thousands of lines", "Staff-months", "Reported defects"], axis=1)
          .to_string(float_format=lambda value: f"{value:,.1f}"))


def budget_groups(projects):
    ratings = projects[list(DRIVERS)].fillna("Unknown")
    encoded = OneHotEncoder().fit_transform(ratings)
    groups = KMeans(n_clusters=4, n_init=20, random_state=42).fit_predict(encoded)
    overall = ratings.apply(pd.Series.value_counts, normalize=True).fillna(0)
    profiles = projects.groupby(groups)[OUTCOMES].median().sort_values("Effort")

    print("\nWhat types of projects can we budget for differently?")
    print("Four groups use project ratings such as complexity, reliability requirements,")
    print("and team capability. The headings describe ratings most distinctive to each group.")
    print("For a new project with similar ratings and scope, start with the group's")
    print("median staff-months and use the middle half of past effort to gauge uncertainty.")
    for group, typical in profiles.iterrows():
        members = groups == group
        group_ratings = ratings.loc[members]
        shares = group_ratings.apply(pd.Series.value_counts, normalize=True)
        distinctive = (shares - overall).unstack().dropna().nlargest(2)
        name = " / ".join(f"{LEVELS[level]} {DRIVERS[driver]}" for driver, level in distinctive.index)
        lower, upper = projects.loc[members, "Effort"].quantile([0.25, 0.75])
        rows = ", ".join(map(str, group_ratings.index))
        print(f"\n{name.capitalize()} ({members.sum()} projects)")
        print(f"  Median effort {typical['Effort']:,.1f} staff-months "
              f"(middle half {lower:,.1f}–{upper:,.1f}).")
        print(f"  Median size {typical['Kloc']:,.1f} thousand lines "
              f"and median reported defects {typical['Defects']:,.0f}.")
        print(f"  CSV rows {rows}")


def main():
    projects = load_customers(NASA_DATA)
    for column in projects:
        if column[0].isupper():
            projects[column] = pd.to_numeric(projects[column], errors="coerce")
        else:
            projects[column] = projects[column].str.strip().replace("?", pd.NA)
    outcome_benchmarks(projects)
    budget_groups(projects)


if __name__ == "__main__":
    main()
