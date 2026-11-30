"""Screen NASA project records and compare effort with similar projects."""

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.metrics import pairwise_distances

from demo_nasa93_04_flow import load_customers, proposal_inputs


SIZE = "Kloc+"
EFFORT = "Effort-"
DEFECTS = "Defects-"
REVIEW_CUTOFF = 3.5
PEER_COUNT = 10


def project_label(projects, line):
    return f"Project {projects.at[line, 'idX']} (CSV line {line})"


def review_records(projects):
    print("Which records should Morgan verify against the source?")
    print("Check nonpositive size or effort, negative defect estimates, and extreme "
          "staff-months per thousand lines of code. Verify flagged entries against "
          "the source before correcting them.")

    impossible = projects[[SIZE, EFFORT]].le(0).any(axis=1) | projects[DEFECTS].lt(0)
    usable = projects[[SIZE, EFFORT]].notna().all(axis=1) & ~impossible
    rates = projects.loc[usable, EFFORT] / projects.loc[usable, SIZE]
    # Screen proportional deviations using the median and scaled median absolute deviation.
    logged = np.log(rates)
    deviations = (logged - logged.median()).abs()
    unusual = deviations.gt(REVIEW_CUTOFF * 1.4826 * deviations.median())

    for line in projects.index[impossible]:
        fields = projects.loc[line, [SIZE, EFFORT, DEFECTS]]
        print(f"  {project_label(projects, line)} — impossible size, effort or defect "
              f"value ({fields[SIZE]:g} thousand lines, {fields[EFFORT]:g} "
              f"staff-months, {fields[DEFECTS]:g} expected defects).")
    for line in unusual.index[unusual]:
        print(f"  {project_label(projects, line)} — {projects.at[line, EFFORT]:,.1f} "
              f"staff-months for {projects.at[line, SIZE]:g} thousand lines "
              f"({rates.at[line]:.1f} per thousand, typical {rates.median():.1f}).")
    if not impossible.any() and not unusual.any():
        print("  No records met the review rule.")
    return projects.loc[rates.index[~unusual]]


def compare_effort(projects):
    print("\nWhich projects used much more or much less effort than similar projects?")
    print("We set aside flagged records and records missing size or effort.")
    print("Each remaining project is compared with up to ten "
          "other projects within a factor of two in code size. We choose the "
          "closest by size and ratings for factors such as complexity and team "
          "capability. Each comparison needs at least five peers.")
    print("Listed projects used at least twice or at most half the median peer "
          "effort and fell outside the middle 80% of peer effort.")

    effort = projects[EFFORT].to_numpy()
    comparisons = []
    if len(projects) >= 6:
        ratings = SimpleImputer(strategy="median").fit_transform(proposal_inputs(projects))
        log_size = np.log2(projects[SIZE].to_numpy())
        size_gap = np.abs(log_size[:, None] - log_size)
        distance = size_gap + pairwise_distances(ratings, metric="manhattan") / ratings.shape[1]
        np.fill_diagonal(size_gap, np.inf)
        for pos, line in enumerate(projects.index):
            nearby = np.argsort(distance[pos], kind="stable")
            peers = nearby[size_gap[pos, nearby] <= 1][:PEER_COUNT]
            if len(peers) < 5:
                continue
            low, median, high = np.quantile(effort[peers], [0.1, 0.5, 0.9])
            comparisons.append((effort[pos] / median, line, median, low, high, len(peers)))

    print(f"Compared {len(comparisons)} of {len(projects)} eligible projects.")
    if len(comparisons) < len(projects):
        print(f"  {len(projects) - len(comparisons)} had fewer than five size-matched peers.")
    for label, rows in [
        ("Used more effort", sorted((row for row in comparisons
                                     if row[0] >= 2 and projects.at[row[1], EFFORT] > row[4]),
                                    reverse=True)),
        ("Used less effort", sorted(row for row in comparisons
                                    if row[0] <= 0.5 and projects.at[row[1], EFFORT] < row[3])),
    ]:
        print(f"\n{label}")
        if not rows:
            print("  No projects met the comparison rule.")
        for ratio, line, median, _, _, count in rows:
            print(f"  {project_label(projects, line)} — {projects.at[line, EFFORT]:,.1f} "
                  f"staff-months vs. {median:,.1f} for the median of {count} peers "
                  f"({ratio:.0%} of typical effort).")


def main():
    projects = load_customers("nasa93dem.csv")
    print(f"Reviewed {len(projects)} historical projects. The header is CSV line 1.\n")
    compare_effort(review_records(projects))


if __name__ == "__main__":
    main()
