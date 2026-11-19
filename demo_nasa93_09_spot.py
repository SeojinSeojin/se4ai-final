"""Screen NASA records for possible entry errors and compare project effort."""

import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OneHotEncoder

from demo_nasa93_02_guess import BUGS, EFFORT, SIZE, load_projects

PEERS = 5


def project_label(line, row):
    return f"Project {row['idX']} (CSV line {line})"


def review_records(projects):
    invalid = projects[SIZE].le(0) | projects[EFFORT].le(0) | projects[BUGS].lt(0)
    usable = projects.loc[~invalid].dropna(subset=[SIZE, EFFORT])
    log_rate = np.log(usable[EFFORT] / usable[SIZE])
    lower, upper = log_rate.quantile([0.25, 0.75])
    spread = upper - lower
    low, high = lower - 3 * spread, upper + 3 * spread
    unusual = log_rate.loc[(log_rate < low) | (log_rate > high)]

    print("Which records should Morgan check for possible entry errors?")
    print("  CSV line numbers count the header as line 1.")
    if not usable.empty:
        print(f"  The historical screen flags extreme effort rates outside "
              f"{np.exp(low):.2f} to {np.exp(high):.2f} staff-months per thousand lines of code.")
    for line, row in projects.loc[invalid].iterrows():
        print(f"  {project_label(line, row)} | Check size ({row[SIZE]:g} thousand lines), "
              f"effort ({row[EFFORT]:g} staff-months), and defects ({row[BUGS]:g}). "
              "Size and effort must be positive and defect counts must be nonnegative.")
    for line, row in projects.loc[unusual.index].iterrows():
        print(f"  {project_label(line, row)} | {row[SIZE]:g} thousand lines of code, "
              f"{row[EFFORT]:,.1f} staff-months "
              f"({row[EFFORT] / row[SIZE]:.1f} staff-months per thousand lines).")
    if not invalid.any() and unusual.empty:
        print("  No records triggered these checks.")
    else:
        print("  Verify flagged values against the original project records.")
    return usable.drop(index=unusual.index)


def compare_effort(projects, ratings):
    print("\nWhich projects used far more or far less effort than similar projects?")
    print("  Compare each project with the median effort of up to five other projects.")
    print("  Peers are matched by code size and project ratings. A doubling in size")
    print("  counts as much as three different ratings. Flagged records and records missing")
    print("  size or effort are set aside. Repeated IDs are excluded from their own peer groups.")
    if projects["idX"].nunique() < 2:
        print("  Too few distinct projects have usable records.")
        return

    encoded = OneHotEncoder().fit_transform(projects[ratings]).toarray()
    profiles = np.column_stack([3 * np.log2(projects[SIZE]), encoded / 2])
    neighbors = NearestNeighbors(n_neighbors=len(projects), metric="manhattan").fit(profiles)
    matches = neighbors.kneighbors(profiles, return_distance=False)
    ids = projects["idX"].to_numpy()
    effort = projects[EFFORT].to_numpy()
    typical = [np.median(effort[order[ids[order] != project_id][:PEERS]])
               for order, project_id in zip(matches, ids)]
    compared = projects.assign(typical=typical, ratio=effort / typical)
    print(f"  Compared {len(compared)} records. Below are up to five of the largest")
    print("  differences in each direction, ranked by percentage.")
    for heading, examples in [
        ("Far more effort", compared.loc[compared.ratio >= 1.5].nlargest(5, "ratio")),
        ("Far less effort", compared.loc[compared.ratio <= 2 / 3].nsmallest(5, "ratio")),
    ]:
        print(f"  {heading} (at least a factor of 1.5)")
        if examples.empty:
            print("    No projects met the cutoff.")
        for line, row in examples.iterrows():
            print(f"    {project_label(line, row)} | {row[SIZE]:g} thousand lines | "
                  f"{row[EFFORT]:,.1f} vs. {row.typical:,.1f} staff-months for peers "
                  f"({row.ratio - 1:+.0%}).")


def main():
    projects, inputs = load_projects()
    projects.index += 2
    compare_effort(review_records(projects), inputs[1:])


if __name__ == "__main__":
    main()
