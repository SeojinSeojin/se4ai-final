"""Explain high effort estimates and show precedents for rejection advice."""

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import NearestNeighbors

from demo_nasa93_01_remember import DATA, DEFECTS, DRIVERS, EFFORT, RATINGS, SIZE
from demo_nasa93_02_guess import effort_defect_model
from demo_nasa93_04_flow import FEATURES, TARGETS, recommendation


def explain_effort(model, proposal, baseline, effort):
    alternatives = pd.concat([proposal] * len(FEATURES), ignore_index=True)
    for i, field in enumerate(FEATURES):
        alternatives.at[i, field] = baseline.iloc[0][field]
    increases = pd.Series(effort - model.predict(alternatives)[:, 0], index=FEATURES)
    print("  Changing one rating at a time to its most common historical value")
    print("  shows which ratings raise this proposal's estimate the most.")
    for field, increase in increases[increases.round().gt(0)].nlargest(3).items():
        proposed = proposal.iloc[0][field]
        typical = baseline.iloc[0][field]
        proposed_rating = "unknown" if pd.isna(proposed) else RATINGS.get(proposed, proposed)
        typical_rating = RATINGS.get(typical, typical)
        print(f"    {DRIVERS[field].capitalize()} is rated {proposed_rating}. "
              f"At the usual rating ({typical_rating}),")
        print(f"    the model estimates about {increase:,.0f} fewer staff-months.")
    print("  These are separate model comparisons. They do not establish causes or add up to the total.")


def main():
    records = pd.read_csv(DATA, skipinitialspace=True, na_values="?").dropna(subset=TARGETS)
    split = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train, test = next(split.split(records, groups=records["idX"]))
    history, proposals = records.iloc[train], records.iloc[test]
    lower, upper = history.groupby("idX")[TARGETS].median().quantile([0.5, 0.8]).to_numpy()

    model = effort_defect_model().fit(history[FEATURES], history[TARGETS])
    estimates = pd.DataFrame(model.predict(proposals[FEATURES]), index=proposals.index, columns=TARGETS)
    estimates["advice"] = [recommendation(row, lower, upper) for row in estimates.to_numpy()]
    rejected = estimates.loc[estimates["advice"].eq("Reject")]

    print("NASA software proposal review")
    print("  We use completed projects held out of training as sample proposals.")
    print("  The estimates and matches use project ratings available at proposal time.")
    print("  We use the historical 80th percentiles as example screening limits.")
    print(f"  Recommend rejection above {upper[0]:,.1f} staff-months or {upper[1]:,.0f} recorded defects.")

    print("\nWhy is this proposal expensive?")
    line = estimates[EFFORT].idxmax()
    effort = estimates.at[line, EFFORT]
    baseline = history[FEATURES].mode().iloc[[0]]
    typical_effort = model.predict(baseline)[0, 0]
    print(f"  Project {records.at[line, 'idX']} (CSV line {line + 2}) is estimated at "
          f"{effort:,.0f} staff-months.")
    print(f"  A proposal with the most common rating for each factor would use about "
          f"{typical_effort:,.0f} staff-months by the same model.")
    explain_effort(model, proposals.loc[[line], FEATURES], baseline, effort)

    print("\nWhich past projects support the rejection advice?")
    print("  We match on the number of project ratings that differ, with equal weight for")
    print("  each rating. Missing ratings use the most common historical value.")
    print("  Ties go to lower project IDs.")
    print("  Each table shows the three closest distinct projects and their recorded")
    print("  outcomes. The defect totals cover all recorded defects.")
    if rejected.empty:
        print("  No sample proposal crossed either screening limit.")
        return

    transform = model[:-1].transform
    neighbors = NearestNeighbors(n_neighbors=len(history)).fit(transform(history[FEATURES]))
    examples = rejected.sort_values(EFFORT, ascending=False)
    examples = examples.loc[~proposals.loc[examples.index, "idX"].duplicated()].head(3)
    distances, matches = neighbors.kneighbors(transform(proposals.loc[examples.index, FEATURES]))
    for (line, estimate), distance, match in zip(examples.iterrows(), distances, matches):
        print(f"\n  Reject project {records.at[line, 'idX']} (CSV line {line + 2}). Estimated "
              f"{estimate[EFFORT]:,.0f} staff-months and {estimate[DEFECTS]:,.0f} defects.")
        exceeded = [unit for target, limit, unit in zip(TARGETS, upper, ["effort", "defect count"])
                    if estimate[target] > limit]
        print(f"    Above the screening limit for {' and '.join(exceeded)}.")
        # A mismatch between two one-hot ratings contributes two squared units.
        similar = history.iloc[match].assign(differences=(distance ** 2 / 2).round().astype(int))
        similar = similar.sort_values(["differences", "idX"]).drop_duplicates("idX").head(3)
        print("    Project | CSV line | Ratings that differ | Staff-months | Defects | 1,000 lines of code")
        for index, row in similar.iterrows():
            print(f"    {row['idX']:7.0f} | {index + 2:8} | {row['differences']:19} | "
                  f"{row[EFFORT]:12,.1f} | {row[DEFECTS]:7,.0f} | {row[SIZE]:19,.1f}")
        crossed = similar[TARGETS].gt(upper).any(axis=1).sum()
        print(f"    {crossed} of these {len(similar)} projects exceeded at least one of the same limits.")


if __name__ == "__main__":
    main()
