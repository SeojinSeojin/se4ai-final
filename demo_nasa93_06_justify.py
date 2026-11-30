"""Explain a NASA software effort estimate and the evidence behind a rejection."""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from demo_nasa93_01_remember import DRIVERS, NASA_DATA, OUTCOMES, load_customers
from demo_nasa93_04_flow import REVIEW_MARGIN, estimate, review


def main():
    projects = load_customers(NASA_DATA)
    projects = projects.dropna(subset=OUTCOMES)
    projects = projects.loc[projects["Kloc"].gt(0)]
    ratings = list(DRIVERS)
    projects = projects.assign(**{
        field: projects[field].str.strip().replace("?", np.nan).fillna("Unknown")
        for field in ratings
    })
    history, proposals = train_test_split(projects, test_size=0.20, random_state=42)
    targets = OUTCOMES[1:]
    caps = history[targets].quantile(0.75).to_numpy()
    rejection_limits = caps * (1 + REVIEW_MARGIN)
    sizes = history["Kloc"]
    model = LinearRegression().fit(
        np.log(history[["Kloc"]].to_numpy()), np.log1p(history[targets].to_numpy())
    )

    print("NASA software proposal review")
    print("We replay a held-out project as a proposal, using its recorded size as its planned size.")
    print(f"The example office limits are {caps[0]:,.1f} staff-months and "
          f"{caps[1]:,.0f} reported defects, the 75th percentiles of {len(history)} past projects.")
    print(f"Reject if either estimate exceeds its limit by more than {REVIEW_MARGIN:.0%}.")
    print(f"That means more than {rejection_limits[0]:,.1f} staff-months "
          f"or {rejection_limits[1]:,.0f} reported defects.")

    rejected = []
    for row, proposal in proposals.iterrows():
        decision, forecast = review(model, proposal["Kloc"], caps, (sizes.min(), sizes.max()))
        if decision == "REJECT":
            rejected.append((forecast[0], row, forecast))
    if not rejected:
        print("No held-out proposal met the rejection rule.")
        return

    effort, row, forecast = max(rejected, key=lambda entry: entry[0])
    proposal = proposals.loc[[row]]
    size = proposal["Kloc"].iloc[0]
    typical_size = sizes.median()
    typical_effort = estimate(model, [typical_size])[0, 0]
    print(f"\nWhy does the proposal from CSV row {row} look expensive?")
    print(f"  Its scope is {size:g} thousand lines, versus {typical_size:g} thousand "
          f"for a typical past project ({size / typical_size:.1f} times as much code).")
    print(f"  Past projects of larger scope generally took more staff time. Applying that "
          f"pattern gives {effort:,.0f} staff-months here and {typical_effort:,.0f} at typical scope.")
    print("  The estimate uses scope alone.")

    print("\nWhy recommend rejection, and how did the closest past projects turn out?")
    print(f"  The proposal is estimated at {effort:,.0f} staff-months and "
          f"{forecast[1]:,.0f} reported defects.")
    for value, limit, unit in zip(forecast, rejection_limits, ("staff-months", "reported defects")):
        if value > limit:
            print(f"  That exceeds the rejection threshold by {value - limit:,.0f} {unit}.")

    # A doubling in size contributes as much squared distance as all ratings differing.
    profile = ColumnTransformer(
        [("size", FunctionTransformer(np.log2), ["Kloc"]),
         ("ratings", OneHotEncoder(handle_unknown="ignore"), ratings)],
        transformer_weights={"ratings": 1 / np.sqrt(2 * len(ratings))},
    )
    neighbors = NearestNeighbors(n_neighbors=5).fit(profile.fit_transform(history))
    indices = neighbors.kneighbors(profile.transform(proposal), return_distance=False)[0]
    examples = history.iloc[indices]
    print("  Matches use code size and project ratings such as reliability, complexity, "
          "and team capability. A twofold size difference counts as much as all ratings differing.")
    print("  Actual results, closest first. CSV row numbers count the header as row 1.")
    for past_row, past in examples.iterrows():
        matches = past[ratings].eq(proposal.iloc[0][ratings]).sum()
        print(f"    Row {past_row:>2} | {past['Kloc']:>6g} thousand lines | "
              f"{matches:>2}/{len(ratings)} ratings match | "
              f"{past['Effort']:>8,.1f} staff-months | {past['Defects']:>7,.0f} reported defects")
    over_effort, over_defects = examples[targets].gt(rejection_limits).sum()
    print(f"  Of these {len(examples)} projects, {over_effort} exceeded the effort threshold "
          f"and {over_defects} exceeded the defect threshold.")


if __name__ == "__main__":
    main()
