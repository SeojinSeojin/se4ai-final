"""Show budget priorities and their evidence on held-out customer records."""

from pathlib import Path

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
FEATURES = {
    "recency": "days since last purchase",
    "purchases": "past purchases",
    "campaigns": "prior offers accepted",
    "tenure": "days as a customer",
}
WEIGHTS = pd.Series({"response": 0.60, "purchases": 0.25, "tenure": 0.15})


def load_customers():
    data = pd.read_csv(DATA, na_values="?")
    data.index += 1  # Customer references are one-based data rows, excluding the header.
    response = data["RESPONSE+"].dropna().astype(int)
    purchases = data[
        ["NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+"]
    ].sum(axis=1, min_count=3)
    history = pd.DataFrame(
        {
            "recency": data["RECENCY"],
            "purchases": purchases,
            "campaigns": data["ACCEPTEDCMPOVERALL"],
            "tenure": data["CUSTOMER_DAYS+"],
        }
    )
    return history.loc[response.index], response


def history_percentile(reference, values):
    """Fraction of reference customers at or below each value."""
    return reference.sort_values().searchsorted(values, side="right") / len(reference)


def describe_history(row):
    return ", ".join(
        f"{value:.0f} {label}" if pd.notna(value) else f"{label} unknown"
        for (field, label) in FEATURES.items()
        for value in [row[field]]
    )


def main():
    history, response = load_customers()
    train, candidates = train_test_split(
        history, test_size=0.25, random_state=42, stratify=response
    )
    prepare = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    train_scaled = prepare.fit_transform(train)
    candidate_scaled = prepare.transform(candidates)
    model = LogisticRegression().fit(train_scaled, response.loc[train.index])
    estimated_response = model.predict_proba(candidate_scaled)[:, 1]

    components = pd.DataFrame({"response": estimated_response}, index=candidates.index)
    for field in ("purchases", "tenure"):
        reference = train[field].dropna()
        values = candidates[field].fillna(reference.median())
        components[field] = history_percentile(reference, values)

    priority = components.dot(WEIGHTS).sort_index().sort_values(
        ascending=False, kind="stable"
    )
    budget = max(1, len(candidates) // 10)
    shortlist = priority.index[:budget]
    last_selected = shortlist[-1]

    print("Mail and phone shortlist")
    print("Customer numbers are data row numbers, starting at 1 below the header.")
    print(f"Example budget: {budget} contacts for {len(candidates)} candidates (about 10%).")
    print("Priority gives 60% weight to estimated response, 25% to past purchase")
    print("count and 15% to customer tenure. Purchase count and tenure are ranked")
    print("against historical customers. They describe past buying and loyalty,")
    print("and the file has no measured future purchases or retention.")
    print("The estimates assume the purchase and campaign history was available")
    print("before the offer. Candidate responses were held back when ranking.")
    print(
        f"On this held-out sample, {response.loc[shortlist].mean():.0%} of the "
        f"shortlist responded historically, versus {response.loc[candidates.index].mean():.0%} "
        "of all candidates."
    )

    print("\nContact first — three examples")
    neighbors = NearestNeighbors(n_neighbors=5).fit(train_scaled)
    nearest = neighbors.kneighbors(candidate_scaled, return_distance=False)
    for customer in shortlist[:3]:
        matches = train.index[nearest[candidates.index.get_loc(customer)]]
        print(f"\nCustomer {customer} — estimated response {components.at[customer, 'response']:.0%}")
        print(f"  History: {describe_history(candidates.loc[customer])}")
        print(f"  {response.loc[matches].sum()} of 5 closest historical customers responded:")
        for match in matches:
            outcome = "responded" if response.at[match] else "did not respond"
            print(f"    Customer {match} — {outcome} ({describe_history(train.loc[match])})")

    print("\nSkip for this budget — three examples just below the cutoff")
    print(f"The last available slot went to customer {last_selected}.")
    for customer in priority.index[budget:budget + 3]:
        current = components.loc[customer]
        cutoff = components.loc[last_selected]
        shortfalls = ((cutoff - current) * WEIGHTS).sort_values(ascending=False)
        print(f"\nCustomer {customer} — priority {priority.at[customer]:.2%} "
              f"versus {priority.at[last_selected]:.2%} for the last slot.")
        if priority.at[customer] == priority.at[last_selected]:
            print("  Same priority. The earlier CSV row got the last slot.")
            continue
        for field, gap in shortfalls.items():
            if gap <= 0:
                continue
            if field == "response":
                print(f"  Lower estimated chance of responding ({current[field]:.1%} "
                      f"versus {cutoff[field]:.1%}).")
            else:
                customer_value = candidates.at[customer, field]
                cutoff_value = candidates.at[last_selected, field]
                label = FEATURES[field]
                if pd.notna(customer_value) and pd.notna(cutoff_value):
                    print(f"  {customer_value:.0f} {label} versus {cutoff_value:.0f} "
                          "for the last slot.")
                else:
                    print(f"  Lower rank for {label} after filling missing history "
                          "with the historical median.")


if __name__ == "__main__":
    main()
