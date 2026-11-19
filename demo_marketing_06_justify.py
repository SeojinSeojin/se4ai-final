"""Demonstrate a budget-limited campaign using historical response records."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
RESPONSE = "RESPONSE+"
CONTACT_BUDGET = 5
FEATURES = {
    "RECENCY": "Days since last purchase",
    "MNTWINES": "Past wine spending",
    "MNTTOTAL": "Total past spending",
    "NUMDEALSPURCHASES+": "Purchases on promotion",
    "NUMWEBPURCHASES+": "Online purchases",
    "NUMCATALOGPURCHASES+": "Catalog purchases",
    "NUMSTOREPURCHASES+": "In-store purchases",
    "CUSTOMER_DAYS+": "Days as a customer",
    "ACCEPTEDCMPOVERALL": "Earlier offers accepted",
}


def describe_profile(row, columns):
    return ", ".join(
        f"{FEATURES[column].lower()} "
        f"{'unknown' if pd.isna(row[column]) else format(row[column], ',.0f')}"
        for column in columns
    )


def main():
    history = pd.read_csv(DATA, na_values="?")
    # Use CSV line numbers as display IDs because there is no customer ID.
    history.index = history.index + 2
    for column in history:
        if column[0].isupper() and not column.endswith("X"):
            history[column] = pd.to_numeric(history[column], errors="raise")
    history = history.dropna(subset=[RESPONSE])

    # These are pre-contact behaviors for the historical campaign as assumed
    # here. The MOOT '+' suffix describes a goal, not the outcome to predict.
    columns = [column for column in FEATURES if not column.endswith("X")]
    training, candidates = train_test_split(
        history, test_size=0.25, stratify=history[RESPONSE], random_state=42
    )
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    train_profiles = scaler.fit_transform(imputer.fit_transform(training[columns]))
    candidate_profiles = scaler.transform(imputer.transform(candidates[columns]))

    model = LogisticRegression()
    model.fit(train_profiles, training[RESPONSE])
    probabilities = model.predict_proba(candidate_profiles)[:, 1]
    ranked = np.argsort(-probabilities, kind="stable")
    selected = ranked[:CONTACT_BUDGET]
    cutoff = probabilities[selected[-1]]
    contributions = candidate_profiles * model.coef_[0]

    neighbors = NearestNeighbors(n_neighbors=3, algorithm="kd_tree")
    neighbors.fit(train_profiles)
    similar = neighbors.kneighbors(candidate_profiles[selected], return_distance=False)

    baseline = candidates[RESPONSE].mean()
    actual_responses = int(candidates.iloc[selected][RESPONSE].sum())
    print("Mail and phone shortlist")
    print(f"Example budget: {CONTACT_BUDGET} contacts for {len(candidates)} customers.")
    print(
        "We ranked customers by their estimated chance of responding, using past "
        "shopping, time as a customer and earlier offer acceptances."
    )
    print(
        "This assumes those details were known before the offer. Past shopping "
        "and tenure give context. The file cannot tell us who will make a future "
        "purchase, stay, or respond because we contacted them."
    )
    print(
        f"In this historical check, {actual_responses} of the {len(selected)} "
        f"shortlisted customers responded. The overall response rate was {baseline:.0%}."
    )
    print()

    print("Contact these customers")
    print("Customer numbers refer to lines in the CSV, including the header.")
    for position, matches in zip(selected, similar):
        customer = candidates.iloc[position]
        print(f"  Customer {customer.name}: {probabilities[position]:.1%} estimated response chance.")
        for match in matches:
            example = training.iloc[match]
            outcome = "responded" if example[RESPONSE] == 1 else "did not respond"
            # Show the behaviors on which this historical customer is closest.
            shared = [
                columns[i]
                for i in np.argsort(np.abs(candidate_profiles[position] - train_profiles[match]))
                if pd.notna(customer[columns[i]]) and pd.notna(example[columns[i]])
            ][:3]
            print(f"    Similar customer {example.name} {outcome}.")
            if shared:
                print(f"      Shortlisted customer: {describe_profile(customer, shared)}.")
                print(f"      Similar customer:     {describe_profile(example, shared)}.")
    print("  Similarity uses all listed shopping and offer behaviors, with their scales made comparable.")
    print()

    print("Examples of customers to skip for this campaign")
    print(f"The last budgeted spot had an estimated response chance of {cutoff:.1%}.")
    # Show both borderline and low-scoring examples.
    skipped = np.concatenate((ranked[CONTACT_BUDGET:CONTACT_BUDGET + 2], ranked[-2:]))
    for position in skipped:
        customer = candidates.iloc[position]
        print(f"  Customer {customer.name}: {probabilities[position]:.1%} estimated response chance, outside the budget.")
        reasons = [
            i for i in np.argsort(contributions[position])
            if contributions[position, i] < 0 and pd.notna(customer[columns[i]])
        ][:2]
        for i in reasons:
            column = columns[i]
            value = customer[column]
            average = scaler.mean_[i]
            direction = "below" if value < average else "above"
            print(
                f"    {FEATURES[column]}: {value:,.0f}, {direction} the historical "
                f"average of {average:,.1f}. That lowered the response estimate."
            )


if __name__ == "__main__":
    main()
