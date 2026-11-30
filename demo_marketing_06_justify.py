"""Explain a response-based contact list using historical campaign records."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


RESPONSE = "RESPONSE+"
CONTACT_SHARE = 0.10
FEATURES = {
    "RECENCY": "Days since last purchase",
    "MNTTOTAL": "Recorded spending total",
    "NUMWEBPURCHASES+": "Web purchases",
    "NUMCATALOGPURCHASES+": "Catalog purchases",
    "NUMSTOREPURCHASES+": "Store purchases",
    "CUSTOMER_DAYS+": "Days as a customer",
    "ACCEPTEDCMPOVERALL": "Earlier offers accepted",
}


def load_history():
    path = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
    data = pd.read_csv(path, na_values="?")
    # Use source line numbers because this file has no customer ID.
    data.index = data.index + 2
    active = data.loc[:, ~data.columns.str.endswith("X")]
    numeric = [name for name in active if name[0].isupper()]
    active = active.assign(**{name: pd.to_numeric(active[name]) for name in numeric})
    return active.dropna(subset=[RESPONSE]).drop_duplicates()


def describe(profile, columns):
    return ", ".join(
        f"{FEATURES[name].lower()} "
        + (f"{profile[name]:,.0f}" if pd.notna(profile[name]) else "unknown")
        for name in columns
    )


def main():
    history = load_history()
    known, candidates = train_test_split(
        history, test_size=0.30, random_state=42, stratify=history[RESPONSE]
    )
    columns = list(FEATURES)
    # Fit all preprocessing on historical references, then reuse it on candidates.
    imputer = SimpleImputer(strategy="median")
    known_filled = imputer.fit_transform(known[columns])
    scaler = StandardScaler()
    known_profiles = scaler.fit_transform(known_filled)
    candidate_profiles = scaler.transform(imputer.transform(candidates[columns]))

    model = LogisticRegression().fit(known_profiles, known[RESPONSE])
    scores = model.predict_proba(candidate_profiles)[:, 1]
    ranked = np.argsort(-scores, kind="stable")
    budget = max(1, int(len(candidates) * CONTACT_SHARE))
    selected = ranked[:budget]
    observed = candidates[RESPONSE].to_numpy()
    peers = NearestNeighbors(n_neighbors=5).fit(known_profiles)

    print("Sam's campaign contact list")
    print(f"Example budget: {budget} contacts out of {len(candidates)} customers.")
    print("Give those spots to the customers with the highest estimated response chances.")
    print(
        f"In this historical check, {observed[selected].sum():.0f} of {budget} "
        f"customers on the list responded ({observed[selected].mean():.0%}). "
        f"Across all {len(candidates)} customers in the check, "
        f"{observed.mean():.0%} responded."
    )
    print(
        "The ranking assumes shopping history, tenure and earlier offer results "
        "were available before the campaign. The file records campaign response. "
        "Future purchases, retention and the extra response caused by contact are unknown."
    )
    print("Customer numbers below are line numbers in the CSV, counting the header.")
    print("Identical records are counted once.")

    print("\nWho to skip with this budget, and why")
    print(f"The last contact spot has an estimated {scores[selected[-1]]:.1%} response chance.")
    for position in ranked[budget:][-3:][::-1]:
        customer = candidates.iloc[position]
        print(f"  Customer {customer.name}: skip ({scores[position]:.1%} estimated response chance).")
        # Logistic regression adds these terms to its score for an average profile.
        effects = candidate_profiles[position] * model.coef_[0]
        reasons = 0
        for feature in np.argsort(effects):
            name = columns[feature]
            value = customer[name]
            if effects[feature] >= 0 or pd.isna(value):
                continue
            average = scaler.mean_[feature]
            direction = "above" if value > average else "below"
            print(
                f"    {FEATURES[name]} ({value:,.0f}) came in {direction} the "
                f"historical average of {average:,.1f}. That lowered the response estimate."
            )
            reasons += 1
            if reasons == 2:
                break
        if reasons == 0:
            print("    The overall estimate ranked below the customers who filled the budget.")

    print("\nWho to contact, and how similar customers responded")
    print("Matches come from the historical group using shopping, tenure and earlier offer history.")
    for position in selected[:3]:
        customer = candidates.iloc[position]
        neighbors = peers.kneighbors(candidate_profiles[[position]], return_distance=False)[0]
        matches = known.iloc[neighbors]
        print(f"  Customer {customer.name}: contact ({scores[position]:.1%} estimated response chance).")
        print(f"    Profile: {describe(customer, columns)}.")
        for row, match in matches.iterrows():
            outcome = "Responded" if match[RESPONSE] == 1 else "Did not respond"
            print(f"    Customer {row}: {outcome}. {describe(match, columns)}.")
        print(f"    {matches[RESPONSE].sum():.0f} of these {len(matches)} similar customers responded.")


if __name__ == "__main__":
    main()
