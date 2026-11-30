"""Explain paid outreach decisions with shopping history and past responses."""

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors

from demo_marketing_01_remember import CHANNELS, load_customers
from demo_marketing_04_flow import MAIL_SHARE, RESPONSE, coupon_advice, fit_coupon_rule

MEASURES = {
    "RECENCY": "days since last purchase",
    "purchases": "purchases across online, catalog and store",
    "MNTTOTAL": "in recorded spending",
    "CUSTOMER_DAYS+": "days as a customer",
    "earlier_accepts": "earlier campaigns accepted",
}


def main():
    customers = load_customers()
    earlier = [name for name in customers if name.startswith("ACCEPTEDCMP")
               and name[-1].isdigit()]
    customers["earlier_accepts"] = customers[earlier].sum(axis=1, min_count=len(earlier))
    customers["purchases"] = customers[CHANNELS].sum(axis=1, min_count=len(CHANNELS))

    features = list(MEASURES)
    known = customers.dropna(subset=[RESPONSE])
    history, review = train_test_split(
        known, test_size=0.25, random_state=42, stratify=known[RESPONSE]
    )
    rule = fit_coupon_rule(history, features)
    model, cutoff = rule
    chances, contact = coupon_advice(rule, review[features])
    transform = model[:-1]
    profiles = transform.transform(review[features])

    print(f"Paid outreach starts at a {cutoff:.1%} estimated response chance. "
          f"That cutoff targets roughly the top {MAIL_SHARE:.0%} of past scores.")
    print("The estimates use shopping history, time as a customer and earlier offers. "
          "They forecast campaign response. Future purchases and retention are unmeasured.")
    print("CSV line numbers identify customer records, with the header on line 1.")

    skipped = np.flatnonzero(~contact)
    if skipped.size:
        i = skipped[np.argmin(chances[skipped])]
        customer = review.iloc[i]
        print(f"\nSave the budget for another customer (CSV line {customer['csv_line']:.0f}).")
        print(f"  Estimated response chance is {chances[i]:.1%}, below the {cutoff:.1%} cutoff.")
        effects = profiles[i] * model.steps[-1][1].coef_[0]
        averages = model.named_steps["standardscaler"].mean_
        print("  The biggest recorded details pulling the estimate down were these.")
        for j in [j for j in np.argsort(effects)
                  if effects[j] < 0 and np.isfinite(customer[features[j]])][:2]:
            field = features[j]
            print(f"  - {customer[field]:,.0f} {MEASURES[field]} "
                  f"vs. about {averages[j]:,.0f} on average in past records.")

    selected = np.flatnonzero(contact)
    if selected.size:
        i = selected[np.argmax(chances[selected])]
        print(f"\nContact the customer on CSV line {review.iloc[i]['csv_line']:.0f}.")
        print(f"  Estimated response chance is {chances[i]:.1%}, meeting the {cutoff:.1%} cutoff.")
        neighbors = NearestNeighbors(n_neighbors=5).fit(transform.transform(history[features]))
        matches = neighbors.kneighbors(profiles[[i]], return_distance=False)[0]
        similar = history.iloc[matches]
        print(f"  {int(similar[RESPONSE].sum())} of the 5 closest past customers responded "
              "to the last campaign. Similarity uses the same five details as the estimate, "
              "with each measured relative to its usual variation.")
        print("  CSV line | Role | Days since purchase | Purchases | Spending | "
              "Days as customer | Earlier offers accepted | Last campaign")
        for role, group in [("Candidate", review.iloc[[i]]), ("Similar", similar)]:
            for _, row in group.iterrows():
                values = " | ".join(
                    f"{row[field]:,.0f}" if np.isfinite(row[field]) else "Unknown"
                    for field in features
                )
                response = "Held out" if role == "Candidate" else (
                    "Responded" if row[RESPONSE] else "No response"
                )
                print(f"  {row['csv_line']:.0f} | {role} | {values} | {response}")


if __name__ == "__main__":
    main()
