"""Explain outreach decisions and show comparable campaign results."""

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors

from demo_marketing_01_remember import CHANNELS, load_customers
from demo_marketing_04_flow import COUPON_SHARE, coupon_advice, fit_coupon_policy


FIELDS = {
    "PURCHASES": "purchases across store, web and catalog",
    "RECENCY": "days since last purchase",
    "CUSTOMER_DAYS": "days as a customer",
    "ACCEPTEDCMPOVERALL": "earlier offers accepted",
}


def describe(profile):
    return ", ".join(
        f"{profile[field]:g} {label}" if np.isfinite(profile[field]) else f"unknown {label}"
        for field, label in FIELDS.items()
    )


def main():
    customers = load_customers().dropna(subset=["RESPONSE"]).assign(
        PURCHASES=lambda rows: rows[CHANNELS].sum(axis=1, min_count=len(CHANNELS))
    )
    history, candidates = train_test_split(
        customers, test_size=0.25, random_state=42, stratify=customers["RESPONSE"]
    )
    fields = list(FIELDS)
    model, cutoff = fit_coupon_policy(history, fields)
    send, chances = coupon_advice((model, cutoff), candidates[fields])

    # Use the same imputation and scaling for explanations and comparisons.
    preprocessing = model[:-1]
    typical = history[fields].median().to_frame().T
    profiles = preprocessing.transform(candidates[fields])
    effects = (profiles - preprocessing.transform(typical)) * model[-1].coef_[0]
    neighbors = NearestNeighbors(n_neighbors=5).fit(preprocessing.transform(history[fields]))

    print("Who should Sam contact with a limited mail and phone budget?")
    print(f"Start with the response score reached by roughly the top {COUPON_SHARE:.0%} "
          f"of past customers ({cutoff:.1%}).")
    print("The score uses shopping history, time as a customer and earlier offers accepted.")
    print("It estimates campaign response. Future purchases and retention are unmeasured.")
    print("CSV row numbers count the header as row 1.")

    deferred = np.flatnonzero(~send)
    print("\nWhy hold off on contacting these customers?")
    for i in deferred[np.argsort(chances[deferred])[:2]]:
        customer = candidates.iloc[i]
        print(f"  Hold off on row {customer.name}. Estimated response is {chances[i]:.1%}, "
              f"below the {cutoff:.1%} cutoff.")
        for j in np.argsort(effects[i])[:2]:
            field = fields[j]
            if effects[i, j] < 0 and np.isfinite(customer[field]):
                print(f"    {FIELDS[field].capitalize()} was {customer[field]:g}, versus "
                      f"{typical.iloc[0][field]:g} for a typical past customer. "
                      "That lowered the estimate.")

    recommended = np.flatnonzero(send)
    print("\nWho should Sam contact, and how did similar customers respond?")
    for i in recommended[np.argsort(-chances[recommended])[:2]]:
        customer = candidates.iloc[i]
        print(f"  Contact row {customer.name}. Estimated response is {chances[i]:.1%}.")
        print(f"    Customer profile ({describe(customer)}).")
        indices = neighbors.kneighbors(profiles[[i]], return_distance=False)[0]
        examples = history.iloc[indices]
        print(f"    {int(examples['RESPONSE'].sum())} of the {len(examples)} closest "
              "past customers responded to the last campaign.")
        for row, example in examples.iterrows():
            response = "Responded" if example["RESPONSE"] else "Did not respond"
            print(f"    Row {row}. {response} ({describe(example)}).")


if __name__ == "__main__":
    main()
