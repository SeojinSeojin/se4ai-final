"""Explain outreach recommendations using past campaign responses."""

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from demo_marketing_01_remember import load_customers

FEATURES = {
    "RECENCY": "Days since last purchase",
    "CUSTOMER_DAYS": "Days as a customer",
    "MNTTOTAL": "Total recorded spending",
    "PURCHASES": "Purchases across web, catalog and store",
    "ACCEPTEDCMPOVERALL": "Earlier campaigns accepted",
}


def show_reasons(customer, typical, contributions):
    print("  The strongest clues that lowered this customer's estimate:")
    for index in contributions.argsort()[:2]:
        if contributions[index] >= 0:
            break
        column = list(FEATURES)[index]
        print(f"  {FEATURES[column]} — {customer[column]:,.0f}, compared with "
              f"{typical[column]:,.0f} for a typical customer.")


def main():
    customers = load_customers()
    channels = ["NUMWEBPURCHASES", "NUMCATALOGPURCHASES", "NUMSTOREPURCHASES"]
    customers["PURCHASES"] = customers[channels].sum(axis=1, min_count=len(channels))
    labeled = customers.loc[customers["RESPONSE"].isin([0, 1])]
    history, candidates = train_test_split(
        labeled, test_size=0.2, random_state=42, stratify=labeled["RESPONSE"]
    )

    columns = list(FEATURES)
    model = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression()
    ).fit(history[columns], history["RESPONSE"])
    chances = model.predict_proba(candidates[columns])[:, 1]
    best, lowest = chances.argmax(), chances.argmin()
    contact_count = max(1, len(candidates) // 10)
    cutoff = sorted(chances, reverse=True)[contact_count - 1]

    print("WHO SHOULD SAM CONTACT?")
    print(f"Assume the budget covers {contact_count} of these {len(candidates)} example "
          f"customers. Ranking by estimated response puts the cutoff at {cutoff:.1%}.")
    print("The estimates use shopping and campaign history. Past spending and time as a "
          "customer describe the relationship so far. The data tracks response to a past "
          "campaign and leaves future purchases, retention and the effect of a call or mailing unknown.")

    skip = candidates.iloc[lowest]
    typical = history[columns].median()
    transform = model[:-1]
    difference = transform.transform(candidates[columns].iloc[[lowest]])[0]
    difference -= transform.transform(typical.to_frame().T)[0]
    contributions = difference * model[-1].coef_[0]
    print(f"\nSKIP FOR THIS ROUND — CSV line {skip.name}")
    print(f"  Estimated response is {chances[lowest]:.1%}, below the {cutoff:.1%} budget cutoff.")
    show_reasons(skip, typical, contributions)

    contact = candidates.iloc[best]
    neighbors = NearestNeighbors(n_neighbors=5).fit(transform.transform(history[columns]))
    positions = neighbors.kneighbors(
        transform.transform(candidates[columns].iloc[[best]]), return_distance=False
    )[0]
    similar = history.iloc[positions]
    print(f"\nCONTACT FIRST — CSV line {contact.name}")
    print(f"  Estimated response is {chances[best]:.1%}, the highest in the example group.")
    print(f"  {int(similar['RESPONSE'].sum())} of the {len(similar)} closest customers "
          "in the earlier records responded.")
    print("  Similarity uses the shopping and campaign history shown below, with "
          "each measure put on a comparable scale.")
    profiles = customers.loc[[contact.name, *similar.index], columns].rename(columns=FEATURES)
    profiles["Responded"] = ["Customer to contact", *similar["RESPONSE"].map({0: "No", 1: "Yes"})]
    print(profiles.rename_axis("CSV line").to_string(na_rep="Unknown"))


if __name__ == "__main__":
    main()
