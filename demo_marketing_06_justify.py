"""Explain two outreach decisions using held-out customer examples."""

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from demo_marketing_01_remember import load_customers
from demo_marketing_02_guess import CHANNELS, RESPONSE
from demo_marketing_04_flow import BUDGET_SHARE
from demo_marketing_05_blame import EARLIER


FIELDS = {
    "RECENCY": "days since last purchase",
    "purchases": "recorded purchases",
    "CUSTOMER_DAYS+": "days as a customer",
    "earlier_offers": "earlier offers accepted (out of five)",
}


def profile(row):
    known = row.notna()
    return ", ".join(
        f"{label} {row[column]:,.0f}" if known[column] else f"{label} unknown"
        for column, label in FIELDS.items()
    )


def main():
    customers = load_customers()
    customers["purchases"] = customers[list(CHANNELS.values())].sum(axis=1, min_count=len(CHANNELS))
    customers["earlier_offers"] = customers[EARLIER].sum(axis=1, min_count=len(EARLIER))
    campaign = customers.loc[customers[RESPONSE].isin([0, 1])]
    train, test = train_test_split(
        campaign, test_size=0.25, random_state=42, stratify=campaign[RESPONSE]
    )
    columns = list(FIELDS)
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression())
    model.fit(train[columns], train[RESPONSE])
    scores = model.predict_proba(test[columns])[:, 1]
    order = scores.argsort(kind="stable")
    budget = max(1, int(len(test) * BUDGET_SHARE))
    skip, contact = order[0], order[-1]
    scaled = model[:-1].transform(test[columns])

    print(f"With room to contact {budget} of {len(test)} customers in this demo, "
          "start with those most likely to respond.")
    print("The estimates assume shopping history and the five earlier offers came before "
          "the last campaign. Purchase counts and time as a customer describe past behavior. "
          "The file gives no later purchase or retention outcomes to check.")

    row = test.iloc[skip]
    print(f"\nSave the contact budget for someone else (CSV line {row.name}).")
    print(f"Estimated response chance is {scores[skip]:.1%}. The last spot on the "
          f"contact list had an estimate of {scores[order[-budget]]:.1%}.")
    contributions = scaled[skip] * model[-1].coef_[0]
    reasons = []
    for i in contributions.argsort():
        column = columns[i]
        if contributions[i] < 0 and row.notna()[column]:
            reasons.append(
                f"{row[column]:,.0f} {FIELDS[column]} "
                f"(the average in past records was {model[1].mean_[i]:,.0f})"
            )
    if reasons:
        print("The facts that lowered this customer's estimate most were "
              + " and ".join(reasons[:2]) + ".")

    row = test.iloc[contact]
    print(f"\nContact this customer (CSV line {row.name}, "
          f"{scores[contact]:.1%} estimated response chance).")
    print(f"Their record shows {profile(row)}.")
    neighbors = NearestNeighbors(n_neighbors=5).fit(model[:-1].transform(train[columns]))
    matches = train.iloc[neighbors.kneighbors(scaled[[contact]], return_distance=False)[0]]
    print("Here are the five closest customers from the past records, matched on the "
          "four details above. Each detail is measured on a comparable scale.")
    for line, match in matches.iterrows():
        response = "Responded" if match[RESPONSE] == 1 else "No response"
        print(f"  CSV line {line} — {response}. {profile(match)}.")
    print(f"{int(matches[RESPONSE].sum())} of the five responded to the last campaign.")


if __name__ == "__main__":
    main()
