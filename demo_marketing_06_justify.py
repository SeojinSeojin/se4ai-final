"""Explain whom to contact using outcomes from similar past customers."""

from pathlib import Path
from random import Random
from statistics import mean

import ezr


DATA = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
PROFILE = ("RECENCY", "MNTWINES", "MNTREGULARPRODS", "ACCEPTEDCMPOVERALL")
PURCHASES = ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")
NEIGHBORS = 15


def describe(record):
    line, row = record
    recency, wine, regular, offers = row[:4]
    return (
        f'CSV row {line}: {recency} day{"s" if recency != 1 else ""} since last purchase, '
        f"{wine} wine spending, {regular} regular-product spending, "
        f"{offers} earlier offers accepted"
    )


def outcomes(records):
    return tuple(mean(record[1][at] for record in records) for at in (-3, -2, -1))


def summary(records):
    response, purchases, tenure = outcomes(records)
    return (
        f"{round(response * len(records))} of {len(records)} accepted the offer, "
        f"averaging {purchases:.1f} recorded purchases and {tenure:,.0f} days as customers"
    )


def main():
    with DATA.open(encoding="utf-8-sig") as source:
        # Keep physical line numbers for lookup because the file has no customer ID.
        header = next(source).strip().split(",")
        at = {name: pos for pos, name in enumerate(header)}
        records = []
        for line, raw in enumerate(source, start=2):
            if not raw.strip():
                continue
            row = [ezr.atom(cell) for cell in raw.split(",")]
            profile = [row[at[name]] for name in PROFILE]
            response, tenure = (row[at[name]] for name in ("RESPONSE+", "CUSTOMER_DAYS+"))
            channels = [row[at[name]] for name in PURCHASES]
            if response in (0, 1) and "?" not in [tenure, *channels]:
                records.append((line, [*profile, response, sum(channels), tenure]))

    Random(42).shuffle(records)
    split = len(records) * 4 // 5
    history, candidates = records[:split], records[split:]
    table = ezr.Tbl([list(PROFILE) + ["RESPONSE+", "Purchases+", "Tenure+"],
                     *(row for _, row in history)])
    _, purchase_column, tenure_column = table.y

    ranked = []
    for candidate in candidates:
        nearest = sorted(history, key=lambda record: (
            ezr.xdist(table, candidate[1], record[1]), record[0]
        ))[:NEIGHBORS]
        response, purchases, tenure = outcomes(nearest)
        score = (0.6 * response + 0.25 * ezr.norm(purchase_column, purchases)
                 + 0.15 * ezr.norm(tenure_column, tenure))
        ranked.append((score, candidate, nearest))

    ranked.sort(key=lambda item: (-item[0], item[1][0]))
    budget = max(1, len(ranked) // 5)
    contact = ranked[:budget]

    print("Mail and phone shortlist")
    print(f"Example budget: {budget} of {len(candidates)} customers (about 1 in 5).")
    print("I look for 15 past customers with similar shopping recency, spending, "
          "and earlier offer acceptance.")
    print("The ranking gives most weight to offer acceptance, then purchase count "
          "and time as a customer.")
    print("I treat the shopping profile as available before contact. Recorded "
          "purchases and tenure give context for buying and loyalty.")
    print(f"Across the {len(history):,} past customers, {outcomes(history)[0]:.0%} "
          "accepted the offer.")
    print("In a held-out check, the shortlist's actual offer acceptance was "
          f"{outcomes([candidate for _, candidate, _ in contact])[0]:.0%}, "
          f"compared with {outcomes(candidates)[0]:.0%} across the full group.")

    _, customer, nearest = ranked[-1]
    print("\nSKIP FOR THIS MAILING")
    print(describe(customer))
    print(f"Among the closest past customers, {summary(nearest)}.")
    print(f"For comparison, the last customer within budget had similar customers "
          f"with these results: {summary(contact[-1][2])}.")
    print("The weaker results among comparable customers put this customer "
          "below the budget cutoff.")

    _, customer, nearest = contact[0]
    print("\nCONTACT")
    print(describe(customer))
    print(f"Among the closest past customers, {summary(nearest)}.")
    print("Closest individual examples and their recorded offer responses:")
    for record in nearest[:5]:
        response = "accepted" if record[1][-3] == 1 else "did not accept"
        print(f"  {describe(record)}. This customer {response} the offer.")


if __name__ == "__main__":
    main()
