"""Show Sam how a limited contact list can be ranked and explained."""

import random
from pathlib import Path
from statistics import mean

import ezr


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
FEATURES = (
    "RECENCY", "MNTWINES", "MNTFRUITS", "MNTMEATPRODUCTS",
    "MNTFISHPRODUCTS", "MNTSWEETPRODUCTS", "MNTGOLDPRODS",
    "ACCEPTEDCMP1", "ACCEPTEDCMP2", "ACCEPTEDCMP3", "ACCEPTEDCMP4",
    "ACCEPTEDCMP5",
)
PURCHASE_CHANNELS = ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")
NEIGHBORS = 15
CONTACT_SHARE = 0.20


def main():
    source = ezr.Tbl(ezr.csv(str(DATA)))
    columns = {name: i for i, name in enumerate(source.names)}
    input_columns = {c.at for c in source.x}
    features = [name for name in FEATURES if columns[name] in input_columns]

    def profile(row):
        return [row[columns[name]] for name in features]

    def outcomes(row):
        purchases = [row[columns[name]] for name in PURCHASE_CHANNELS]
        total = "?" if "?" in purchases else sum(purchases)
        return [total, row[columns["RESPONSE+"]], row[columns["CUSTOMER_DAYS+"]]]

    customers = list(enumerate(source.rows, start=1))
    random.Random(42).shuffle(customers)
    split = len(customers) * 4 // 5
    history, candidates = customers[:split], customers[split:]
    profiles = [profile(row) for _, row in history]
    similarity = ezr.Tbl([features, *profiles])
    observed = [outcomes(row) for _, row in history]
    goals = ezr.Tbl([["Purchases+", "Response+", "Tenure+"], *observed])

    ranked = []
    for number, row in candidates:
        current = profile(row)
        closest = sorted(
            range(len(history)),
            key=lambda i: (ezr.xdist(similarity, current, profiles[i]), history[i][0]),
        )[:NEIGHBORS]
        averages = []
        scores = []
        for col in goals.y:
            known = [observed[i][col.at] for i in closest if observed[i][col.at] != "?"]
            average = mean(known) if known else None
            averages.append(average)
            if average is None:
                scores.append(0.5)
            elif col.txt == "Response+":
                scores.append(average)
            else:
                scores.append(ezr.norm(col, average))
        ranked.append((mean(scores), number, averages, scores, closest))

    ranked.sort(key=lambda item: (-item[0], item[1]))
    budget = max(1, int(len(ranked) * CONTACT_SHARE))
    cutoff = ranked[budget - 1]
    print("SAM'S MAIL AND PHONE LIST")
    print(f"Example budget: {budget} of {len(ranked)} customers (about 20%).")
    print(f"Each customer is compared with {NEIGHBORS} of {len(history)} other records "
          "with similar shopping recency, spending by product and prior campaign history.")
    print("The ranking gives equal weight to purchases across web, catalog and store, "
          "campaign response and time as a customer. Tenure is a rough stand-in for staying.")
    print("This is a retrospective demonstration. The records cannot establish future "
          "retention or how many extra sales a call or mailing would generate.")
    print("Customer numbers count data rows starting after the header.")

    def describe(value, measure):
        if value is None:
            return "no recorded outcomes"
        return (f"{value:.1f} purchases", f"{value:.0%} responded",
                f"{value:,.0f} days as a customer")[measure]

    print("\nCONTACT | Three examples from the top of the list")
    for score, number, _, _, closest in ranked[:min(3, budget)]:
        responses = [observed[i][1] for i in closest if observed[i][1] != "?"]
        yes = sum(response == 1 for response in responses)
        print(f"Customer {number} | priority {score * 100:.1f}/100 | "
              f"{yes} of {len(responses)} similar customers with known outcomes responded "
              f"({len(closest) - len(responses)} unknown).")
        for i in closest[:5]:
            response = {0: "did not respond", 1: "responded"}.get(
                observed[i][1], "response unknown"
            )
            print(f"  Similar customer {history[i][0]}: {response}.")

    print("\nSKIP FOR THIS ROUND | Three examples from the bottom of the list")
    skipped = ranked[budget:]
    for score, number, averages, scores, _ in reversed(skipped[-3:]):
        print(f"Customer {number} | priority {score * 100:.1f}/100 | contact cutoff {cutoff[0] * 100:.1f}/100.")
        for measure, component in enumerate(scores):
            if component < cutoff[3][measure]:
                print(f"  For similar customers: {describe(averages[measure], measure)} "
                      f"versus {describe(cutoff[2][measure], measure)} for the customers "
                      "similar to the last person on the contact list.")
    print("\nPriority scores rank customers for the budget. They are not response probabilities.")


if __name__ == "__main__":
    main()
