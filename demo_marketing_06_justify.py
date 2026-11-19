"""Explain contact decisions with outcomes from similar past customers."""

from pathlib import Path
from random import Random
from statistics import median

import ezr
from demo_marketing_02_guess import CHANNELS, PROFILE, fit
from demo_marketing_04_flow import PANEL_SIZE, SEND_THRESHOLD


def main():
    source = ezr.csv(str(Path(__file__).with_name("data") / "Marketing_Analytics.csv"))
    names = next(source)
    customers = list(enumerate(source, start=1))
    Random(42).shuffle(customers)
    panel, history = customers[:PANEL_SIZE], customers[PANEL_SIZE:]

    targets = ("RESPONSE+", "CUSTOMER_DAYS+", *CHANNELS.values())
    profile_at = [names.index(name) for name in PROFILE]
    outcome_at = [names.index(name) for name in targets]
    complete = [
        (number, row) for number, row in history
        if row[outcome_at[0]] in (0, 1) and all(row[i] != "?" for i in outcome_at)
    ]
    if not complete:
        print("There are no past customers with complete response, purchase and tenure records.")
        return
    table = fit(names, [row for _, row in complete], PROFILE, targets)
    past = list(zip((number for number, _ in complete), table.rows))

    def outcomes(row):
        response, days, *counts = row[len(PROFILE):]
        return response == 1, sum(counts), days

    purchase_cutoff = median(outcomes(row)[1] for row in table.rows)
    tenure_cutoff = median(outcomes(row)[2] for row in table.rows)
    print(f"Prioritize contact when at least {SEND_THRESHOLD:.0%} of the 25 closest past")
    print(f"customers responded to the last campaign, made at least {purchase_cutoff:g}")
    print(f"purchases across store, web and catalog, and had been customers for")
    print(f"at least {tenure_cutoff:g} days. The purchase and tenure cutoffs are")
    print("the medians in the past records. Recorded tenure is our proxy for staying.")
    print("We match on age, income, and children and teens at home. We use past")
    print("customers with complete outcomes and keep example customers out of that group.")
    print("Row numbers count from 1 after the header.")

    shown = set()
    for number, row in panel:
        profile = [row[i] for i in profile_at]
        nearest = sorted(past, key=lambda pair: ezr.xdist(table, profile, pair[1]))[:25]
        results = [outcomes(peer) for _, peer in nearest]
        total = len(results)
        qualified = sum(
            responded and purchases >= purchase_cutoff and days >= tenure_cutoff
            for responded, purchases, days in results
        )
        contact = qualified / total >= SEND_THRESHOLD
        if contact in shown:
            continue
        shown.add(contact)

        decision = "Prioritize contact" if contact else "Save the contact budget"
        print(f"\nCustomer row {number:,} — {decision}")
        print(f"{qualified} of {total} similar customers ({qualified / total:.0%}) met all three conditions.")
        if contact:
            print("Here are the five closest matches and what happened in the last campaign.")
            for (peer_number, _), (responded, purchases, days) in zip(nearest[:5], results):
                response = "Responded" if responded else "No response"
                print(f"  Row {peer_number:,} | {response} | {purchases} purchases | {days:,} days as a customer")
        else:
            missed_response = sum(not responded for responded, _, _ in results)
            missed_purchases = sum(purchases < purchase_cutoff for _, purchases, _ in results)
            missed_tenure = sum(days < tenure_cutoff for _, _, days in results)
            print(f"That falls below the {SEND_THRESHOLD:.0%} cutoff. Among these matches,")
            print(f"{missed_response} did not respond, {missed_purchases} bought fewer than "
                  f"{purchase_cutoff:g} times, and {missed_tenure} had")
            print(f"been customers for fewer than {tenure_cutoff:g} days. Some fell short in several ways.")
        if len(shown) == 2:
            break
    if len(shown) < 2:
        print("\nThe held-out sample produced only one type of decision.")


if __name__ == "__main__":
    main()
