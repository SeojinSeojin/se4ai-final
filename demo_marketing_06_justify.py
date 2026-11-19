"""Explain outreach decisions for a sample of existing customers."""

from heapq import nsmallest
from pathlib import Path
from random import Random
from statistics import mean

import ezr
from demo_marketing_02_guess import CAMPAIGN, fit
from demo_marketing_04_flow import PURCHASES, RESPONSE, TENURE


def main():
    path = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
    source = ezr.Tbl(ezr.csv(str(path)))
    columns = {name: index for index, name in enumerate(source.names)}
    response, tenure, recency = (columns[name] for name in (RESPONSE, TENURE, "RECENCY"))
    channels = [columns[name] for name in PURCHASES]
    records = list(enumerate(source.rows, start=1))
    Random(42).shuffle(records)
    candidates = records[:10]
    history = [(record, row) for record, row in records[10:]
               if all(row[i] != "?" for i in [response, tenure, *channels])]
    model = fit(source, [row for _, row in history], CAMPAIGN, {RESPONSE})

    ranked = []
    for record, customer in candidates:
        peers = nsmallest(30, history, key=lambda pair: ezr.xdist(model, customer, pair[1]))
        score = (
            sum(row[response] for _, row in peers),
            mean(sum(row[i] for i in channels) for _, row in peers),
            mean(row[tenure] for _, row in peers),
        )
        ranked.append((score, record, customer, peers))
    ranked.sort(key=lambda entry: (entry[0], -entry[1]), reverse=True)
    contacts = 2
    cutoff, cutoff_record, _, _ = ranked[contacts - 1]

    print("Who gets the two mail or phone slots in this sample of ten customers?")
    print("We compare each customer with 30 past customers using shopping history,")
    print("earlier offers, time as a customer, age, income and household details.")
    print("We rank by how many similar customers responded to the recorded campaign.")
    print("Ties go to higher average purchases, then longer average time as a customer,")
    print("then lower record number. Time as a customer is our stand-in for staying.")
    print("The ten candidates' campaign responses were held out. Record numbers start")
    print("at 1 after the CSV header. Past responses help rank this list for a test.")

    print("\nContact")
    for (yes, purchases, days), record, customer, peers in ranked[:contacts]:
        print(f"  Record {record} — {yes} of {len(peers)} similar customers responded. "
              f"They averaged {purchases:.1f} purchases and {days:.1f} days as customers.")
        print(f"    This customer last bought {customer[recency]} days ago and made "
              f"{sum(customer[i] for i in channels)} purchases.")
        print("    Closest examples from the same group")
        for peer_record, row in peers[:5]:
            answer = "Yes" if row[response] else "No"
            print(f"    Record {peer_record} — last bought {row[recency]} days ago, "
                  f"{sum(row[i] for i in channels)} purchases, responded? {answer}.")

    print(f"\nSkip for this round (compared with record {cutoff_record}, the last contact slot)")
    for (yes, purchases, days), record, _, peers in ranked[contacts:]:
        if yes < cutoff[0]:
            reason = (f"only {yes} of {len(peers)} similar customers responded, "
                      f"versus {cutoff[0]} at the cutoff")
        elif purchases < cutoff[1]:
            reason = (f"response was tied, and similar customers averaged fewer purchases "
                      f"({purchases:.1f} versus {cutoff[1]:.1f})")
        elif days < cutoff[2]:
            reason = (f"response and purchases were tied, and similar customers had been "
                      f"with us for fewer days ({days:.1f} versus {cutoff[2]:.1f})")
        else:
            reason = "all three measures were tied, so the lower record number got the slot"
        print(f"  Record {record} — {reason}.")


if __name__ == "__main__":
    main()
