"""Explain contact decisions using the last campaign's customer records."""

from pathlib import Path
from random import Random

import ezr
from demo_marketing_02_guess import HISTORY, NEIGHBORS, neighbor_matches
from demo_marketing_04_flow import CUTOFF, TARGET


def main():
    source = ezr.csv(str(Path(__file__).with_name("data") / "Marketing_Analytics.csv"))
    names = next(source)
    records = list(enumerate(source, start=1))
    Random(42).shuffle(records)
    split = len(records) // 5
    candidates, past = records[:split], records[split:]
    response = names.index(TARGET)
    profile_columns = [names.index(name) for name in HISTORY]

    def profile(row):
        recency, spend, tenure, store, web, catalog = (row[i] for i in profile_columns)
        return (f"{recency} days since last purchase, {spend} total past spending, "
                f"{tenure} days as a customer, {store}/{web}/{catalog} "
                "store/online/catalog purchases")

    print("Who should get a call or mailing?")
    print(f"Start with customers whose {NEIGHBORS} closest past matches had at "
          f"least a {CUTOFF:.0%} yes rate. This is a starting cutoff for a limited budget.")
    print("We match on shopping history and time as a customer. The examples come "
          "from a separate group, and their own campaign answers are kept out of "
          "the decision. Record numbers identify rows after the header.")
    print("Past purchases and time as a customer give context. The file does "
          "not measure whether a new contact would cause someone to buy or stay.")

    shown = {False: 0, True: 0}
    for record, customer, matches in neighbor_matches(names, past, candidates, HISTORY, TARGET):
        yes = sum(row[response] == 1 for _, row in matches)
        rate = yes / len(matches)
        contact = rate >= CUTOFF
        if shown[contact] == 2:
            continue
        shown[contact] += 1
        action = "Contact" if contact else "Skip for now"
        print(f"\n{action} — record {record}")
        print(f"  Shopping history: {profile(customer)}.")
        if contact:
            print(f"  {yes} of {len(matches)} similar customers said yes ({rate:.0%}), "
                  "enough to make the contact list.")
            print("  Here are the five closest matches and their last campaign answers.")
            for match, row in matches[:5]:
                answer = "Said yes" if row[response] == 1 else "No recorded yes"
                print(f"  - Record {match} — {answer}. {profile(row)}.")
        else:
            print(f"  Only {yes} of {len(matches)} customers with similar shopping "
                  f"histories said yes ({rate:.0%}), below our {CUTOFF:.0%} cutoff. "
                  "Save the call or mailing for someone with a higher response rate.")
        if all(count == 2 for count in shown.values()):
            break


if __name__ == "__main__":
    main()
