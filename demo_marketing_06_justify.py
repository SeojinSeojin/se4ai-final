"""Explain a small, budget-limited contact list using historical peers."""

from itertools import islice
from pathlib import Path
from random import Random
from statistics import mean

import ezr


DATA = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
PROFILES = ("RECENCY", "MNTREGULARPRODS", "ACCEPTEDCMPOVERALL")
PURCHASES = ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")
OUTCOMES = ("RESPONSE+", "Recorded purchases+", "CUSTOMER_DAYS+", "COMPLAIN-")
CANDIDATES = 10
CONTACTS = 3
PEERS = 25


def weakest_evidence(estimates, cutoff):
    """Describe where this customer's evidence falls furthest below the cutoff."""
    names = (
        "a lower campaign response rate",
        "fewer recorded purchases",
        "shorter customer relationships to date",
        "a higher complaint rate",
    )
    differences = [other - own for own, other in zip(estimates, cutoff)]
    weakest = max(range(len(differences)), key=differences.__getitem__)
    if differences[weakest] > 0:
        return f" Their peers showed {names[weakest]} than the peers of the last customer selected."
    return ""


def main():
    source = ezr.csv(str(DATA))
    columns = {name: at for at, name in enumerate(next(source))}
    records = list(enumerate(source, start=2))
    Random(42).shuffle(records)

    def profile(row):
        return [row[columns[name]] for name in PROFILES]

    def history(row):
        purchases = [row[columns[name]] for name in PURCHASES]
        return [
            row[columns["RESPONSE+"]],
            "?" if "?" in purchases else sum(purchases),
            row[columns["CUSTOMER_DAYS+"]],
            row[columns["COMPLAIN-"]],
        ]

    candidates = [(number, profile(row)) for number, row in records[:CANDIDATES]]
    reference_ids, reference_rows = [], []
    for number, row in islice(records, CANDIDATES, None):
        outcomes = history(row)
        if "?" not in outcomes:
            reference_ids.append(number)
            reference_rows.append(profile(row) + outcomes)
    table = ezr.Tbl([PROFILES + OUTCOMES, *reference_rows])

    def assess(candidate):
        number, customer = candidate
        peers = sorted(
            zip(reference_ids, table.rows),
            key=lambda peer: (ezr.xdist(table, customer, peer[1]), peer[0]),
        )[:PEERS]
        averages = [mean(row[col.at] for _, row in peers) for col in table.y]
        response, purchases, tenure, complaints = averages
        # Give response, purchasing, tenure, and avoiding complaints equal weight.
        strengths = (
            response,
            ezr.norm(table.y[1], purchases),
            ezr.norm(table.y[2], tenure),
            1 - complaints,
        )
        return mean(strengths), number, customer, peers, averages, strengths

    ranked = sorted(map(assess, candidates), key=lambda item: (-item[0], item[1]))
    selected = [item for item in ranked if item[4][0] > 0][:CONTACTS]
    selected_ids = {item[1] for item in selected}
    print(f"Contact {len(selected)} of {CANDIDATES} sample customers with a budget of {CONTACTS} contacts.")
    print("A customer qualifies only if at least one of their closest peers responded.")
    print(f"Each decision uses the {PEERS} closest of {len(table.rows):,} other records,")
    print("matched on days since last purchase, regular-product spending, and")
    print("prior campaign acceptances. Customer numbers are CSV line numbers.")
    print("The ranking weighs response, recorded purchases across web, catalog,")
    print("and store, customer tenure, and a low complaint rate equally.")
    print("These are historical signals. Tenure measures time as a customer so")
    print("far, and the file cannot tell us who will stay or what contact will change.")

    def describe(values):
        recency, spend, accepted = (v if v != "?" else "unknown" for v in values)
        return f"days since purchase {recency}, regular-product spend {spend}, prior offers accepted {accepted}"

    for _, number, customer, peers, averages, strengths in ranked:
        contact = number in selected_ids
        action = "CONTACT" if contact else "SKIP THIS ROUND"
        response, purchases, tenure, complaints = averages
        print(f"\n{action} — customer {number} ({describe(customer)})")
        print(f"  Among similar customers, {round(response * len(peers))} of {len(peers)} "
              f"responded and {round(complaints * len(peers))} complained.")
        print(f"  They averaged {purchases:.1f} purchases and {tenure:,.0f} days as customers.")
        if contact:
            print("  Three closest customers and their campaign results")
            for peer_number, peer in peers[:3]:
                responded = "responded" if peer[table.y[0].at] == 1 else "did not respond"
                print(f"    Customer {peer_number} {responded} ({describe(peer[:len(PROFILES)])}).")
        elif response == 0:
            print("  None of their closest peers responded, so save the contact budget.")
        else:
            print(f"  Other customers ranked higher for the {CONTACTS} contact slots."
                  f"{weakest_evidence(strengths, selected[-1][-1])}")


if __name__ == "__main__":
    main()
