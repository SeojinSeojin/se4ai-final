"""Explain a budget-limited contact list using historical customer records."""

from dataclasses import dataclass
from pathlib import Path
from random import Random
from statistics import mean

import ezr


DATA = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
CANDIDATES = 40
CONTACT_SLOTS = 5
NEIGHBORS = 15
FEATURES = ("RECENCY", "MNTWINES", "MNTREGULARPRODS",
            "ACCEPTEDCMP1", "ACCEPTEDCMP2", "ACCEPTEDCMP3",
            "ACCEPTEDCMP4", "ACCEPTEDCMP5")
CHANNELS = ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")
OUTCOMES = ("RESPONSE+", "Purchases+", "CUSTOMER_DAYS+")
# Response gets the most weight, followed by purchase activity and tenure.
WEIGHTS = (0.70, 0.20, 0.10)


@dataclass
class Recommendation:
    line: int
    profile: list
    neighbors: list
    estimates: tuple
    contributions: tuple

    @property
    def score(self):
        return sum(self.contributions)


def project(row, index):
    purchases = [row[index[name]] for name in CHANNELS]
    return [
        *(row[index[name]] for name in FEATURES),
        row[index["RESPONSE+"]],
        "?" if "?" in purchases else sum(purchases),
        row[index["CUSTOMER_DAYS+"]],
    ]


def recommend(table, history, line, profile):
    nearest = sorted(
        history, key=lambda record: ezr.xdist(table, profile, record[1])
    )[:NEIGHBORS]
    estimates = tuple(mean(row[col.at] for _, row in nearest) for col in table.y)
    contributions = tuple(
        weight * mean(
            row[col.at] if col.txt == "RESPONSE+" else ezr.norm(col, row[col.at])
            for _, row in nearest
        )
        for weight, col in zip(WEIGHTS, table.y)
    )
    return Recommendation(line, profile, nearest, estimates, contributions)


def display_values(estimates):
    response, purchases, tenure = estimates
    return f"{response:.0%} responded, {purchases:.1f} purchases, {tenure:,.0f} days as customers"


def explain_skip(candidate, cutoff):
    gaps = [b - a for a, b in zip(candidate.contributions, cutoff.contributions)]
    largest = max(range(len(gaps)), key=gaps.__getitem__)
    if gaps[largest] <= 0:
        return "tied with the last contact slot. CSV line number broke the tie."

    current = candidate.estimates[largest]
    benchmark = cutoff.estimates[largest]
    if largest == 0:
        reason = f"fewer similar customers responded ({current:.0%} vs {benchmark:.0%})"
    elif largest == 1:
        reason = f"similar customers had lower purchase activity ({current:.1f} vs {benchmark:.1f} purchases on average)"
    else:
        reason = f"similar customers had been shopping here for less time ({current:,.0f} vs {benchmark:,.0f} days on average)"
    # The average of normalized values can rank differently from the raw average.
    if largest != 0 and current >= benchmark:
        metric = ("purchase activity", "tenure")[largest - 1]
        reason = f"similar customers scored lower on {metric} after putting it on a common scale"
    return f"{reason} compared with the last customer on the contact list."


def describe_profile(row):
    recency, wine, regular, *offers = row[:len(FEATURES)]
    recency = "unknown" if recency == "?" else f"{recency} days"
    wine = "unknown" if wine == "?" else f"{wine:,}"
    regular = "unknown" if regular == "?" else f"{regular:,}"
    accepted = "unknown" if "?" in offers else f"{sum(offers)} of {len(offers)}"
    return (f"last purchase {recency}, wine spend {wine}, regular product spend "
            f"{regular}, earlier offers accepted {accepted}")


def main():
    source = iter(ezr.csv(str(DATA)))
    index = {name: at for at, name in enumerate(next(source))}
    records = [(line, project(row, index)) for line, row in enumerate(source, 2)]
    Random(42).shuffle(records)
    candidates, history = records[:CANDIDATES], records[CANDIDATES:]
    history = [record for record in history if "?" not in record[1][-len(OUTCOMES):]]
    table = ezr.Tbl([list(FEATURES + OUTCOMES), *(row for _, row in history)])

    ranked = sorted(
        (recommend(table, history, line, row[:len(FEATURES)]) for line, row in candidates),
        key=lambda candidate: (-candidate.score, candidate.line),
    )
    contacts, skipped = ranked[:CONTACT_SLOTS], ranked[CONTACT_SLOTS:]
    cutoff = contacts[-1]

    print(f"Sam's contact list for a sample of {CANDIDATES} customers")
    print(f"Demo budget: {CONTACT_SLOTS} mail or phone contacts. Numbers identify CSV lines.")
    print(f"Each decision uses the {NEIGHBORS} closest records from {len(history):,} historical records.")
    print("We match on time since the last purchase, recorded spending, and earlier offer acceptances.")
    print("Response counts most. Recorded purchases and time as a customer also count.")
    print("Time as a customer is a rough stand-in for loyalty. Future retention is unknown.")

    print("\nWho should we contact?")
    response_at = len(FEATURES)
    for candidate in contacts:
        print(f"  Customer {candidate.line}: Among similar customers, {display_values(candidate.estimates)} on average.")
        print(f"    Customer profile: {describe_profile(candidate.profile)}")
        print("    Five closest historical examples")
        for line, row in candidate.neighbors[:5]:
            response = "responded" if row[response_at] == 1 else "did not respond"
            print(f"      {line}: {describe_profile(row)}. {response.capitalize()}.")

    print("\nWho should we skip with this budget, and why?")
    for candidate in skipped:
        print(f"  Customer {candidate.line}: {explain_skip(candidate, cutoff)}")

    print("\nThese are past-customer comparisons. The data does not tell us whether mail or phone works better.")


if __name__ == "__main__":
    main()
