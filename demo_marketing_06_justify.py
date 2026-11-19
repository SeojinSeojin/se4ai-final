"""Explain who gets priority for a limited contact budget."""

from random import Random
from statistics import median

import ezr
from demo_marketing_01_remember import purchases
from demo_marketing_02_guess import CHANNELS, DATA, NEIGHBORS, PROFILE, nearest
from demo_marketing_04_flow import PANEL_SIZE, RESPONSE, SEND_AT


def main():
    source = ezr.csv(DATA)
    header = next(source)
    records = list(enumerate(source, start=2))
    Random(42).shuffle(records)
    panel, history = records[:PANEL_SIZE], records[PANEL_SIZE:]

    channel_names = [name for _, name in CHANNELS]
    inputs = (*PROFILE, "RECENCY", *channel_names)
    positions = [header.index(name) for name in inputs]
    channel_positions = [header.index(name) for name in channel_names]
    tenure_at = header.index("CUSTOMER_DAYS+")
    response_at = header.index(RESPONSE)

    def purchase_count(row):
        return purchases(*(row[i] for i in channel_positions))

    def project(row):
        return [row[i] for i in positions]

    typical_purchases = median(count for _, row in history
                               if (count := purchase_count(row)) != "?")
    typical_tenure = median(row[tenure_at] for _, row in history if row[tenure_at] != "?")
    table = ezr.Tbl([[*(name.rstrip("+-") for name in inputs), RESPONSE, "LineX"]])
    for line, row in history:
        if row[response_at] in (0, 1):
            ezr.addRow(table, [*project(row), row[response_at], line])

    skipped, recommended = [], []
    for line, row in panel:
        count, tenure = purchase_count(row), row[tenure_at]
        neighbors = nearest(table, project(row))
        replies = sum(peer[-2] for peer in neighbors)
        reasons = []
        for value, cutoff, label in (
            (count, typical_purchases, "recorded purchases"),
            (tenure, typical_tenure, "days as a customer"),
        ):
            if value == "?":
                reasons.append(f"We're missing their {label}.")
            elif value < cutoff:
                reasons.append(f"They have {value:g} {label}, below the typical {cutoff:g}.")
        if not neighbors:
            reasons.append("We don't have enough information to find comparable customers.")
        elif replies / len(neighbors) < SEND_AT:
            reasons.append(f"Only {replies} of {len(neighbors)} similar customers responded.")
        if reasons:
            skipped.append((line, " ".join(reasons)))
        else:
            recommended.append((line, count, tenure, replies, neighbors))

    print("Who should get priority for mail or calls?")
    print(f"Prioritize customers with at least {typical_purchases:g} recorded purchases and "
          f"{typical_tenure:g} days as a customer, the typical values in the comparison group. "
          f"At least {SEND_AT:.0%} of up to {NEIGHBORS} similar customers must have responded.")
    print("We match on available age, income, children at home, time since the last purchase "
          "and purchase counts by channel. The example customers were held out of the comparison group.")
    print("CSV line numbers identify records. Past purchases and tenure guide prioritization. "
          "A new campaign would be needed to measure effects on buying and retention.")

    print(f"\nWhy skip contact? {len(skipped)} of {len(panel)} example customers")
    for line, reasons in skipped:
        print(f"  CSV line {line}. {reasons}")

    print(f"\nWho should we contact? {len(recommended)} of {len(panel)} example customers")
    recommended.sort(key=lambda result: result[3] / len(result[4]), reverse=True)
    for line, count, tenure, replies, neighbors in recommended:
        print(f"  CSV line {line}. {count} purchases, {tenure} days as a customer. "
              f"{replies} of {len(neighbors)} similar customers responded "
              f"({replies / len(neighbors):.0%}).")
        print("    Closest matches (last campaign)")
        for peer in neighbors[:5]:
            outcome = "Responded" if peer[-2] else "No recorded response"
            print(f"    CSV line {peer[-1]}. {outcome}.")


if __name__ == "__main__":
    main()
