"""Explain two paid outreach decisions using recorded customer outcomes."""
from statistics import median

from demo_marketing_01_remember import RESPONSE, TENURE, customers, purchases
from demo_marketing_02_guess import nearest
from demo_marketing_04_flow import MIN_CHANCE, TARGET
from demo_marketing_05_blame import previous_response

FEATURES = ("purchases", "RECENCY", TENURE, "earlier_response")


def profile(row):
    purchases_text = "unknown" if row["purchases"] is None else f'{row["purchases"]:g}'
    recency = "unknown" if row["RECENCY"] is None else f'{row["RECENCY"]:g}'
    tenure = "unknown" if row[TENURE] is None else f'{row[TENURE]:g}'
    earlier = {0: "no", 1: "yes"}.get(row["earlier_response"], "unknown")
    return (f"{purchases_text} purchases, {recency} days since last purchase, "
            f"{tenure} days with us, accepted an earlier offer: {earlier}")


def main():
    rows = []
    seen = set()
    for line, row in customers():
        record = tuple(row.items())
        if record in seen:
            continue
        seen.add(record)
        rows.append(dict(row, line=line, purchases=purchases(row),
                         earlier_response=previous_response(row)))
    candidates, history = rows[:50], rows[50:]
    typical_purchases = median(row["purchases"] for row in history if row["purchases"] is not None)
    typical_tenure = median(row[TENURE] for row in history if row[TENURE] is not None)
    for row in history:
        count, tenure, response = row["purchases"], row[TENURE], row[RESPONSE]
        row[TARGET] = None if None in (count, tenure, response) else int(
            response == 1 and count >= typical_purchases and tenure >= typical_tenure
        )

    examples = []
    for row in candidates:
        neighbors = nearest(row, history, FEATURES, TARGET)
        if neighbors:
            qualified = sum(peer[TARGET] for peer in neighbors)
            examples.append((qualified / len(neighbors), row, neighbors, qualified))

    print("Mail and phone priorities for Sam")
    print("Put paid outreach first when at least "
          f"{MIN_CHANCE:.0%} of similar customers met all three goals:")
    print(f"  Responded to the recorded campaign, made at least {typical_purchases:g} purchases,")
    print(f"  and had been a customer for at least {typical_tenure:g} days.")
    print("The purchase and tenure cutoffs are typical values from the comparison group.")
    print("Customer tenure is the available sign of loyalty. Future retention is unknown.")
    print("After dropping duplicate records, we compared the first 50 with the rest using")
    print("shopping frequency, time since last purchase, tenure, and earlier offer acceptance.")

    for contact in (False, True):
        matching = [item for item in examples if (item[0] >= MIN_CHANCE) == contact]
        print()
        if not matching:
            print(f"No example {'met' if contact else 'fell below'} the outreach cutoff.")
            continue
        select = max if contact else min
        share, row, neighbors, qualified = select(matching, key=lambda item: item[0])
        action = "Prioritize paid contact" if contact else "Skip paid contact for now"
        print(f"{action} for the customer on CSV line {row['line']}.")
        print(f"  Their record shows {profile(row)}.")
        replied = sum(peer[RESPONSE] == 1 for peer in neighbors)
        print(f"  {replied} of {len(neighbors)} similar customers responded to the recorded campaign.")
        print(f"  {qualified} of {len(neighbors)} ({share:.0%}) met all three goals, "
              f"{'meeting' if contact else 'below'} the {MIN_CHANCE:.0%} outreach cutoff.")
        if contact:
            print("  Five closest examples and their recorded campaign responses:")
            for peer in neighbors[:5]:
                response = "Yes" if peer[RESPONSE] == 1 else "No"
                print(f"    CSV line {peer['line']} — Responded? {response}. {profile(peer)}.")


if __name__ == "__main__":
    main()
