"""Estimate campaign response and purchasing by channel for example customers."""

from heapq import nsmallest
from random import Random
from statistics import mean

import ezr
from demo_marketing_01_remember import CHANNELS, DATA


SIGNUP = ("INCOME", "AGE", "KIDHOME", "TEENHOME")
CALL = (*SIGNUP, "RECENCY", "ACCEPTEDCMP1", "ACCEPTEDCMP2", "ACCEPTEDCMP3",
        "ACCEPTEDCMP4", "ACCEPTEDCMP5")
RESPONSE = "RESPONSE+"
CHANNEL_LABELS = ("Online", "By catalog", "In store")


def forecasts(source, training, examples, features, outcomes):
    """Average recorded outcomes from the 25 closest eligible customers."""
    columns = [source.names.index(name) for name in (*features, *outcomes)]

    def project(row):
        return [row[at] for at in columns]

    table = ezr.Tbl([list((*features, *outcomes)), *map(project, training)])
    candidates = [row for row in table.rows if all(row[col.at] != "?" for col in table.y)]
    for row in examples:
        profile = project(row)
        neighbors = nsmallest(25, candidates, key=lambda other: ezr.xdist(table, profile, other))
        yield [mean(other[col.at] for other in neighbors) for col in table.y]


def main():
    source = ezr.Tbl(ezr.csv(str(DATA)))
    rows = source.rows.copy()
    Random(42).shuffle(rows)
    split = len(rows) // 5
    examples, training = rows[:split], rows[split:]
    call_rates = [rate for (rate,) in forecasts(source, training, examples, CALL, (RESPONSE,))]
    purchases = list(forecasts(source, training, examples, SIGNUP, CHANNELS))

    response_at = source.names.index(RESPONSE)
    actual = [row[response_at] for row in examples]
    known = [(rate, answer) for rate, answer in zip(call_rates, actual) if answer != "?"]
    picks = [answer for rate, answer in known if rate >= 0.5]
    rate = call_rates[0]
    print("Will this customer say yes to the next campaign?")
    print(f"  Example customer: {'Yes' if rate >= 0.5 else 'No'}. "
          f"{rate:.0%} of similar customers said yes to the recorded campaign.")
    print("  The guess uses customer details, days since last purchase and earlier offers accepted.")
    print(f"  In a check on {len(known):,} separate customers, {sum(picks)} of the "
          f"{len(picks)} customers guessed yes actually said yes.")
    print(f"  There were {sum(answer for _, answer in known)} actual yes responses in that check.")

    print("\nHow often might a new sign-up shop with us?")
    signup = {name: examples[0][source.names.index(name)] for name in SIGNUP}
    print(f"  Example sign-up: age {signup['AGE']}, income {signup['INCOME']:,}, "
          f"children at home {signup['KIDHOME']}, teens at home {signup['TEENHOME']}.")
    errors = {}
    for name, label, guess in zip(CHANNELS, CHANNEL_LABELS, purchases[0]):
        at = source.names.index(name)
        errors[label] = mean(abs(prediction[CHANNELS.index(name)] - row[at])
                             for row, prediction in zip(examples, purchases) if row[at] != "?")
        print(f"  {label}: about {guess:.1f} purchases over a period like the one in the records.")
    print("  The records give no time period for these purchase counts.")
    print("  On separate customers, the guesses were off by an average of "
          + ", ".join(f"{error:.1f} purchases {label.lower()}" for label, error in errors.items())
          + ".")


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
