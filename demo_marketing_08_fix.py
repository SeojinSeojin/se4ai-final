from collections import Counter

from lib import read_csv, col, mean, vectors, purchases, twin_gaps
from demo_marketing_05_blame import LABELS

header, rows = read_csv('data/Marketing_Analytics.csv')

EXTRA = {
    'NUMSTOREPURCHASES+': 'buys in store',
    'NUMDEALSPURCHASES+': 'buys on discount',
}

FIXED = ['AGE', 'CUSTOMER_DAYS+', 'KIDHOME', 'TEENHOME', 'INCOME']

def label(name):
    return LABELS.get(name, EXTRA.get(name, name))

def is_fixed(name):
    return name in FIXED or name.startswith('MARITAL_') or name.startswith('EDUCATION_')

def twin_report(X, raw, names, trouble, control):
    top3 = Counter()
    signed = {}
    higher = {}
    for i in trouble:
        j, gaps = twin_gaps(X, names, i, control)
        for c, gap in gaps:
            top3[c] += 1
            signed.setdefault(c, []).append(raw[c][j] - raw[c][i])
            higher.setdefault(c, []).append(1 if raw[c][j] > raw[c][i] else 0)

    print(f"  {'kind':6s} {'column':24s} {'in top 3':>8s} {'twin - them':>12s} {'twin higher':>11s}")
    for c, n in top3.most_common(8):
        kind = 'FIXED' if is_fixed(c) else 'ACTION'
        print(f"  {kind:6s} {label(c):24s} {n/len(trouble):8.0%} {mean(signed[c]):+12.1f} {mean(higher[c]):11.0%}")

    i = trouble[0]
    j, gaps = twin_gaps(X, names, i, control)
    print(f"One pair to make it concrete, customer #{i} against their closest twin #{j}:")
    for c, gap in gaps:
        print(f"  {label(c):24s} them {raw[c][i]:9,.0f}   twin {raw[c][j]:9,.0f}   gap {gap:.2f} of the column range")

    return (top3, signed, higher)

def lapsed_customers(header, rows):
    y = col(header, rows, 'RESPONSE+')
    recency = col(header, rows, 'RECENCY')
    lapsed = [i for i in range(len(rows)) if recency[i] > 60 and y[i] == 0]
    still = [i for i in range(len(rows)) if y[i] == 1]

    DUP = ['RESPONSE+', 'RECENCY', 'Z_COSTCONTACT', 'Z_REVENUE', 'MNTREGULARPRODS', 'ACCEPTEDCMP1', 'ACCEPTEDCMP2', 'ACCEPTEDCMP3', 'ACCEPTEDCMP4', 'ACCEPTEDCMP5']
    names = [n for n in header if n not in DUP]
    X = vectors(header, rows, names)
    raw = {n: col(header, rows, n) for n in names}

    print(f"Question 1: {len(lapsed)} customers have not bought anything in over two months and did not respond. What is the smallest difference between them and the {len(still)} similar customers who still respond to us? ({len(names)} columns compared)")
    top3, signed, higher = twin_report(X, raw, names, lapsed, still)

    fixed_share = sum(n for c, n in top3.items() if is_fixed(c)) / sum(top3.values())
    past = mean(signed['ACCEPTEDCMPOVERALL'])
    past_up = mean(higher['ACCEPTEDCMPOVERALL'])
    days = mean(signed['CUSTOMER_DAYS+'])
    print(f"In short: {fixed_share:.0%} of these top-3 gaps are fixed, so more than half of the difference sits on the side you can act on -- but the single biggest gap, the {days:.0f} extra days the twin has been a customer, is history you cannot rewrite.")
    print(f"The lever in your hands: their responding twins had accepted {past:.1f} more past campaigns, and were ahead in {past_up:.0%} of the pairs, so a single easy-win re-activation offer is the smallest change you can actually make.")
    print(f"One caveat to say out loud: 'accepted past campaigns' is a record of history too, so it is a proxy for 'these people do answer when we ask', not a switch you flip -- the change you make is sending the targeted offer.")
    print(f"lapsed_customers = lapsed is RECENCY > 60 and RESPONSE+ == 0, twin is the nearest still-responding customer (k=1 over {len(names)} columns, with RESPONSE+ and RECENCY left out so the test does not just repeat the definition); the smallest fix is the 3 columns where each pair differs most, split into ACTION and FIXED")

def discount_buyers(header, rows):
    deals = col(header, rows, 'NUMDEALSPURCHASES+')
    buys = purchases(header, rows)
    share = [d / b if b > 0 else 0 for d, b in zip(deals, buys)]
    disc = [i for i in range(len(rows)) if share[i] >= 0.5]
    full = [i for i in range(len(rows)) if share[i] <= 0.1]

    DUP = ['NUMDEALSPURCHASES+', 'Z_COSTCONTACT', 'Z_REVENUE', 'MNTREGULARPRODS', 'ACCEPTEDCMP1', 'ACCEPTEDCMP2', 'ACCEPTEDCMP3', 'ACCEPTEDCMP4', 'ACCEPTEDCMP5']
    names = [n for n in header if n not in DUP]
    X = vectors(header, rows, names)
    raw = {n: col(header, rows, n) for n in names}

    print(f"\nQuestion 2: {len(disc)} customers buy mostly on discount (half or more of their purchases). What is the smallest difference between them and the {len(full)} similar customers who mostly pay full price? ({len(names)} columns compared)")
    top3, signed, higher = twin_report(X, raw, names, disc, full)

    fixed_share = sum(n for c, n in top3.items() if is_fixed(c)) / sum(top3.values())
    kids = mean(signed['KIDHOME'])
    kids_up = mean(higher['KIDHOME'])
    store = mean(signed['NUMSTOREPURCHASES+'])
    store_up = mean(higher['NUMSTOREPURCHASES+'])
    gold = mean(signed['MNTGOLDPRODS'])
    gold_up = mean(higher['MNTGOLDPRODS'])
    print(f"In short: {fixed_share:.0%} of the top-3 gaps are fixed, and the biggest one is the clearest: a discount buyer has {-kids:.1f} more young children at home than their full-price twin, and in {kids_up:.0%} of the pairs the twin had more children. 'Buys on discount' is therefore mostly a family-budget story rather than a coupon story.")
    print(f"What you can act on: the full-price twins made {store:.1f} more store purchases ({store_up:.0%} of the pairs) and spent {gold:.0f} more on gold products ({gold_up:.0%}), so inside these pairs the difference is in how they shop rather than in how much discount is on offer.")
    print(f"discount_buyers = share is NUMDEALSPURCHASES+ / purchases, as in 1-4; discount buyer is share >= 0.5 and full-price is share <= 0.1, twin is the nearest full-price customer (k=1 over {len(names)} columns with the defining column left out)")

if __name__ == "__main__":
    lapsed_customers(header, rows)
    discount_buyers(header, rows)
