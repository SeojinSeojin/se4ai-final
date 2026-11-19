import random

from lib import read_csv, col, mean, vectors, neighbors, signup_cols, steady

header, rows = read_csv('data/Marketing_Analytics.csv')

def coupon_stream(header, rows):
    deals = col(header, rows, 'NUMDEALSPURCHASES+')
    web = col(header, rows, 'NUMWEBPURCHASES+')
    catalog = col(header, rows, 'NUMCATALOGPURCHASES+')
    store = col(header, rows, 'NUMSTOREPURCHASES+')
    income = col(header, rows, 'INCOME')
    kid = col(header, rows, 'KIDHOME')

    buys = [w + c + s for w, c, s in zip(web, catalog, store)]
    share = [d / b if b > 0 else 0 for d, b in zip(deals, buys)]

    X = vectors(header, rows, signup_cols(header))
    order = list(range(len(rows)))
    random.Random(1).shuffle(order)
    probes = order[:100]
    stream = order[100:]
    EPS = 0.05

    seen = []
    decided = right = sent = sent_good = lovers = 0
    shown = {False: [], True: []}  # first 3 'no coupon' and first 2 'send coupon' examples
    checks = []
    prev = None

    for n, i in enumerate(stream, 1):
        truth = share[i] >= 0.3

        if len(seen) >= 10:
            nb = neighbors(X, i, seen, 10)
            p = mean(share[j] for j in nb)
            send = p >= 0.3
            decided += 1
            if send == truth:
                right += 1
            if truth:
                lovers += 1
            if send:
                sent += 1
                if truth:
                    sent_good += 1
            if len(shown[send]) < (2 if send else 3):
                shown[send].append(f"  New customer #{i} (income ${income[i]:,.0f}, {kid[i]:.0f} kids at home): {'send coupon' if send else 'no coupon'} (their 10 look-alikes buy {p:.0%} of their purchases on deals)")

        seen.append(i)

        if n % 100 == 0:
            now = [mean(share[j] for j in neighbors(X, q, seen, 10)) >= 0.3 for q in probes]
            if prev is not None:
                moved = 0
                for a, b in zip(now, prev):
                    if a != b:
                        moved += 1
                checks.append((n, moved / len(probes)))
            prev = now

    print(f"Question 1: every new sign-up, send a discount coupon or not? ({len(stream)} customers arrive one at a time, the first 100 kept aside as probes, 10 earlier look-alikes needed before deciding)")
    for line in shown[False] + shown[True]:
        print(line)
    print(f"- I judged {decided} of them: right {right/decided:.1%} of the time, against {1 - lovers/decided:.1%} for a lazy 'never send a coupon'.")
    print(f"- I sent {sent} coupons and {sent_good/sent:.0%} of them reached real deal-lovers, against {lovers/decided:.0%} if you handed them out at random, so we are {sent_good/sent/(lovers/decided):.1f}x better.")
    print("coupon = the customer's 10 most similar earlier sign-ups buy on deals (NUMDEALSPURCHASES+ / web + catalog + store) at least 30% of the time; never send = the lazy baseline")

    print(f"\nQuestion 2: how many sign-ups before my advice stops changing? ({len(probes)} fixed probe customers re-judged every 100 sign-ups)")
    for n, changed in checks:
        print(f"  after {n:4d} sign-ups: {changed:4.0%} of the advice changed")
    at = steady(checks)
    if at is None:
        print(f"- After the last check the advice is still moving around, so I cannot promise it has settled yet.")
    else:
        print(f"- Your advice stops changing after about {at} sign-ups: from then on {EPS:.0%} or fewer of the probe decisions flip per 100 new customers.")
        edge = [n for n, changed in checks if abs(changed - EPS) < 1e-9]
        if len(edge) > 0:
            print(f"  one check earlier, after {edge[0]} sign-ups, exactly {EPS:.0%} of the advice moved -- right on the line -- so read '{at} sign-ups' as 'roughly from here', not as a hard promise")
    print(f"steady = {len(probes)} fixed probe customers, re-judged every 100 sign-ups, stable once {EPS:.0%} flips or fewer happen 3 checks in a row")

coupon_stream(header, rows)
