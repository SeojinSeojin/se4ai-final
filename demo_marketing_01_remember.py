from lib import read_csv, col, norm, mean
from statistics import median

header, rows = read_csv('data/Marketing_Analytics.csv')

def best_customers(header, rows):
    days = col(header, rows, 'CUSTOMER_DAYS+')
    recency = col(header, rows, 'RECENCY')
    spend = col(header, rows, 'MNTTOTAL')
    complain = col(header, rows, 'COMPLAIN-')
    web = col(header, rows, 'NUMWEBPURCHASES+')
    cat = col(header, rows, 'NUMCATALOGPURCHASES+')
    store = col(header, rows, 'NUMSTOREPURCHASES+')

    buys = [w+c+s for w, c, s in zip(web, cat, store)]

    days_n = norm(days)
    rec_n = norm(recency)
    buys_n = norm(buys) 

    scores = [(d + (1 -r))/2 * 0.5 + b * 0.5 for d, r, b in zip(days_n, rec_n, buys_n)]

    happy = [(s, b, sp) for s, b, sp, c in zip(scores, buys, spend, complain) if c == 0]

    happy.sort(key=lambda x: x[0], reverse=True)

    k = max(20, int(len(happy) * 0.05))
    
    top = happy[:k]

    b_x, sp_x = mean(x[1] for x in top)/mean(x[1] for x in happy), mean(x[2] for x in top)/mean(x[2] for x in happy)

    print(f"Top {k} customers spend {sp_x:.2f} times more and buy {b_x:.2f} times more than the average happy customer.")
    print(f"best = never complained (COMPLAIN-=0), loyal (high CUSTOMER_DAYS+, low RECENCY), buys often (web + catalog + store); spending = MNTTOTAL, excludes gold")

def customer_types(header, rows):
    spend = col(header, rows, 'MNTTOTAL')
    kid = col(header, rows, 'KIDHOME')
    teen = col(header, rows, 'TEENHOME')
    income = col(header, rows, 'INCOME')
    resp = col(header, rows, 'RESPONSE+')
    wine = col(header, rows, 'MNTWINES')

    med_spend = median(spend)

    # key = (spending level, family)
    groups = {}
    for i in range(len(rows)):
        level = 'high' if spend[i] > med_spend else 'low'
        family = 'kids' if kid[i] + teen[i] > 0 else 'no kids'
        groups.setdefault((level, family), []).append(i)

    NAMES = {
        ('high', 'no kids'): ('Affluent empty-nesters', 'call first; lead with wine offers'),
        ('high', 'kids'): ('Busy family spenders', 'mail family bundles, phone rarely'),
        ('low', 'kids'): ('Budget families', 'coupons and discounts only'),
        ('low', 'no kids'): ('Light shoppers', 'lowest priority; skip calls'),
    }

    print(f"\nYour customers fall into {len(groups)} types:")
    for key, idx in sorted(groups.items(), key=lambda g: -mean(resp[i] for i in g[1])):
        name, tip = NAMES[key]
        print(f"- {name}: {len(idx)} customers, avg income ${mean(income[i] for i in idx):,.0f}, "
              f"avg spend ${mean(spend[i] for i in idx):,.0f} (wine ${mean(wine[i] for i in idx):,.0f}), "
              f"responded to last campaign {mean(resp[i] for i in idx):.0%} -> {tip}")
    print(f"types = spending (MNTTOTAL above/below median {med_spend:g}) x kids at home (KIDHOME + TEENHOME > 0)")


best_customers(header, rows)
customer_types(header, rows)

