import csv
import math
import random
from collections import Counter
from itertools import combinations
from statistics import pstdev


def read_csv(path): 
    with open(path, 'r') as f:
        reader = csv.reader(f)
        header = next(reader)
        num_cols = [i for i, name in enumerate(header) if name[:1].isupper()]
        rows = []
        for row in reader: 
            for i in num_cols: 
                if row[i] != '?': 
                    row[i] = float(row[i])
                else: 
                    row[i] = None
            rows.append(row)
    return (header, rows)

def col(header, rows, name): 
    i = header.index(name)
    return [row[i] for row in rows]

def norm(values): 
    present = [v for v in values if v is not None]
    if len(present) == 0: 
        return [None] * len(values)
    lo, hi = min(present), max(present)
    if hi != lo: 
        return [v if v is None else (v - lo)/(hi-lo) for v in values]
    else:
        return [v if v is None else 0 for v in values]

def mean(xs): 
    present = [x for x in xs if x is not None]
    return sum(present) / len(present) if present else 0

def vectors(header, rows, names): 
    cols = [norm(col(header, rows, name)) for name in names]
    return [list(v) for v in zip(*cols)]

def dist(a, b): 
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))

def split(n, fac=0.8, seed=1): 
    idx = list(range(n))
    random.Random(seed).shuffle(idx)
    cut = int(n * fac)
    return (idx[:cut], idx[cut:])

def neighbors(X, i, pool, k=5): 
    return sorted(pool, key=lambda j: dist(X[i], X[j]))[:k]


def cliffs(xs, ys): 
    gt = 0
    lt = 0
    for x in xs: 
        for y in ys: 
            if x > y: 
                gt += 1
            elif x < y: 
                lt += 1
    return (gt - lt) / (len(xs) * len(ys))

def effect(d): 
    d = abs(d)
    if d < 0.147: 
        return 'negligible'
    elif d < 0.33: 
        return 'small'
    elif d < 0.474: 
        return 'medium'
    else: 
        return 'large'

def perm_test(xs, ys, reps=1000, seed=1): 
    obs = abs(mean(xs) - mean(ys))
    pool = xs + ys
    n = len(xs)
    rng = random.Random(seed)
    hits = 0
    for _ in range(reps): 
        rng.shuffle(pool)
        if abs(mean(pool[:n]) - mean(pool[n:])) >= obs: 
            hits += 1
    return hits / reps

def percentile(xs, p): 
    s = sorted(xs)
    return s[int(p * len(s))]

def signup_cols(header): 
    names = ['INCOME', 'KIDHOME', 'TEENHOME', 'AGE']
    return names + [n for n in header if n.startswith('MARITAL_') or n.startswith('EDUCATION_')]

def steady(checks, eps=0.05, patience=3): 
    calm = 0
    for at, changed in checks: 
        if changed <= eps: 
            calm += 1
            if calm >= patience: 
                return at
        else: 
            calm = 0
    return None

def purchases(header, rows): 
    web = col(header, rows, 'NUMWEBPURCHASES+')
    catalog = col(header, rows, 'NUMCATALOGPURCHASES+')
    store = col(header, rows, 'NUMSTOREPURCHASES+')
    return [w + c + s for w, c, s in zip(web, catalog, store)]

def contrast(header, rows, a, b, names): 
    res = []
    for name in names: 
        values = col(header, rows, name)
        xa = [values[i] for i in a]
        xb = [values[i] for i in b]
        res.append((name, mean(xa), mean(xb), cliffs(xa, xb)))
    return sorted(res, key=lambda r: abs(r[3]), reverse=True)

def reasons(header, rows, i, res, top=8): 
    out = []
    for name, ma, mb, d in res[:top]: 
        x = rows[i][header.index(name)]
        out.append((name, x, ma, mb, 'a' if abs(x - ma) < abs(x - mb) else 'b'))
    return out

def shortlist(X, y, pool, budget, size, seed=1, smart=True, start=20, batch=10, k=5): 
    r = random.Random(seed)
    rest = list(pool)
    r.shuffle(rest)
    known = rest[:start]
    rest = rest[start:]
    while len(known) < budget: 
        if smart: 
            rest.sort(key=lambda i: -mean(y[j] for j in neighbors(X, i, known, k)))
        else: 
            r.shuffle(rest)
        known = known + rest[:batch]
        rest = rest[batch:]
    sure = [j for j in known if y[j] == 1]
    rest.sort(key=lambda i: -mean(y[j] for j in neighbors(X, i, known, k)))
    return ((sure + rest)[:size], known)

def twin_gaps(X, names, i, targets, top=3): 
    j = neighbors(X, i, targets, 1)[0]
    gaps = []
    for k in range(len(names)): 
        gaps.append((names[k], abs(X[i][k] - X[j][k])))
    gaps.sort(key=lambda g: (g[1], g[0]), reverse=True)
    return (j, gaps[:top])

def dup_groups(rows, ignore=()):
    seen = {}
    for i in range(len(rows)):
        key = tuple(v for k, v in enumerate(rows[i]) if k not in ignore)
        seen.setdefault(key, []).append(i)
    return [g for g in seen.values() if len(g) > 1]

def surprise(X, ys, i, k=10): 
    pool = [j for j in range(len(X)) if j != i]
    nb = neighbors(X, i, pool, k)
    near = [ys[j] for j in nb]
    m = mean(near)
    s = pstdev(near)
    return (m, (ys[i] - m) / (s + 1))

def compare(xs, ys): 
    delta = cliffs(xs, ys)
    p = perm_test(xs, ys)
    wins = 0
    for a, b in zip(xs, ys): 
        if a > b: 
            wins += 1
    return (delta, effect(delta), p, wins)


def is_sym(col_name):
    return not col_name[0].isupper()


# dict of (key1,value1),(key2,value2) -> [row_idx1,row_idx2,...]
def make_group(header, rows, col_names, feature_size):
    if feature_size < 1 or feature_size > len(col_names):
        raise ValueError(
            "feature_size must be between 1 and the number of col_names")
    groups = dict()
    all_data = [col(header, rows, col_name) for col_name in col_names]
    for i in combinations(col_names, feature_size):
        for d in range(len(rows)):
            key = '__'.join(
                f"{col_name}_{all_data[col_names.index(col_name)][d]}" for col_name in i)
            groups.setdefault(key, []).append(d)
    return groups

def telco_sym_cols(header):
    return  [c for c in header if is_sym(
        c) and c != 'churn' and c != 'customerID' and c != 'tenure']

def telco_service_cols():
    return ['phoneService','multipleLines','internetService','onlineSecurity','onlineBackup','deviceProtection','techSupport','streamingTV','streamingMovies']

def compare_shares(header, rows, a, b, target_cols):
    res = []
    for tc in target_cols:
        values = col(header, rows, tc)
        a_cnt = Counter(values[i] for i in a)
        b_cnt = Counter(values[i] for i in b)
        for v in list(set(a_cnt.keys()) | set(b_cnt.keys())):
            res.append((tc, v, a_cnt.get(v, 0) / len(a), b_cnt.get(v, 0) / len(b)))
    res.sort(key=lambda x: x[2] - x[3], reverse=True) 
    return res

def mean_where(ys, group, cond):
    return mean([ys[i] for i in group if cond(i)])

NASA_COLS_SUBSET = ["pmat", "rely", "data", "cplx", "time", "stor", "pvol", "acap", "pcap", "apex", "plex", "ltex", "tool", "sced"]
NASA_LEVEL = {"vl": 1, "l": 2, "n": 3, "h": 4, "vh": 5, "xh": 6}

def nasa_vectors(header, rows, names=NASA_COLS_SUBSET):
    cols = [norm([NASA_LEVEL[x.strip()] for x in col(header, rows, n)]) for n in names]
    return [list(v) for v in zip(*cols)]
