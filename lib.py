import csv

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