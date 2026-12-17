import csv

groups = {
    "outdoor":   [1, 2, 3, 4, 5, 6, 10, 11, 13, 21],
    "indoor":    [12, 17, 23, 26, 27],
    "text":      [7, 8, 18, 22, 24, 25],
    "low_light": [9, 14, 15, 16, 19, 20],
}

#flipping it to match the csv number then typeee
types = {n: t for t, nums in groups.items() for n in nums}

with open("labels.csv", newline="") as f:
    rows = list(csv.reader(f))

for r in rows[1:]:
    n = int(r[0][4:6])
    r[4] = types[n]

with open("labels.csv", "w", newline="") as f:
    csv.writer(f).writerows(rows)

print("Filled", len(rows) - 1, "rows")