import csv, sys, os
path, n = sys.argv[1], int(sys.argv[2])
rows = list(csv.DictReader(open(path, newline="", encoding="utf-8")))
cols = list(rows[0].keys())
if "final" not in cols:
    sys.exit("no 'final' column in this file")
def save():
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
    os.replace(tmp, path)
for i, r in enumerate(rows[:n], 1):
    print("\n" + "=" * 70 + f"\n[{i}/{n}]")
    for c in cols:
        if c != "final":
            print(f"{c.upper()}: {r[c]}")
    if (r.get("final") or "").strip():
        print(f"(already decided: {r['final']})"); continue
    while True:
        k = input("final label (0 = correct, 1 = hallucination, q = quit): ").strip().lower()
        if k == "q":
            save(); sys.exit("saved")
        if k in ("0", "1"):
            r["final"] = k; save(); break
print("\nDone: first", n, "rows adjudicated.")
