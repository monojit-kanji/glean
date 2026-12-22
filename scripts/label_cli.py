import csv, sys, os
path = sys.argv[1]
rows = list(csv.DictReader(open(path, newline="", encoding="utf-8")))
cols = list(rows[0].keys())
skip = {"label", "ambiguous", "note"}
def save():
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
    os.replace(tmp, path)
todo = [i for i, r in enumerate(rows) if not (r.get("label") or "").strip()]
print(f"{len(rows) - len(todo)}/{len(rows)} already labelled. Keys: 0 = correct, 1 = hallucination, a = add 'ambiguous', q = quit")
for n, i in enumerate(todo, 1):
    r = rows[i]
    print("\n" + "=" * 70 + f"\n[{n}/{len(todo)}]")
    for c in cols:
        if c not in skip:
            print(f"{c.upper()}: {r[c]}")
    while True:
        k = input("label (0/1, a = ambiguous, q = quit): ").strip().lower()
        if k == "q":
            save(); print("Saved. Run again to continue."); sys.exit()
        if k == "a":
            r["ambiguous"] = "y"; print("marked ambiguous; now type 0 or 1"); continue
        if k in ("0", "1"):
            r["label"] = k; save(); break
print("\nAll rows labelled. Now run the import command for this file.")
