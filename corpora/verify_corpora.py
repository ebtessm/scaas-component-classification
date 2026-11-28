"""Check the corpus files against MANIFEST.csv."""
import csv, hashlib, os, sys

base = os.path.dirname(os.path.abspath(__file__))
rows = list(csv.DictReader(open(os.path.join(base, "MANIFEST.csv"))))
bad = []
for r in rows:
    p = os.path.join(base, r["corpus"], r["path"])
    if not os.path.exists(p):
        bad.append((r["path"], "missing"))
        continue
    h = hashlib.sha256(open(p, "rb").read()).hexdigest()
    if h != r["sha256"]:
        bad.append((r["path"], "hash mismatch"))
print(f"{len(rows)} files in the manifest, {len(bad)} problems")
for p, why in bad[:20]:
    print(f"  {why}: {p}")
sys.exit(1 if bad else 0)
