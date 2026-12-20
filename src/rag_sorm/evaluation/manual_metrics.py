import csv
import statistics

rows = list(csv.DictReader(open("evaluation/review.csv", encoding="utf-8-sig"), delimiter=";"))


def num(x):
    x = (x or "").replace(",", ".").strip()
    return float(x) if x else None


correct = [num(r["correct"]) for r in rows if num(r["correct"]) is not None]
grounded = [num(r["grounded"]) for r in rows if num(r["grounded"]) is not None]
ranks = [num(r["relevant_rank"]) for r in rows if r["correct"] != ""]

print(f"Accuracy:      {statistics.mean(correct):.2f}  (n={len(correct)})")
print(f"Groundedness:  {statistics.mean(grounded):.2f}")
for k in (1, 3, 5):
    print(f"Hit@{k}: {sum(1 for x in ranks if x and x <= k) / len(ranks):.2f}")
print(f"MRR:           {statistics.mean(1 / x if x else 0 for x in ranks):.3f}")
