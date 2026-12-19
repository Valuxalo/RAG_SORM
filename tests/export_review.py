import csv
import json

res = json.load(open("eval_results.json", encoding="utf-8"))
with open("review.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f, delimiter=";")
    w.writerow(
        [
            "id",
            "question",
            "gold_answer",
            "model_answer",
            "chunk1",
            "chunk2",
            "chunk3",
            "chunk4",
            "chunk5",
            "correct",
            "grounded",
            "relevant_rank",
        ]
    )
    for r in res:
        chunks = [f"[{c['rank']}] п.{c['points']} {c['section']}: {c['text']}" for c in r.get("top_chunks", [])]
        chunks += [""] * (5 - len(chunks))
        w.writerow(
            [r["id"], r["question"], r.get("gold_answer", ""), (r.get("answer") or "").replace("\n", " "), *chunks, "", "", ""]
        )
