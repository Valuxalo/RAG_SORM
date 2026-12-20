# eval_retrieval.py
"""
Оценка поиска: Recall@k, Hit@k, MRR до и после reranker.
Запуск:
    python eval_retrieval.py                       # с фильтром по приказу из эталона
    python eval_retrieval.py --no-filter           # поиск по всей коллекции
    python eval_retrieval.py --answers             # дополнительно сгенерировать ответы
Останови pipeline.py перед запуском: локальный Qdrant блокирует папку.
"""

import argparse
import json
import re
import statistics

from rag_sorm.config import settings
from rag_sorm.generation.yandex import ask_yandexgpt
from rag_sorm.retrieval.reranker import Reranker
from rag_sorm.retrieval.search import search_chunks

KS = (1, 3, 5, 10)
REFUSAL = "ответ не найден"


def extract_order_number(question: str):
    m = re.search(r"приказ\w*\s*(?:№|N)?\s*(\d+)", question, re.I) or re.search(
        r"(\d+)\s*-?\s*(?:м|го|й)?\s*приказ", question, re.I
    )
    return int(m.group(1)) if m else None


def norm(p: str) -> str:
    return p.strip().rstrip(".")


def point_in_text(p: str, text: str) -> bool:
    """Строгая проверка: номер подпункта присутствует в тексте чанка."""
    p = norm(p)
    if "." not in p:  # пункт верхнего уровня: только в начале строки
        return bool(re.search(rf"(?m)^\s*{re.escape(p)}\.\s", text))
    return bool(re.search(rf"(?<![\d.]){re.escape(p)}(?:\s?\.)?(?!\d)(?=\s|$)", text))


def section_ok(chunk, section) -> bool:
    if not section:
        return True
    return (chunk["meta"].get("section") or "").strip() == section.strip()


def covered_points(chunk, q, loose: bool) -> set[str]:
    """Какие эталонные пункты покрывает этот чанк."""
    m = chunk["meta"]
    if m.get("order_number") != q["order"] or not section_ok(chunk, q["section"]):
        return set()
    out = set()
    for p in q["points"]:
        p = norm(p)
        if point_in_text(p, chunk["text"]):
            out.add(p)
        elif loose and p.split(".")[0] in {norm(x) for x in m.get("points", [])}:
            out.add(p)  # нестрого: совпал пункт верхнего уровня
    return out


def metrics_for(ranked, q, loose):
    """Возвращает (first_rank | None, {k: покрытие эталонных пунктов})."""
    expected = {norm(p) for p in q["points"]}
    first, seen, cov = None, set(), {}
    per_rank = []
    for i, c in enumerate(ranked, 1):
        got = covered_points(c, q, loose)
        if got and first is None:
            first = i
        seen |= got
        per_rank.append(set(seen))
    for k in KS:
        s = per_rank[min(k, len(per_rank)) - 1] if per_rank else set()
        cov[k] = len(s & expected) / len(expected)
    return first, cov


def metrics_by_keywords(ranked, q, min_share=0.5):
    kws = {k for k in q["keywords"]}
    first, seen, per_rank = None, set(), []
    for i, c in enumerate(ranked, 1):
        if c["meta"].get("order_number") != q["order"]:
            per_rank.append(set(seen))
            continue
        got = keywords_found(c, q)
        if first is None and len(got) / len(kws) >= min_share:
            first = i
        seen |= got
        per_rank.append(set(seen))
    cov = {}
    for k in KS:
        s = per_rank[min(k, len(per_rank)) - 1] if per_rank else set()
        cov[k] = len(s) / len(kws)
    return first, cov


def summarize(name, rows):
    pos = [r for r in rows if r["first"] is not None or r["expected"]]
    n = len(pos)
    print(f"\n{name}  (вопросов с эталоном: {n})")
    for k in KS:
        hit = sum(1 for r in pos if r["first"] and r["first"] <= k) / n
        rec = statistics.mean(r["cov"][k] for r in pos)
        print(f"  Hit@{k:<2} {hit:.2f}   Recall@{k:<2} {rec:.2f}")
    mrr = statistics.mean(1 / r["first"] if r["first"] else 0 for r in pos)
    print(f"  MRR   {mrr:.3f}")


def _n(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower().replace("ё", "е"))


def keywords_found(chunk, q) -> set[str]:
    kws = q.get("keywords") or []
    text = _n(chunk["text"])
    return {k for k in kws if _n(k) in text}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="tests/test_questions.json")
    ap.add_argument("--no-filter", action="store_true")
    ap.add_argument("--ids", help="id вопросов через запятую")
    ap.add_argument("--match", choices=["points", "content", "either"], default="points")
    ap.add_argument("--loose", action="store_true", help="засчитывать совпадение по пункту верхнего уровня")
    ap.add_argument("--answers", action="store_true", help="генерировать ответы")
    ap.add_argument("--out", default="tests/eval_results.json")
    args = ap.parse_args()

    def evaluate(ranked, q):
        if args.match == "points":
            return metrics_for(ranked, q, args.loose)
        if args.match == "content":
            return metrics_by_keywords(ranked, q)
        f1, c1 = metrics_for(ranked, q, args.loose)
        f2, c2 = metrics_by_keywords(ranked, q)
        first = min([x for x in (f1, f2) if x], default=None)
        return first, {k: max(c1[k], c2[k]) for k in KS}

    with open(args.file, encoding="utf-8") as f:
        questions = json.load(f)

    if args.ids:
        wanted = set(args.ids.split(","))
        questions = [q for q in questions if str(q["id"]) in wanted]

    reranker = Reranker()
    before, after, negatives, details = [], [], [], []

    for q in questions:
        is_neg = not q["points"]
        order = q.get("order")
        doc_id = None if args.no_filter or not order else f"prikaz_{order}"

        chunks = search_chunks(question=q["question"], top_k=settings.retrieval_top_k, document_id=doc_id)
        ranked = reranker.rerank(query=q["question"], chunks=chunks, top_k=len(chunks)) if chunks else []

        rec = {
            "id": q["id"],
            "question": q["question"],
            "extractor_ok": (extract_order_number(q["question"]) == order),
            "top_rerank_score": ranked[0]["rerank_score"] if ranked else None,
        }
        rec["top_chunks"] = [
            {
                "rank": i,
                "document_id": c["meta"].get("document_id"),
                "section": c["meta"].get("section"),
                "points": c["meta"].get("points"),
                "part": c["meta"].get("part"),
                "rerank_score": c.get("rerank_score"),
                "text": c["text"],
            }
            for i, c in enumerate(ranked[:5], 1)
        ]
        if is_neg:
            negatives.append(rec)
        else:
            f1, c1 = evaluate(chunks, q)
            f2, c2 = evaluate(ranked, q)
            before.append({"expected": True, "first": f1, "cov": c1})
            after.append({"expected": True, "first": f2, "cov": c2})
            rec.update(rank_before=f1, rank_after=f2)
            print(
                f"[{q['id']:>2}] до: {f1 or '-':>3}  после: {f2 or '-':>3}  "
                f"extractor={'ok' if rec['extractor_ok'] else 'FAIL'}  {q['question'][:60]}"
            )

        if args.answers:
            ans = ask_yandexgpt(q["question"], ranked[: settings.reranker_top_k])
            rec["answer"] = ans
            rec["gold_answer"] = q["answer"]
            if is_neg:
                rec["refused"] = bool(ans) and REFUSAL in ans.lower()

        details.append(rec)

    summarize("ПОИСК (до reranker)", before)
    summarize("ПОИСК (после reranker)", after)

    if negatives:
        print("\nНЕГАТИВНЫЕ ВОПРОСЫ (ответа в базе нет)")
        for r in negatives:
            line = f"  [{r['id']}] top rerank_score={r['top_rerank_score']}"
            if args.answers:
                line += f"  отказ={'да' if r.get('refused') else 'НЕТ (галлюцинация?)'}"
            print(line)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(details, f, ensure_ascii=False, indent=2, default=str)
    print(f"\nПодробности: {args.out}")


if __name__ == "__main__":
    main()
