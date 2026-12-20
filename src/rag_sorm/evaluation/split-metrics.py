"""
Метрики отдельно для вопросов С номером приказа и БЕЗ него.

Источники:
  eval_results.json    автоматический прогон (с фильтром по приказу из эталона)
  eval_nofilter.json   (необязательно) прогон с --no-filter: честные цифры для вопросов без номера
  review.csv           ручная разметка: correct, grounded, relevant_ranks/relevant_total
                       (или старая колонка relevant_rank)

Запуск:
  uv run python tests/split_metrics.py
  uv run python tests/split_metrics.py --nofilter tests/eval_nofilter.json
"""

import argparse
import csv
import json
import re
import statistics
from pathlib import Path

HERE = Path(__file__).parent
KS = (1, 3, 5)


# ---------- вспомогательные функции ----------


def has_order(question: str) -> bool:
    """Есть ли в тексте вопроса номер приказа."""
    return bool(
        re.search(r"приказ\w*\s*(?:№|N)?\s*(\d+)", question, re.I)
        or re.search(r"(\d+)\s*-?\s*(?:м|го|й)?\s*приказ", question, re.I)
    )


def num(x):
    x = (x or "").replace(",", ".").strip()
    return float(x) if x else None


def parse_ranks(s):
    return sorted(int(x) for x in re.split(r"[,\s/;]+", (s or "").strip()) if x.isdigit())


def mean(values):
    values = list(values)
    return statistics.mean(values) if values else float("nan")


def hit(ranks, k):
    return mean(1 if r and r <= k else 0 for r in ranks)


def mrr(ranks):
    return mean(1 / r if r else 0 for r in ranks)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ---------- автоматические метрики ----------


def auto_block(results, nofilter, flag):
    items = [r for r in results if "rank_after" in r and has_order(r["question"]) == flag]
    note = ""
    if not flag:
        if nofilter:
            nf = {r["id"]: r for r in nofilter}
            items = [nf[r["id"]] for r in items if r["id"] in nf and "rank_after" in nf[r["id"]]]
            note = "(прогон без фильтра)"
        else:
            note = "(ВНИМАНИЕ: поиск шёл С фильтром из эталона, цифры завышены; запусти --no-filter)"
    if not items:
        print("  поиск (авто): вопросов нет")
        return
    before = [r["rank_before"] for r in items]
    after = [r["rank_after"] for r in items]
    print(f"  поиск (авто), n={len(items)} {note}")
    for name, ranks in (("до reranker   ", before), ("после reranker", after)):
        cols = "  ".join(f"Hit@{k} {hit(ranks, k):.2f}" for k in KS)
        print(f"    {name}: {cols}  MRR {mrr(ranks):.3f}")


# ---------- ручные метрики ----------


def manual_block(rows, positive_ids, flag):
    grp = [r for r in rows if has_order(r["question"]) == flag]
    if not grp:
        print("  ответ (вручную): вопросов нет")
        return

    corr = [num(r["correct"]) for r in grp if num(r["correct"]) is not None]
    grd = [num(r["grounded"]) for r in grp if num(r["grounded"]) is not None]
    print(f"  ответ (вручную), n={len(corr)}")
    print(f"    Accuracy {mean(corr):.2f}   Groundedness {mean(grd):.2f}")

    # поиск вручную: только вопросы с ответом в базе
    new_format = "relevant_total" in grp[0]
    search = []
    for r in grp:
        if int(r["id"]) not in positive_ids:
            continue
        if new_format:
            total = num(r.get("relevant_total"))
            if not total:
                continue
            ranks = parse_ranks(r.get("relevant_ranks"))
            search.append((ranks, max(int(total), len(ranks))))
        else:
            rk = num(r.get("relevant_rank"))
            search.append(([int(rk)] if rk else [], 1))

    if search:
        print(f"  поиск (вручную), n={len(search)}")
        first = [ranks[0] if ranks else None for ranks, _ in search]
        for k in KS:
            line = f"    Hit@{k} {hit(first, k):.2f}"
            if new_format:
                rec = mean(sum(1 for x in ranks if x <= k) / total for ranks, total in search)
                line += f"   Recall@{k} {rec:.2f}"
            print(line)
        print(f"    MRR {mrr(first):.3f}")


# ---------- main ----------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="src/rag_sorm/evaluation/eval_result_filter.json")
    ap.add_argument(
        "--nofilter", default="src/rag_sorm/evaluation/eval_nofilter.json", help="eval_results.json из прогона с --no-filter"
    )
    ap.add_argument("--review", default="src/rag_sorm/evaluation/review.csv")
    args = ap.parse_args()

    results = load_json(args.results)
    nofilter = load_json(args.nofilter) if args.nofilter else None
    positive_ids = {r["id"] for r in results if "rank_after" in r}

    with open(args.review, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f, delimiter=";"))

    for title, flag in (("С НОМЕРОМ ПРИКАЗА В ВОПРОСЕ", True), ("БЕЗ НОМЕРА ПРИКАЗА В ВОПРОСЕ", False)):
        total_q = sum(1 for r in rows if has_order(r["question"]) == flag)
        print(f"\n=== {title} (вопросов: {total_q}) ===")
        auto_block(results, nofilter, flag)
        manual_block(rows, positive_ids, flag)


if __name__ == "__main__":
    main()
