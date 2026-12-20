import json
from pathlib import Path

from dotenv import load_dotenv
from langfuse import Evaluation

from rag_sorm.observability.langfuse import get_langfuse

load_dotenv()


DATASET = "sorm-rag-eval"
RUN_NAME = "filter+reranker-20-candidates"

RESULTS = Path("src/rag_sorm/evaluation/eval_results.json")
results = {r["id"]: r for r in json.loads(RESULTS.read_text(encoding="utf-8"))}
langfuse = get_langfuse()
dataset = langfuse.get_dataset(DATASET)


def task(*, item, **kwargs):
    qid = int(item.id.removeprefix("q-"))
    r = results.get(qid, {})
    return {
        "rank_before_rerank": r.get("rank_before"),
        "rank_after_rerank": r.get("rank_after"),
        "answer": r.get("answer"),
    }


def retrieval_scores(*, input, output, expected_output=None, metadata=None, **kwargs):
    if (
        output.get("rank_after_rerank") is None
        and output.get("rank_before_rerank") is None
        and (metadata or {}).get("type") == "negative"
    ):
        return []  # у негативных вопросов ранга нет
    rank = output.get("rank_after_rerank")
    evals = [Evaluation(name=f"hit@{k}", value=1.0 if rank and rank <= k else 0.0) for k in (1, 3, 5)]
    evals.append(Evaluation(name="reciprocal_rank", value=1.0 / rank if rank else 0.0))
    return evals


result = dataset.run_experiment(
    name=RUN_NAME,
    description="Поиск с фильтром по приказу, Top-20 + reranker",
    task=task,
    evaluators=[retrieval_scores],
)
langfuse.flush()
print(result.format() if hasattr(result, "format") else "Готово")
