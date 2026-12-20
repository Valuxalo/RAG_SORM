import json
from pathlib import Path

from dotenv import load_dotenv

from rag_sorm.observability.langfuse import get_langfuse

load_dotenv()


DATASET_NAME = "sorm-rag-eval"

langfuse = get_langfuse()
questions = json.loads((Path(__file__).parent / "test_questions.json").read_text(encoding="utf-8"))

langfuse.create_dataset(
    name=DATASET_NAME,
    description="Тестовые вопросы по приказам СОРМ (86, 268, 573, 630, 645)",
)

for q in questions:
    langfuse.create_dataset_item(
        id=f"q-{q['id']}",  # повторный запуск обновит, а не продублирует
        dataset_name=DATASET_NAME,
        input={"question": q["question"]},
        expected_output={"answer": q["answer"]},
        metadata={
            "order": q["order"],
            "section": q["section"],
            "points": q["points"],
            "keywords": q.get("keywords", []),
            "type": "negative" if not q["points"] else "positive",
            "has_order_in_question": q["order"] is not None,
        },
    )

langfuse.flush()
print(f"Загружено вопросов: {len(questions)}")
