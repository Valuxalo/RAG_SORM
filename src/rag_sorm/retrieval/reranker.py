import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from rag_sorm.config import settings


class Reranker:

    def __init__(self):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            settings.reranker_model
        )

        self.model = AutoModelForSequenceClassification.from_pretrained(
            settings.reranker_model
        ).to(self.device)

        self.model.eval()

    def rerank(
        self,
        query: str,
        chunks: list[dict],
        top_k: int=5,
        batch_size: int = 8,
    ) -> list[dict]:

        if not chunks:
            return []

        pairs = [
            (query, chunk["text"])
            for chunk in chunks
        ]

        scores = []

        for i in range(0, len(pairs), batch_size):
            batch = pairs[i:i + batch_size]

            inputs = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(self.device)

            with torch.inference_mode():
                outputs = self.model(**inputs)
                batch_scores = torch.sigmoid(
                    outputs.logits.view(-1)
                )

            scores.extend(batch_scores.cpu().tolist())

        ranked_chunks = []

        for chunk, score in zip(chunks, scores, strict=True):
            ranked_chunk = chunk.copy()
            ranked_chunk["rerank_score"] = float(score)
            ranked_chunks.append(ranked_chunk)

        ranked_chunks.sort(
            key=lambda x: x["rerank_score"],
            reverse=True,
        )

        return ranked_chunks[:top_k]