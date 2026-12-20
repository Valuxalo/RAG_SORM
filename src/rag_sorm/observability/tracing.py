def serialize_chunks(chunks: list[dict]) -> list[dict]:
    result = []

    for chunk in chunks:
        meta = chunk.get("meta") or {}

        result.append(
            {
                "chunk_id": chunk.get("chunk_id") or meta.get("chunk_index"),
                "text": chunk.get("text"),
                "title": meta.get("title"),
                "document_id": meta.get("document_id"),
                "section": meta.get("section"),
                "points": meta.get("points"),
                "part": meta.get("part"),
                "parts_total": meta.get("parts_total"),
                "score": chunk.get("score"),
                "rerank_score": _to_float(chunk.get("rerank_score")),
            }
        )

    return result


def _to_float(x):
    return float(x) if x is not None else None
