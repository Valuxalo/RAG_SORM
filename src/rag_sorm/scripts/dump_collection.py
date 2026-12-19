import argparse
import json

from qdrant_client import QdrantClient

from rag_sorm.config import settings


def iter_points(client: QdrantClient, collection: str, batch: int = 100):
    """Постранично отдаёт все точки коллекции."""
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=collection,
            limit=batch,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        yield from points
        if offset is None:
            break


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--order", type=int, help="только чанки этого приказа")
    parser.add_argument("--point", help="только чанки, содержащие этот пункт, например 29")
    parser.add_argument("--json", help="сохранить всё в JSON-файл")
    parser.add_argument("--short", action="store_true", help="обрезать текст до 200 символов")
    args = parser.parse_args()

    client = QdrantClient(path=settings.qdrant_path)

    rows = []
    for p in iter_points(client, settings.collection_name):
        payload = dict(p.payload or {})
        text = payload.pop("text", "")
        meta = payload

        if args.order is not None and meta.get("order_number") != args.order:
            continue
        if args.point is not None and args.point not in map(str, meta.get("points", [])):
            continue

        rows.append({"id": p.id, "text": text, "meta": meta})

    for i, r in enumerate(rows, 1):
        text = r["text"]
        if args.short and len(text) > 200:
            text = text[:200] + "..."
        print(f"{'=' * 80}")
        print(f"#{i}  id={r['id']}  длина={len(r['text'])}")
        print(f"META: {json.dumps(r['meta'], ensure_ascii=False)}")
        print("-" * 80)
        print(text)

    print(f"\nВсего чанков: {len(rows)}")

    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=2, default=str)
        print(f"Сохранено в {args.json}")


if __name__ == "__main__":
    main()
