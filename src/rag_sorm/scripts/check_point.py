import re
from rag_sorm.ingestion.loaders import load_documents, load_pdf
from rag_sorm.ingestion.cleaner import clean_text, parse_points
from rag_sorm.ingestion.chunker import build_chunks
from rag_sorm.config import settings
from rag_sorm.vectorstore.client import get_qdrant_client
from qdrant_client.models import (
    FieldCondition,
    Filter,
    MatchValue,
)
from collections import Counter

filename = '86.pdf'
directory = settings.documents_dir / filename
documents = load_pdf(directory)


print("=== RAW (repr, чтобы видеть \\n и \\xa0) ===")
# print(documents)
# cleaned = clean_text(raw)
# print("\n=== CLEANED ===")
# print(cleaned[:3000])
cleaned = clean_text(documents)
# print(cleaned)
points = parse_points(cleaned)
print("\n=== POINTS ===")
print("всего пунктов:", len(points))
print("номера:", [p["point"] for p in points])

for i, p in enumerate(points):
    if p["section"] == "Приложение № 3" and p["point"] == "2":
        print(i, len(p["text"]), repr(p["text"][:150]))

# for p in points:
#     print(p["point"], p["section"], repr(p["text"]))
number = 86
doc_meta = {
            "title": f"Приказ № {number}",
            "order_number": int(number),
            "document_id": f"prikaz_{number}",
            "source": filename,
        }

chunks = build_chunks(points, doc_meta)

point_nums = [p["point"] for p in points]
chunk_nums = [n for c in chunks for n in c["meta"]["points"]]

print("пунктов:", len(point_nums), "в чанках:", len(chunk_nums))
print("потеряно:", sorted(set(point_nums) - set(chunk_nums)))
# print(chunks)

# for i, c in enumerate(chunks):
#     nums = re.findall(r"(?m)^(\d+(?:\.\d+)+)\.?\s", c["text"])
#     print(i, len(c["text"]), c["meta"]["section"], c["meta"]["part"], c["meta"]["parts_total"], nums)
print("="*80)
for i in range(len(chunks)):
    print(i, repr(chunks[i]["text"][:200]))

client = get_qdrant_client()
print("чанков в коде:", len(chunks))
print("точек в коллекции для этого приказа:",
     client.count(settings.collection_name, count_filter=Filter(must=[
          FieldCondition(key="document_id", match=MatchValue(value=f"prikaz_{number}"))
      ]), exact=True).count)

keys = [f"{c['meta']['document_id']}:{c['meta']['section']}:{c['meta']['points']}:{c['meta']['part']}" for c in chunks]
print(len(keys), len(set(keys)))

# cnt = Counter(keys)
# for k, v in cnt.items():
#     if v > 1:
#         print(v, k)