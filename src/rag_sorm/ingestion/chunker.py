import re

# def split_long_point(point, max_chars):
#     lines = point["text"].split("\n")
#     first, rest = lines[0], lines[1:]

#     # вводная фраза: только если она короткая
#     intro = first if len(first) <= 300 else ""
#     if not intro:
#         rest = lines  # первая строка тоже участвует в нарезке

#     parts, cur, size = [], [], len(intro)
#     for ln in rest:
#         if cur and size + len(ln) + 1 > max_chars:
#             parts.append("\n".join(([intro] if intro else []) + cur))
#             cur, size = [], len(intro)
#         cur.append(ln)
#         size += len(ln) + 1
#     if cur:
#         parts.append("\n".join(([intro] if intro else []) + cur))
#     return parts or [point["text"]]

SUBPOINT_SPLIT = re.compile(r"(?m)^(?=\d+(?:\.\d+)+\.?\s)")  # граница перед 2.2.15.
SENTENCE_SPLIT = re.compile(r"(?<=[.;:!?])\s+")
HEADING = re.compile(r"^\d+(?:\.\d+)+\.?\s[^\n]{0,120}\.$")
TITLE = re.compile(r"^\d+(?:\.\d+)+\.?\s[^.\n]{0,150}\.")


def with_title(block, parts):
    m = TITLE.match(block)
    if not m or len(parts) < 2:
        return parts
    title = m.group(0)
    return [parts[0]] + [f"{title} (продолжение)\n{p}" for p in parts[1:]]


def _hard_split(text: str, max_chars: int) -> list[str]:
    """Режет по предложениям, а при их нехватке по длине."""
    out, cur = [], ""
    for s in SENTENCE_SPLIT.split(text):
        while len(s) > max_chars:  # одно «предложение» слишком длинное
            if cur:
                out.append(cur)
                cur = ""
            out.append(s[:max_chars])
            s = s[max_chars:]
        if cur and len(cur) + len(s) + 1 > max_chars:
            out.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        out.append(cur)
    return out


def split_long_point(point, max_chars):
    text = point["text"]
    lines = text.split("\n")
    intro = lines[0] if len(lines[0]) <= 300 else ""
    body = "\n".join(lines[1:]) if intro else text

    # 1) по подпунктам
    blocks = [b for b in SUBPOINT_SPLIT.split(body) if b.strip()]

    # 1.1) короткий заголовок прикрепляем к СЛЕДУЮЩЕМУ блоку
    merged, carry = [], ""
    for b in blocks:
        if HEADING.match(b.strip()):
            carry = b.strip() + "\n"
            continue
        merged.append(carry + b)
        carry = ""
    if carry:
        merged.append(carry.strip())
    blocks = merged

    # 2) каждый блок длиннее лимита дорезаем по предложениям
    limit = max_chars - len(intro) - 1
    pieces = []
    for b in blocks:
        if len(b) <= limit:
            pieces.append(b)
            continue

        m = TITLE.match(b)
        reserve = (len(m.group(0)) + 20) if m else 0  # место под заголовок продолжения
        parts_b = _hard_split(b, limit - reserve)
        pieces.extend(with_title(b, parts_b))

    # 3) склеиваем мелкие куски до лимита
    parts, cur = [], ""
    for p in pieces:
        if cur and len(cur) + len(p) + 1 > limit:
            parts.append(cur)
            cur = p
        else:
            cur = f"{cur}\n{p}".strip()
    if cur:
        parts.append(cur)

    return [f"{intro}\n{p}".strip() if intro else p for p in parts] or [text]


def build_chunks(points, doc_meta, max_chars=1500):
    chunks = []
    buf, buf_len = [], 0

    def flush():
        nonlocal buf, buf_len
        if not buf:
            return
        nums = [p["point"] for p in buf]
        chunks.append(
            {
                "text": "\n\n".join(p["text"] for p in buf),
                "meta": {
                    **doc_meta,
                    "section": buf[0]["section"],
                    "points": nums,
                    "part": 1,
                    "parts_total": 1,
                },
            }
        )
        buf, buf_len = [], 0

    for p in points:
        # смена раздела (приложения) закрывает буфер
        if buf and buf[0]["section"] != p["section"]:
            flush()

        # длинный пункт: отдельные чанки
        if len(p["text"]) > max_chars:
            flush()
            parts = split_long_point(p, max_chars)
            for i, part in enumerate(parts, 1):
                chunks.append(
                    {
                        "text": part,
                        "meta": {
                            **doc_meta,
                            "section": p["section"],
                            "points": [p["point"]],
                            "part": i,
                            "parts_total": len(parts),
                        },
                    }
                )
            continue

        # обычный пункт: в буфер, если помещается
        add = len(p["text"]) + (2 if buf else 0)
        if buf and buf_len + add > max_chars:
            flush()
            add = len(p["text"])
        buf.append(p)
        buf_len += add

    flush()
    return chunks
