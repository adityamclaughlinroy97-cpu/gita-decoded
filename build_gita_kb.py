import json
import os
import re
import sys
from collections import Counter
import requests

INDEX_HTML = "index.html"
OUT_NDJSON = "vectors.ndjson"

ACCOUNT_ID = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
API_TOKEN = os.environ.get("CLOUDFLARE_API_TOKEN", "").strip()

if (
    not ACCOUNT_ID
    or not API_TOKEN
    or any(p in ACCOUNT_ID.lower() for p in ("your-", "paste-"))
    or any(p in API_TOKEN.lower() for p in ("your-", "paste-"))
):
    sys.exit("Set real CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN values first.")

EMBED_URL = (
    f"https://api.cloudflare.com/client/v4/accounts/{ACCOUNT_ID}"
    "/ai/run/@cf/google/embeddinggemma-2"
)

BATCH_SIZE = 25
CHUNK_WORDS = 320
OVERLAP_WORDS = 45
MAX_META_BYTES = 9500

FOOTER_CUT_RE = re.compile(
    r"(?:\n\s*(?:Sanskrit Verse Again|Day\s+\d+\s+of\s+reading\s+the\b|Tomorrow\s*:))",
    re.IGNORECASE,
)
VERSE_REF_RE = re.compile(
    r"Bhagavad\s+Gita\s+\d+\.\d+(?:\s*[–\-]\s*\d+(?:\.\d+)?)?",
    re.IGNORECASE,
)
LESSON_RE = re.compile(
    r"(?:Lesson\s+for\s+today\s*:?\s*)(.*?)(?=\n\s*(?:One\s+sharp\s+line|Day\s+\d+\s+of\s+reading|$))",
    re.IGNORECASE | re.DOTALL,
)
EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF\uFE0F]+")
NOISE_LINE_RE = re.compile(
    r"^(?:Day\s+\d+\s*\|\s*Gita,\s*decoded|Let[’']s\s+step\s+in\.?|Stay\s+tuned\.?|"
    r"Sanskrit\s+Verse\s*\([^)]*\)|Verse\s*\([^)]*\)|Simple\s+translation\s*:?|Translation\s*\([^)]*\)\s*:?)\s*$",
    re.IGNORECASE,
)


def extract_js_array(html: str, var_name: str, strict: bool = False):
    m = re.search(rf"(?:const|let|var)\s+{re.escape(var_name)}\s*=\s*\[", html)
    if not m:
        return None
    start = m.end() - 1
    depth = 0
    in_str = False
    quote = ""
    escaped = False

    for i in range(start, len(html)):
        ch = html[i]
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote:
                in_str = False
            continue
        if ch in ('"', "'"):
            in_str = True
            quote = ch
        elif ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                raw = html[start : i + 1]
                try:
                    return json.loads(raw)
                except json.JSONDecodeError as exc:
                    if strict:
                        raise
                    print(f"Skipping {var_name} (not strict JSON: {exc})")
                    return None
    if strict:
        raise ValueError(f"Unclosed array for {var_name}")
    return None


def trim_bytes(text: str, max_bytes: int) -> str:
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    return raw[:max_bytes].decode("utf-8", errors="ignore").rstrip()


def strip_emoji(text: str) -> str:
    text = EMOJI_RE.sub("", text)
    return re.sub(r"[ \t]{2,}", " ", text).strip()


def resolve_verse_ref(art: dict) -> str:
    existing = (art.get("verseRef") or "").strip()
    found = VERSE_REF_RE.findall(art.get("body") or "")
    best_body = max(found, key=len).strip() if found else ""
    if best_body and len(best_body) > len(existing):
        return best_body
    return existing


def clean_body_and_lesson(body: str) -> tuple[str, str]:
    body = body or ""
    cut = FOOTER_CUT_RE.search(body)
    if cut:
        body = body[: cut.start()]

    lesson = ""
    lm = LESSON_RE.search(body)
    if lm:
        lesson = strip_emoji(re.sub(r"\s+", " ", lm.group(1)))

    lines = []
    seen_prev = None
    for line in body.splitlines():
        cleaned = strip_emoji(line).strip()
        if not cleaned or NOISE_LINE_RE.match(cleaned):
            continue
        if cleaned == seen_prev:
            continue
        seen_prev = cleaned
        lines.append(cleaned)

    return "\n".join(lines).strip(), lesson


def chunk_words(text: str, size: int = CHUNK_WORDS, overlap: int = OVERLAP_WORDS) -> list[str]:
    words = text.split()
    if not words:
        return []
    step = max(1, size - overlap)
    chunks = []
    for start in range(0, len(words), step):
        piece = " ".join(words[start : start + size]).strip()
        if len(piece.split()) >= 25 or not chunks:
            chunks.append(piece)
        if start + size >= len(words):
            break
    return chunks


def best_display_title(art: dict) -> str:
    title = (art.get("title") or "").strip()
    takeaway = (art.get("takeaway") or "").strip()
    is_generic = bool(re.match(r"^Daily Reflection\s*[—\-]\s*Day\s+\d+$", title, re.IGNORECASE))
    if takeaway and (is_generic or (len(takeaway) > len(title) and takeaway.startswith(title))):
        return takeaway
    return title or takeaway or f"Day {art['day']}"


def best_embed_header(art: dict, display_title: str, verse_ref: str) -> str:
    parts = [f"Day {art['day']}", display_title]
    if verse_ref:
        parts.append(verse_ref)
    return " — ".join(parts)


def is_english_like(text: str) -> bool:
    if not text:
        return False
    devanagari = sum(1 for c in text if "\u0900" <= c <= "\u097F")
    return devanagari < len(text) * 0.4


def build_records(articles: list[dict], glossary_items: list[dict]) -> list[dict]:
    records = []
    by_day = {}

    for art in articles:
        day = int(art["day"])
        art_id = f"day-{day}"
        url = (art.get("url") or "").strip()
        verse_ref = resolve_verse_ref(art)
        sanskrit = (art.get("sanskrit") or "").strip()
        translation = (art.get("translation") or "").strip()
        if not is_english_like(translation):
            translation = ""
        takeaway = (art.get("takeaway") or "").strip()
        snippet = strip_emoji(re.sub(r"\s+", " ", art.get("snippet") or ""))
        display_title = best_display_title(art)
        header = best_embed_header(art, display_title, verse_ref)
        cleaned_body, lesson = clean_body_and_lesson(art.get("body") or "")

        by_day[day] = {
            "articleId": art_id,
            "title": display_title,
            "url": url,
            "verseRef": verse_ref,
            "takeaway": takeaway,
            "snippet": snippet,
        }

        common_meta = {
            "articleId": art_id,
            "day": day,
            "title": trim_bytes(display_title, 350),
            "url": url,
            "verseRef": verse_ref,
            "takeaway": trim_bytes(takeaway, 350),
            "snippet": trim_bytes(snippet, 450),
        }

        if sanskrit or translation:
            verse_text = " ".join(
                p for p in [
                    f"Bhagavad Gita {verse_ref}." if verse_ref else "",
                    sanskrit,
                    f"Meaning: {translation}" if translation else "",
                ] if p
            ).strip()
            records.append({
                "id": f"{art_id}:verse",
                "embed_text": f"title: {header} | text: {verse_text}",
                "metadata": {
                    **common_meta,
                    "type": "verse",
                    "text": trim_bytes(verse_text, 2200),
                },
            })

        lesson_parts = [p for p in [
            f"Core idea: {takeaway}" if takeaway else "",
            f"Reflection prompt: {lesson}" if lesson else "",
            f"Summary: {snippet}" if (not takeaway and not lesson and snippet) else "",
        ] if p]
        if lesson_parts:
            lesson_text = " ".join(lesson_parts)
            records.append({
                "id": f"{art_id}:lesson",
                "embed_text": f"title: {header} (Reflection) | text: {lesson_text}",
                "metadata": {
                    **common_meta,
                    "type": "lesson",
                    "text": trim_bytes(lesson_text, 2000),
                },
            })

        for idx, chunk in enumerate(chunk_words(cleaned_body)):
            records.append({
                "id": f"{art_id}:c{idx}",
                "embed_text": f"title: {header} | text: {chunk}",
                "metadata": {
                    **common_meta,
                    "type": "article_chunk",
                    "chunkIndex": idx,
                    "text": trim_bytes(chunk, 4200),
                },
            })

    for idx, g in enumerate(glossary_items):
        term = str(g.get("term") or g.get("name") or g.get("word") or "").strip()
        definition = str(g.get("definition") or g.get("def") or g.get("meaning") or "").strip()
        if not term or not definition:
            continue
        days = g.get("days") or ([g["day"]] if g.get("day") else [g.get("firstDay")])
        first_day = int(days[0]) if days and days[0] is not None else 1
        parent = by_day.get(first_day, {})
        slug = re.sub(r"[^a-z0-9]+", "-", term.lower()).strip("-")[:36] or f"term-{idx}"
        g_text = f"{term}: {definition}"
        records.append({
            "id": f"g:{idx}:{slug}"[:64],
            "embed_text": f"title: {term} (Glossary) | text: {g_text}",
            "metadata": {
                "type": "glossary",
                "articleId": parent.get("articleId", f"day-{first_day}"),
                "day": first_day,
                "title": trim_bytes(parent.get("title", f"Day {first_day}"), 350),
                "url": parent.get("url", ""),
                "verseRef": parent.get("verseRef", ""),
                "takeaway": trim_bytes(parent.get("takeaway", ""), 350),
                "snippet": trim_bytes(parent.get("snippet", ""), 450),
                "term": term,
                "text": trim_bytes(g_text, 1500),
            },
        })

    for rec in records:
        size = len(json.dumps(rec["metadata"], ensure_ascii=False).encode("utf-8"))
        if size > MAX_META_BYTES:
            raise ValueError(f"Metadata for {rec['id']} is {size} bytes (> {MAX_META_BYTES})")
    return records


def embed_batch(texts: list[str]) -> list[list[float]]:
    resp = requests.post(
        EMBED_URL,
        headers={"Authorization": f"Bearer {API_TOKEN}", "Content-Type": "application/json"},
        json={"input": texts, "dimensions": 768, "encoding_format": "float"},
        timeout=60,
    )
    if not resp.ok:
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:500]}")
    payload = resp.json()
    result = payload.get("result", payload)
    data = result.get("data")
    if not data:
        raise RuntimeError(f"Unexpected embedding response: {str(payload)[:500]}")
    return [item["embedding"] for item in data]


def main() -> None:
    with open(INDEX_HTML, "r", encoding="utf-8") as f:
        html = f.read()

    articles = extract_js_array(html, "ARTICLES", strict=True)
    if not articles:
        raise RuntimeError("Could not locate const ARTICLES = [...] in index.html")

    glossary_items = []
    for name in ("GLOSSARY", "TERMS", "GLOSSARY_TERMS", "GLOSSARY_DATA"):
        found = extract_js_array(html, name)
        if isinstance(found, list):
            glossary_items = found
            print(f"Found {len(glossary_items)} glossary items in {name}.")
            break
    if not glossary_items:
        print("No strict-JSON glossary array detected (skipping glossary chunks).")

    records = build_records(articles, glossary_items)
    counts = Counter(r["metadata"]["type"] for r in records)
    print(f"Prepared {len(records)} chunks from {len(articles)} articles: {dict(counts)}")

    with open(OUT_NDJSON, "w", encoding="utf-8") as out:
        for i in range(0, len(records), BATCH_SIZE):
            batch = records[i : i + BATCH_SIZE]
            vectors = embed_batch([r["embed_text"] for r in batch])
            for rec, vec in zip(batch, vectors):
                out.write(
                    json.dumps(
                        {"id": rec["id"], "values": vec, "metadata": rec["metadata"]},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            print(f"Embedded {min(i + BATCH_SIZE, len(records))}/{len(records)}")

    print(f"Saved {OUT_NDJSON}.")


if __name__ == "__main__":
    sys.exit(main())
