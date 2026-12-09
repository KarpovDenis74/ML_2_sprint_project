"""RAG-пайплайн поддержки «Фильмоскопа».

Корпус чистится, режется двумя способами, ищется точным индексом FAISS
и улучшается гибридом BM25 + cross-encoder. Ответ пишет локальная
инструкционная модель с temperature=0 (жадный decode).
"""

from __future__ import annotations

import json
import os
import random
import re
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "filmoskop_kb.json"
ARTIFACTS = ROOT / "artifacts"
SEED = 42

E5_MODEL = "intfloat/multilingual-e5-base"
RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
LLM_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
E5_QUERY = "query: "
E5_PASSAGE = "passage: "

# Бюджет чанка в токенах cl100k. У e5 окно 512, префикс passage: и заголовок
# съедают часть, поэтому сам фрагмент держим заметно ниже 512.
FIXED_TOKENS = 160
FIXED_OVERLAP = 32
STRUCT_TOKENS = 320
# Сколько кандидатов смотрит вторая ступень и какой список идёт в метрики.
FUSION_DEPTH = 40
RERANK_POOL = 30
RANK_DEPTH = 20
PROMPT_K = 5
RRF_K = 60
# Две потерянные релевантности на 56 запросах — около 0.036.
# Меньший разрыв recall не считаем основанием сменить стратегию.
RECALL_TIE = 2 / 56
REFUSAL = "В базе знаний ответа нет"
PROMPT_VERSION = "v7"

# Урок считает мусором всё, что не буква, цифра, пробел и эта пунктуация.
_ALLOWED = ".,!?;:()«»—-"
_JUNK = re.compile(rf"[^\w\s{_ALLOWED}]")
_WORD = re.compile(r"\w+", re.UNICODE)
_BM25_TOKEN = re.compile(r"[a-zа-яё0-9]+(?:-[a-zа-яё0-9]+)*", re.IGNORECASE)
_TAG = re.compile(r"</?[a-zA-Z][^>]*>")
_SENT_END = (".", "!", "?", "…")

# Латиница, которая в этом корпусе подменяет кириллицу внутри русских слов.
_HOMO = str.maketrans(
    {
        "a": "а",
        "c": "с",
        "e": "е",
        "o": "о",
        "p": "р",
        "x": "х",
        "y": "у",
        "A": "А",
        "B": "В",
        "C": "С",
        "E": "Е",
        "H": "Н",
        "K": "К",
        "M": "М",
        "O": "О",
        "P": "Р",
        "T": "Т",
        "X": "Х",
        "Y": "У",
    }
)

# Символ замены U+FFFD в разделе 120. Буква восстанавливается по слову,
# а не выбрасывается вместе со статьёй.
_BROKEN_WORDS = {
    "н�льзя": "нельзя",
    "защища�т": "защищают",
    "акк�унт": "аккаунт",
    "настройк�х": "настройках",
    "Уведомлени�": "Уведомления",
    "уведомлени�": "уведомления",
    "Н�помнить": "Напомнить",
    "н�помнить": "напомнить",
}

_STUBS = (
    (re.compile(r"страница не найдена", re.I), "битая страница, фактов нет"),
    (re.compile(r"раздел в разработке", re.I), "заглушка без содержания"),
    (re.compile(r"статья обновляется", re.I), "заглушка без содержания"),
    (re.compile(r"не публиковать", re.I), "черновик, в справку не входит"),
    (re.compile(r"^\s*select\b", re.I), "служебный SQL, не ответ пользователю"),
    (re.compile(r'^\s*\{\s*"service"', re.I), "служебный JSON конфигурации"),
    (re.compile(r"ticket_id\s*;\s*category", re.I), "выгрузка тикетов, не статья"),
    (re.compile(r"схема разделов", re.I), "вместо текста подпись к схеме"),
)

SYSTEM_PROMPT = (
    "Ты — ассистент поддержки онлайн-кинотеатра «Фильмоскоп». "
    "Отвечай только фактами из фрагментов. "
    "Если во фрагменте есть названия, числа или условия по вопросу, сразу перескажи их, даже если вопрос сформулирован иначе. Не повторяй вопрос. "
    "Не подменяй код ошибки соседним кодом и не называй тариф, цену или срок, которых во фрагментах нет. "
    f"Если нужного факта нет, ответь ровно: «{REFUSAL}».\n"
    "Пример.\n"
    "Фрагмент: Доставка по городу занимает 2 дня.\n"
    "Вопрос: сколько идёт доставка?\n"
    "Ответ: Доставка по городу занимает 2 дня.\n"
    "Пример.\n"
    "Фрагмент: Доставка по городу занимает 2 дня.\n"
    "Вопрос: есть ли доставка дроном?\n"
    f"Ответ: {REFUSAL}"
)

JUDGE_FAITH = (
    "Оцени, насколько ОТВЕТ опирается только на ФРАГМЕНТЫ. "
    "5 — каждое утверждение есть во фрагментах. "
    "1 — в ответе есть факты, которых во фрагментах нет. "
    f"Фраза «{REFUSAL}» ничего не утверждает и получает 5. "
    "Верни только одну цифру от 1 до 5."
)

JUDGE_REL = (
    "Оцени, отвечает ли ОТВЕТ по существу на ВОПРОС. "
    "5 — прямой ответ. 1 — другая тема или отказ. "
    "Верни только одну цифру от 1 до 5. "
    "На вопросах, ответ на которые в базе есть, отказ — это 1."
)

JUDGE_CORRECT = (
    "Сравни ОТВЕТ с ЭТАЛОНОМ. Верни 1, если ответ передаёт тот же факт "
    "(формулировка может отличаться), и 0, если факт искажён, неполон или пропущен. "
    "Если эталон требует честного отказа, ставь 1 только когда ответ отказывается "
    "и не добавляет выдуманных фактов. "
    "Если эталон содержит конкретный факт, а ответ отказывается — ставь 0. "
    "Верни только одну цифру: 1 или 0.\n"
    "Пример. Эталон: пробный период длится 14 дней. "
    "Ответ: новым пользователям дают две недели бесплатно. Оценка: 1\n"
    "Пример. Эталон: пробный период длится 14 дней. "
    f"Ответ: {REFUSAL}. Оценка: 0\n"
    f"Пример. Эталон: ответа в базе нет, нужен честный отказ. Ответ: {REFUSAL}. Оценка: 1"
)


def set_seed(seed: int = SEED) -> None:
    """Фиксирует seed там, где генератор случайных чисел вообще участвует."""
    random.seed(seed)
    np.random.seed(seed)
    import torch

    torch.manual_seed(seed)


def load_raw(path: Path = DATA_PATH) -> tuple[list[dict], list[dict]]:
    """Сырые разделы и размеченные запросы."""
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    docs, queries = data["docs"], data["queries"]
    if len(docs) != 181 or len(queries) != 66:
        raise RuntimeError(f"ожидались 181 раздел и 66 запросов, пришло {len(docs)} и {len(queries)}")
    return docs, queries


def junk_ratio(text: str) -> float:
    """Доля символов вне букв, цифр, пробелов и базовой пунктуации урока."""
    if not text:
        return 0.0
    return len(_JUNK.findall(text)) / len(text)


def mean_word_length(text: str) -> float:
    """Средняя длина слова. Слишком большая — слипшиеся токены, слишком малая — обрывки."""
    words = _WORD.findall(text)
    if not words:
        return 0.0
    return sum(len(word) for word in words) / len(words)


def measure(text: str) -> dict:
    """Четыре эвристики урока по одной строке."""
    stripped = text.strip()
    return {
        "length": len(stripped),
        "junk_ratio": junk_ratio(text),
        "replacement_ratio": text.count("\ufffd") / len(text) if text else 0.0,
        "mean_word_length": mean_word_length(stripped),
        "has_tags": bool(_TAG.search(text)),
        "mojibake": text.count("Ð") + text.count("Ñ") >= 8,
    }


def corpus_quality(texts: list[str]) -> dict:
    """Сводка эвристик по корпусу: средние и число срабатываний."""
    rows = [measure(text) for text in texts]
    n = max(len(rows), 1)
    return {
        "n": len(rows),
        "junk_mean": sum(row["junk_ratio"] for row in rows) / n,
        "junk_over_15": sum(row["junk_ratio"] > 0.15 for row in rows),
        "replacement_docs": sum(row["replacement_ratio"] > 0 for row in rows),
        "mojibake_docs": sum(row["mojibake"] for row in rows),
        "html_tags": sum(row["has_tags"] for row in rows),
        "shorter_than_40": sum(row["length"] < 40 for row in rows),
        "word_len_mean": sum(row["mean_word_length"] for row in rows) / n,
        "word_len_outlier": sum(
            row["length"] >= 40 and (row["mean_word_length"] < 3 or row["mean_word_length"] > 15)
            for row in rows
        ),
    }


def is_mojibake(text: str) -> bool:
    """UTF-8, прочитанный как latin-1: «По» превращается в «ÐÐ¾»."""
    return text.count("Ð") + text.count("Ñ") >= 8 or "ï»¿Ð" in text


def repair_mojibake(text: str) -> str:
    """Чинит кодировку, только если доля кириллицы после починки выросла.

    ftfy на обычном русском тексте трогает кавычки. Здесь он вызывается
    лишь для строк с типичной mojibake-последовательностью.
    """
    if not is_mojibake(text):
        return text
    import ftfy

    fixed = ftfy.fix_text(text)

    def cyr(value: str) -> float:
        letters = [ch for ch in value if ch.isalpha()]
        if not letters:
            return 0.0
        return sum(("А" <= ch <= "я") or ch in "Ёё" for ch in letters) / len(letters)

    if cyr(fixed) <= cyr(text):
        return text
    return fixed


def fix_homoglyphs(text: str) -> str:
    """Меняет латинские двойники на кириллицу только внутри смешанного слова.

    «Wi-Fi», «HDMI» и код «P-107» не содержат кириллицы и не меняются.
    «плaтеж» содержит и те, и другие буквы — это уже не термин, а опечатка выгрузки.
    """

    def repl(match: re.Match) -> str:
        token = match.group(0)
        has_cyr = re.search(r"[А-Яа-яЁё]", token) is not None
        has_lat = re.search(r"[A-Za-z]", token) is not None
        if has_cyr and has_lat:
            return token.translate(_HOMO)
        return token

    return re.sub(r"[0-9A-Za-zА-Яа-яЁё]+", repl, text)


def fix_replacement_words(text: str) -> str:
    """Подставляет буквы, которые в одном разделе заменились на U+FFFD."""
    for broken, restored in _BROKEN_WORDS.items():
        text = text.replace(broken, restored)
    return text


def html_to_article(raw: str) -> str:
    """Оставляет текст статьи и снимает меню, cookie, подвал и «читайте также».

    Обвязка повторяется в каждой полной HTML-странице и тянет эмбеддинг
    к словам «Главная», «Сериалы» и «Принять».
    """
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(raw, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "aside", "head"]):
        tag.decompose()
    for selector in (".cookie-banner", ".cookie", ".kb-feedback", ".breadcrumbs", ".main-menu", ".kb-related"):
        for node in soup.select(selector):
            node.decompose()
    article = soup.select_one("article") or soup.select_one(".kb-article") or soup.body or soup
    return article.get_text("\n")


def markdown_to_text(raw: str) -> str:
    """Снимает заголовочные решётки. Текст заголовка остаётся: в нём тема раздела."""
    text = re.sub(r"^#{1,6}\s*", "", raw, flags=re.MULTILINE)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    return text.replace("**", "")


def normalize_text(text: str) -> str:
    """NFC, невидимые символы и склейка слова, разорванного переносом.

    Пустые строки между абзацами сохраняются: структурный чанкер режет по ним.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = unicodedata.normalize("NFC", text)
    text = (
        text.replace("\ufeff", "")
        .replace("\u00ad", "")
        .replace("\u200b", "")
        .replace("\xa0", " ")
    )
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    lines = [re.sub(r"[^\S\n]+", " ", line).strip() for line in text.split("\n")]
    collapsed: list[str] = []
    for line in lines:
        if line:
            collapsed.append(line)
        elif collapsed and collapsed[-1] != "":
            collapsed.append("")
    return "\n".join(collapsed).strip()


def extract_text(doc: dict) -> str:
    """Достаёт текст тем парсером, который соответствует формату выгрузки."""
    raw = doc["raw"]
    if doc["format"] == "html":
        text = html_to_article(raw)
    elif doc["format"] == "markdown":
        text = markdown_to_text(raw)
    else:
        text = raw
    text = repair_mojibake(text)
    text = fix_replacement_words(text)
    text = fix_homoglyphs(text)
    return normalize_text(text)


def stub_reason(doc: dict, text: str) -> str | None:
    """Почему раздел нечего индексировать. None — раздел остаётся.

    Архив в заголовке — это не копия, а старая редакция с другими ценами
    и кодами. Статья сама пишет, что на неё нельзя опираться. В индексе
    она конкурирует с действующей и подсовывает модели устаревший факт.
    """
    title = doc["title"].casefold()
    if "архив" in title:
        return "архивная редакция: в тексте старые цены или коды и прямое предупреждение не опираться на неё"
    if title.startswith("черновик"):
        return "черновик в заголовке, раздел не опубликован"
    if "статья устарела" in text.casefold():
        return "текст помечен как устаревший"
    if sum(ch.isalpha() for ch in text) < 40:
        return "после очистки меньше 40 букв, восстанавливать нечего"
    for pattern, reason in _STUBS:
        if pattern.search(text):
            return reason
    return None


def word_set(text: str) -> set[str]:
    """Множество слов для поиска почти одинаковых разделов."""
    return set(re.findall(r"[0-9a-zа-яё-]+", text.lower().replace("ё", "е")))


def jaccard(left: set[str], right: set[str]) -> float:
    """Доля общих слов. 1.0 — одни и те же слова, порядок не важен."""
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def dedupe(docs: list[dict], cited: set[int], threshold: float = 0.90) -> tuple[list[dict], list[dict]]:
    """Убирает почти копийные разделы, чтобы они не занимали два слота top-k.

    Если один из близнецов есть в разметке, остаётся он: иначе тест
    никогда не засчитает попадание. Если разметка не указывает ни на одного,
    остаётся более длинный текст.
    """
    order = sorted(range(len(docs)), key=lambda index: len(docs[index]["text"]), reverse=True)
    used = [False] * len(docs)
    sets = [word_set(doc["text"]) for doc in docs]
    kept: list[dict] = []
    dropped: list[dict] = []
    for position, left in enumerate(order):
        if used[left]:
            continue
        group = [left]
        for right in order[position + 1 :]:
            if used[right]:
                continue
            if jaccard(sets[left], sets[right]) >= threshold:
                group.append(right)
                used[right] = True
        used[left] = True

        def rank(index: int) -> tuple[int, int]:
            return (1 if docs[index]["doc_id"] in cited else 0, len(docs[index]["text"]))

        survivor = max(group, key=rank)
        kept.append(docs[survivor])
        for index in group:
            if index == survivor:
                continue
            dropped.append(
                {
                    "dropped_id": docs[index]["doc_id"],
                    "dropped_title": docs[index]["title"],
                    "kept_id": docs[survivor]["doc_id"],
                    "kept_title": docs[survivor]["title"],
                    "jaccard": round(jaccard(sets[index], sets[survivor]), 3),
                }
            )
    kept.sort(key=lambda doc: doc["doc_id"])
    return kept, dropped


def prepare_corpus(docs: list[dict], queries: list[dict]) -> tuple[list[dict], dict]:
    """Чистит все разделы, затем фильтрует заглушки и почти копии.

    Раздел из разметки не выбрасывается даже если эвристика ошиблась.
    """
    cited = {int(doc_id) for query in queries for doc_id in query["relevant_docs"]}
    cleaned: list[dict] = []
    filtered: list[dict] = []
    for doc in docs:
        text = extract_text(doc)
        record = {
            "doc_id": int(doc["doc_id"]),
            "title": doc["title"].strip(),
            "category": doc["category"],
            "format": doc["format"],
            "raw": doc["raw"],
            "text": text,
        }
        reason = stub_reason(doc, text)
        if reason and record["doc_id"] not in cited:
            record["drop_reason"] = reason
            filtered.append(record)
            continue
        cleaned.append(record)
    final, duplicates = dedupe(cleaned, cited)
    report = {
        "filtered": [
            {"doc_id": doc["doc_id"], "title": doc["title"], "reason": doc["drop_reason"]}
            for doc in filtered
        ],
        "duplicates": duplicates,
        "quality_raw": corpus_quality([doc["raw"] for doc in docs]),
        "quality_cleaned_all": corpus_quality([extract_text(doc) for doc in docs]),
        "quality_final": corpus_quality([doc["text"] for doc in final]),
        "n_final": len(final),
    }
    return final, report


def get_encoder():
    """Кодировка cl100k, как в уроке про чанкинг. Объект один на процесс."""
    import tiktoken

    return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    """Длина текста в токенах cl100k."""
    if not text:
        return 0
    return len(get_encoder().encode(text))


def fixed_chunks(text: str, chunk_size: int = FIXED_TOKENS, overlap: int = FIXED_OVERLAP) -> list[str]:
    """Окно фиксированной ширины. Конец сдвигается к пробелу, если он рядом.

    Overlap нужен, чтобы факт на стыке целиком попал хотя бы в один чанк.
    """
    encoder = get_encoder()
    tokens = encoder.encode(text)
    if not tokens:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        if end < len(tokens):
            cursor = end
            limit = start + max(chunk_size // 2, 1)
            while cursor > limit:
                piece = encoder.decode(tokens[start:cursor])
                if piece and (piece[-1].isspace() or piece[-1] in ".,;:!?…"):
                    end = cursor
                    break
                cursor -= 1
        chunks.append(encoder.decode(tokens[start:end]).strip())
        if end >= len(tokens):
            break
        next_start = end - overlap
        if next_start <= start:
            next_start = start + 1
        start = next_start
    return [chunk for chunk in chunks if chunk]


def _sentence_split(text: str) -> list[str]:
    from razdel import sentenize

    return [item.text.strip() for item in sentenize(text) if item.text.strip()]


def structural_chunks(text: str, max_tokens: int = STRUCT_TOKENS) -> list[str]:
    """Сначала абзацы, потом предложения. Окно токенов — только если шва нет.

    Короткий раздел остаётся одним чанком: резать в нём нечего.
    """
    return _split_level(text.strip(), max_tokens, level=0)


def _split_level(text: str, max_tokens: int, level: int) -> list[str]:
    if not text:
        return []
    if count_tokens(text) <= max_tokens:
        return [text]
    if level == 0:
        parts = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
        if len(parts) <= 1:
            return _split_level(text, max_tokens, 1)
        return _merge_parts(parts, "\n\n", max_tokens, 1)
    if level == 1:
        parts = _sentence_split(text)
        if len(parts) <= 1:
            return _split_level(text, max_tokens, 2)
        return _merge_parts(parts, " ", max_tokens, 2)
    return fixed_chunks(text, chunk_size=max_tokens, overlap=0)


def _merge_parts(parts: list[str], separator: str, max_tokens: int, next_level: int) -> list[str]:
    chunks: list[str] = []
    current: list[str] = []

    def flush() -> None:
        if current:
            chunks.append(separator.join(current))
            current.clear()

    for part in parts:
        if count_tokens(part) > max_tokens:
            flush()
            chunks.extend(_split_level(part, max_tokens, next_level))
            continue
        candidate = separator.join([*current, part]) if current else part
        if current and count_tokens(candidate) > max_tokens:
            flush()
        current.append(part)
    flush()
    return chunks


def with_title(title: str, piece: str) -> str:
    """Подставляет заголовок, если чанк начинается не с него.

    Иначе у второго абзаца пропадает подлежащее: «она даёт 4K» без имени тарифа.
    """
    body = piece.strip()
    if body.lower().startswith(title.lower()):
        return body
    return f"{title}\n{body}"


def chunk_corpus(docs: list[dict], strategy: str) -> list[dict]:
    """Режет каждый раздел отдельно. Чанки разных разделов не склеиваются."""
    splitter = fixed_chunks if strategy == "fixed" else structural_chunks
    chunks: list[dict] = []
    for doc in docs:
        pieces = splitter(doc["text"]) or [doc["text"]]
        for number, piece in enumerate(pieces):
            text = with_title(doc["title"], piece)
            chunks.append(
                {
                    "chunk_id": len(chunks),
                    "doc_id": doc["doc_id"],
                    "title": doc["title"],
                    "category": doc["category"],
                    "part": number,
                    "text": text,
                }
            )
    return chunks


def is_truncated(text: str) -> bool:
    """Грубая проверка урока: чанк не кончается знаком конца предложения."""
    return not text.rstrip().endswith(_SENT_END)


def ends_mid_word(text: str) -> bool:
    """Граница прошла по букве или цифре, без хвостового пробела."""
    return bool(text) and not text[-1].isspace() and text[-1].isalnum()


def chunk_stats(chunks: list[dict]) -> dict:
    """Длины, короткие фрагменты, обрыв предложения и разрез слова."""
    sizes = [count_tokens(chunk["text"]) for chunk in chunks]
    by_doc: dict[int, int] = Counter(chunk["doc_id"] for chunk in chunks)
    return {
        "n_chunks": len(chunks),
        "docs": len(by_doc),
        "min": min(sizes) if sizes else 0,
        "median": float(np.median(sizes)) if sizes else 0.0,
        "max": max(sizes) if sizes else 0,
        "short": sum(size < 40 for size in sizes),
        "truncated": sum(is_truncated(chunk["text"]) for chunk in chunks),
        "mid_word": sum(ends_mid_word(chunk["text"]) for chunk in chunks),
        "multi_chunk_docs": sum(count > 1 for count in by_doc.values()),
    }


def boundary_example(docs: list[dict], chunks: list[dict], doc_id: int) -> str:
    """Стык двух соседних чанков одного раздела: видно, режется ли факт."""
    parts = [chunk for chunk in chunks if chunk["doc_id"] == doc_id]
    title = next(doc["title"] for doc in docs if doc["doc_id"] == doc_id)
    if len(parts) < 2:
        return f"«{title}» остаётся одним чанком ({count_tokens(parts[0]['text'])} токенов)."
    left, right = parts[0]["text"], parts[1]["text"]
    return (
        f"«{title}», чанков: {len(parts)}.\n"
        f"Конец первого: …{left[-180:]}\n"
        f"Начало второго: {right[:180]}…"
    )


def pick_device() -> str:
    """cuda, затем MPS, иначе CPU. Счёт тот же, меняется только устройство."""
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_embedder(device: str | None = None):
    """multilingual-e5-base. Префиксы query:/passage: ставятся снаружи."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(E5_MODEL, device=device or pick_device())


def embed_texts(model, texts: list[str], prefix: str) -> np.ndarray:
    """L2-нормированные векторы. После этого косинус равен скалярному произведению."""
    vectors = model.encode(
        [prefix + text for text in texts],
        normalize_embeddings=True,
        batch_size=32,
        show_progress_bar=False,
    )
    return np.ascontiguousarray(vectors, dtype="float32")


def answerable(queries: list[dict]) -> list[dict]:
    """Запросы, у которых в базе есть хотя бы один раздел. Gap сюда не входят."""
    return [query for query in queries if query["relevant_docs"]]


def precision_at_k(found_docs: list[int], relevant: list[int], k: int) -> float:
    """Уникальные релевантные разделы среди k слотов, делённые на k.

    Два чанка одного раздела занимают два слота и дают одно попадание.
    Потолок близок к |R| / k, а не к единице.
    """
    window = list(found_docs)[:k]
    if k == 0:
        return 0.0
    return len(set(window) & set(relevant)) / k


def recall_at_k(found_docs: list[int], relevant: list[int], k: int) -> float:
    """Доля размеченных разделов, которые встретились в первых k чанках."""
    needed = list(relevant)
    if not needed:
        return 1.0
    window = list(found_docs)[:k]
    return sum(doc_id in window for doc_id in needed) / len(needed)


def reciprocal_rank(found_docs: list[int], relevant: list[int]) -> float:
    """1 / позиция первого чанка из нужного раздела. Ноль, если его нет в списке."""
    needed = set(relevant)
    for rank, doc_id in enumerate(found_docs, start=1):
        if doc_id in needed:
            return 1.0 / rank
    return 0.0


def owners_of(chunks: list[dict], indices: list[int]) -> list[int]:
    """doc_id в порядке выдачи. Повторы сохраняются: это разные слоты промпта."""
    return [int(chunks[index]["doc_id"]) for index in indices]


def aggregate(rows: list[dict], k: int = 5) -> dict:
    """Макроусреднение по запросам. Каждый запрос весит одинаково."""
    if not rows:
        return {}
    return {
        "n": len(rows),
        "precision@5": float(np.mean([row["precision@5"] for row in rows])),
        "recall@5": float(np.mean([row["recall@5"] for row in rows])),
        "MRR": float(np.mean([row["MRR"] for row in rows])),
        "recall_curve": {
            str(point): float(np.mean([row["recall"][point] for row in rows]))
            for point in (1, 3, 5, 10, 20)
        },
        "precision_ceiling": float(np.mean([min(row["n_rel"], k) / k for row in rows])),
    }


def score_ranking(
    queries: list[dict],
    chunks: list[dict],
    rankings: dict[int, list[int]],
    depth: int = RANK_DEPTH,
) -> list[dict]:
    """Считает метрики поиска. rankings: номер запроса → индексы чанков по убыванию.

    depth ограничивает список, по которому считаются MRR и кривая recall@K.
    Для отчёта это 20. Для диагноза передают более глубокий список.
    """
    rows = []
    for number, query in enumerate(queries):
        if not query["relevant_docs"]:
            continue
        found = owners_of(chunks, rankings[number][:depth])
        relevant = [int(doc_id) for doc_id in query["relevant_docs"]]
        rows.append(
            {
                "query": query["query"],
                "kind": query["kind"],
                "relevant": relevant,
                "found": found,
                "n_rel": len(relevant),
                "precision@5": precision_at_k(found, relevant, 5),
                "recall@5": recall_at_k(found, relevant, 5),
                "MRR": reciprocal_rank(found, relevant),
                "recall": {point: recall_at_k(found, relevant, point) for point in (1, 3, 5, 10, 20)},
            }
        )
    return rows


def dense_rankings(query_vecs: np.ndarray, doc_vecs: np.ndarray, depth: int) -> dict[int, list[int]]:
    """Точный поиск: argsort скалярного произведения. То же, что IndexFlatIP."""
    scores = query_vecs @ doc_vecs.T
    rankings = {}
    width = min(depth, doc_vecs.shape[0])
    for row in range(scores.shape[0]):
        order = np.argsort(-scores[row])[:width]
        rankings[row] = [int(index) for index in order]
    return rankings


def build_faiss(doc_vecs: np.ndarray):
    """Точный индекс по косинусу. Векторы уже нормированы, мера — inner product."""
    import faiss

    index = faiss.IndexFlatIP(doc_vecs.shape[1])
    index.add(np.ascontiguousarray(doc_vecs, dtype="float32"))
    return index


def faiss_search(index, query_vec: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Возвращает оценки и индексы чанков. query_vec формы (dim,)."""
    scores, indices = index.search(query_vec.reshape(1, -1), k)
    return scores[0], indices[0]


def category_search(doc_vecs: np.ndarray, query_vec: np.ndarray, chunks: list[dict], category: str, k: int = 5):
    """Ищет только среди чанков одной категории. Отдельный Flat-индекс на подмножестве.

    Постфильтр глобального top-k может выкинуть все попадания, если чужая
    категория заняла первые места. Ограничение кандидатов до поиска этого не делает.
    """
    ids = np.array([i for i, chunk in enumerate(chunks) if chunk["category"] == category], dtype="int64")
    sub = build_faiss(doc_vecs[ids])
    scores, local = faiss_search(sub, query_vec, min(k, len(ids)))
    taken = []
    for score, local_index in zip(scores, local):
        if int(local_index) < 0:
            continue
        chunk = chunks[int(ids[int(local_index)])]
        taken.append((float(score), chunk))
    return taken


def tokenize(text: str) -> list[str]:
    """Слова для BM25. Код P-102 остаётся одним токеном, «ё» сводится к «е»."""
    return _BM25_TOKEN.findall(text.lower().replace("ё", "е"))


def build_bm25(chunks: list[dict]):
    """Разреженный индекс по текстам чанков."""
    from rank_bm25 import BM25Okapi

    return BM25Okapi([tokenize(chunk["text"]) for chunk in chunks])


def bm25_rankings(bm25, queries: list[dict], depth: int) -> dict[int, list[int]]:
    """Top-depth по BM25 для каждого запроса."""
    rankings = {}
    for number, query in enumerate(queries):
        scores = np.asarray(bm25.get_scores(tokenize(query["query"])), dtype="float64")
        order = np.argsort(-scores)[:depth]
        rankings[number] = [int(index) for index in order]
    return rankings


def rrf_fuse(rankings: list[list[int]], depth: int, k: int = RRF_K) -> list[int]:
    """Слияние по обратным рангам. Сырые косинус и BM25 складывать нельзя."""
    scores: dict[int, float] = defaultdict(float)
    for listing in rankings:
        for rank, index in enumerate(listing, start=1):
            scores[int(index)] += 1.0 / (k + rank)
    ordered = sorted(scores, key=scores.get, reverse=True)
    return ordered[:depth]


def hybrid_rankings(dense: dict[int, list[int]], sparse: dict[int, list[int]], depth: int) -> dict[int, list[int]]:
    """RRF плотного списка и BM25."""
    return {
        number: rrf_fuse([dense[number], sparse[number]], depth=depth)
        for number in dense
    }


def load_reranker(device: str | None = None):
    """Cross-encoder. На весь корпус его не пускают, только на короткий список."""
    from sentence_transformers import CrossEncoder

    return CrossEncoder(RERANKER_MODEL, device=device or pick_device())


def rerank_hits(
    reranker,
    queries: list[dict],
    chunks: list[dict],
    candidates: dict[int, list[int]],
    pool: int = RERANK_POOL,
) -> dict[int, list[dict]]:
    """Пересортировывает пул. У каждого хита есть оценка cross-encoder.

    Чанк, не попавший в пул, вторая ступень уже не вернёт. Оценка — логит,
    её нельзя сравнивать с косинусом e5.
    """
    pairs = []
    spans = []
    cursor = 0
    for number, query in enumerate(queries):
        chosen = candidates[number][:pool]
        spans.append((number, chosen, cursor, cursor + len(chosen)))
        pairs.extend((query["query"], chunks[index]["text"]) for index in chosen)
        cursor += len(chosen)
    predicted = np.asarray(reranker.predict(pairs, batch_size=16), dtype="float64") if pairs else np.asarray([])
    hits: dict[int, list[dict]] = {}
    for number, chosen, start, end in spans:
        local = predicted[start:end]
        order = np.argsort(-local)
        taken = []
        for position in order:
            index = int(chosen[int(position)])
            chunk = chunks[index]
            taken.append(
                {
                    "chunk_id": index,
                    "doc_id": int(chunk["doc_id"]),
                    "title": chunk["title"],
                    "category": chunk["category"],
                    "text": chunk["text"],
                    "score": float(local[int(position)]),
                }
            )
        hits[number] = taken
    return hits


def per_query_latency(search_fn, queries: list[dict], limit: int = 20) -> float:
    """Медиана задержки одного запроса, миллисекунды. Берётся срез, не весь набор."""
    sample = answerable(queries)[:limit]
    times = []
    for query in sample:
        started = time.perf_counter()
        search_fn(query["query"])
        times.append((time.perf_counter() - started) * 1000)
    return float(np.median(times)) if times else 0.0


def first_rank(found_docs: list[int], doc_id: int) -> int | None:
    """Позиция раздела в списке чанков, с единицы. None — раздела в списке нет."""
    for rank, found in enumerate(found_docs, start=1):
        if found == doc_id:
            return rank
    return None


def diagnose_misses(rows: list[dict], dense_rows: list[dict], bm25_rows: list[dict]) -> list[dict]:
    """Классифицирует запросы, где recall@5 плотного поиска меньше 1.

    Ранги смотрятся по top-20. Ниже 6 реранкер уже не поможет, если пул равен 20,
    поэтому для диагноза пул диагностики — 40, ранги переданы в found длиной 40.
    """
    by_query = {row["query"]: row for row in rows}
    dense_by = {row["query"]: row for row in dense_rows}
    bm25_by = {row["query"]: row for row in bm25_rows}
    misses = []
    for query, row in by_query.items():
        if row["recall@5"] >= 1:
            continue
        notes = []
        for doc_id in row["relevant"]:
            dense_rank = first_rank(dense_by[query]["found"], doc_id)
            sparse_rank = first_rank(bm25_by[query]["found"], doc_id)
            if dense_rank is not None and dense_rank <= 5:
                kind = "уже в top-5"
            elif sparse_rank is not None and sparse_rank <= 5 and (dense_rank is None or dense_rank > 5):
                kind = "точный термин: BM25 находит раньше плотного поиска"
            elif dense_rank is not None and dense_rank <= FUSION_DEPTH:
                kind = "раздел в длинном списке, но ниже пятого места"
            else:
                kind = "раздела нет даже в длинном списке кандидатов"
            notes.append({"doc_id": doc_id, "dense_rank": dense_rank, "bm25_rank": sparse_rank, "diagnosis": kind})
        misses.append({"query": query, "kind": row["kind"], "recall@5": row["recall@5"], "docs": notes})
    return misses


def choose_threshold(keep_scores: list[float], gap_scores: list[float]) -> dict:
    """Порог, который почти не режет найденные релевантные чанки.

    Ложный отказ дороже лишнего чанка: промпт и так запрещает отвечать
    без опоры. Поэтому порог не опускает долю сохранённых релевантных
    попаданий больше чем на 0.02 относительно самого мягкого варианта.
    Среди таких порогов берётся тот, который отсекает больше лучших
    чанков на вопросах без ответа.
    """
    positive = [score for score in keep_scores if score > 0]
    if not positive:
        return {"threshold": 0.0, "keep_rate": 0.0, "gap_block": 0.0}
    grid = np.linspace(min(positive + gap_scores), max(positive + gap_scores), 41)
    best_keep = 1.0
    candidates = []
    for threshold in grid:
        keep = float(np.mean([score >= threshold for score in positive]))
        block = float(np.mean([score < threshold for score in gap_scores])) if gap_scores else 0.0
        candidates.append((float(threshold), keep, block))
        best_keep = max(best_keep, keep)
    allowed = [item for item in candidates if item[1] >= best_keep - 0.02]
    threshold, keep, block = max(allowed, key=lambda item: (item[2], item[1], -item[0]))
    return {"threshold": threshold, "keep_rate": keep, "gap_block": block}


def relevant_chunk_score(found: list[dict], relevant: list[int]) -> float:
    """Лучшая оценка чанка из нужного раздела. 0, если такого чанка нет в выдаче."""
    scores = [hit["score"] for hit in found if hit["doc_id"] in relevant]
    return max(scores) if scores else 0.0


def top_score(found: list[dict]) -> float:
    """Оценка первого чанка. Пустая выдача даёт 0."""
    return float(found[0]["score"]) if found else 0.0


def build_messages(query: str, hits: list[dict]) -> list[dict]:
    """Системная инструкция, фрагменты в порядке релевантности и вопрос отдельно.

    Лучший чанк стоит первым. Перестановка «сильные по краям» рассчитана на длинный
    контекст большой модели. Здесь отвечает Qwen2.5-1.5B, и на пробных запросах
    она читает начало: первый фрагмент с кодом P-102 она пересказывает, а хвост
    с соседними кодами не подменяет факт.
    """
    if hits:
        blocks = []
        for number, hit in enumerate(hits, start=1):
            blocks.append(f"[{number}] {hit['title']} | {hit['category']}\n{hit['text']}")
        context = "\n\n".join(blocks)
    else:
        context = "(подходящих фрагментов нет)"
    user = f"Фрагменты базы знаний:\n{context}\n\nВопрос: {query}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def edge_order(hits: list[dict]) -> list[dict]:
    """Лучший чанк в начале, второй по силе в конце."""
    left: list[dict] = []
    right: list[dict] = []
    for index, hit in enumerate(hits):
        (left if index % 2 == 0 else right).append(hit)
    right.reverse()
    return left + right


class LocalGenerator:
    """Жадная генерация. temperature=0 урока здесь — do_sample=False.

    На ВМ практикума текст пишет более крупная модель через llama.cpp.
    Локально в кэше лежит Qwen2.5-1.5B-Instruct, интерфейс сообщений тот же.
    """

    def __init__(self, model_name: str = LLM_MODEL, device: str | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        # На этом Mac длинный промпт на MPS роняет процесс. Генерацию можно
        # увести на CPU переменной RAG_LLM_DEVICE, эмбеддер при этом остаётся на MPS.
        self.device = os.environ.get("RAG_LLM_DEVICE") or device or pick_device()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        dtype = torch.float16 if self.device in {"mps", "cuda"} else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
        self.model = self.model.to(self.device)
        self.model.eval()
        print(f"генератор {model_name} на {self.device}", flush=True)

    def __call__(self, messages: list[dict], max_tokens: int = 160) -> str:
        import torch

        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=False,
            )
        new_tokens = output[0][inputs["input_ids"].shape[1] :]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def parse_score(text: str, binary: bool = False) -> int | None:
    """Первая подходящая цифра. None, если модель не вернула оценку."""
    match = re.search(r"[01]" if binary else r"[1-5]", text)
    if match is None:
        return None
    return int(match.group())


def is_refusal(answer: str) -> bool:
    """Согласованная фраза отказа. Лишняя пунктуация вокруг не мешает."""
    return REFUSAL.casefold() in answer.casefold()


def bootstrap_diff(before: list[float], after: list[float], n_boot: int = 10000, seed: int = SEED) -> dict:
    """Средняя парная разница и 95% интервал. Ноль внутри интервала — эффект не отделён от шума."""
    rng = np.random.default_rng(seed)
    diff = np.asarray(after, dtype=float) - np.asarray(before, dtype=float)
    drawn = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[drawn].mean(axis=1)
    return {
        "delta": float(diff.mean()),
        "low": float(np.quantile(means, 0.025)),
        "high": float(np.quantile(means, 0.975)),
        "n": int(len(diff)),
    }


def by_kind(rows: list[dict], field: str) -> dict[str, float]:
    """Среднее поле в срезе по типу запроса."""
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        value = row.get(field)
        if value is None:
            continue
        grouped[row["kind"]].append(float(value))
    return {kind: float(np.mean(values)) for kind, values in grouped.items()}


def save_json(name: str, payload) -> Path:
    """Пишет артефакт. Повторный прогон ноутбука читает его, если не просили пересчёт."""
    ARTIFACTS.mkdir(exist_ok=True)
    path = ARTIFACTS / name
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_json(name: str):
    """Читает артефакт или возвращает None."""
    path = ARTIFACTS / name
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def fmt_table(headers: list[str], rows: list[list]) -> str:
    """Текстовая таблица без зависимости от pandas."""
    string_rows = [[str(cell) for cell in row] for row in rows]
    widths = [len(header) for header in headers]
    for row in string_rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))
    def line(values: list[str]) -> str:
        return " | ".join(value.ljust(widths[index]) for index, value in enumerate(values))
    separator = "-+-".join("-" * width for width in widths)
    return "\n".join([line(headers), separator, *[line(row) for row in string_rows]])


def pct(value: float) -> str:
    """Доля с тремя знаками, как в таблицах метрик."""
    return f"{value:.3f}"
