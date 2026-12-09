"""Шесть этапов проекта. Печатает отчёт и возвращает объекты для ноутбука.

Повторный запуск читает artifacts/, если печать совпадает с PIPELINE_STAMP.
Удаление папки artifacts заставляет пересчитать эмбеддинги, реранкер и ответы.
"""

from __future__ import annotations

import os
import time
from collections import Counter

import numpy as np

import raglib as R

PIPELINE_STAMP = "v3-struct320-fixed160-rrf40-pool30"


def _stamp_ok() -> bool:
    saved = R.load_json("stamp.json")
    return bool(saved) and saved.get("stamp") == PIPELINE_STAMP


def _write_stamp() -> None:
    R.save_json("stamp.json", {"stamp": PIPELINE_STAMP})


def stage1():
    """Аудит и очистка. Возвращает сырые данные, чистый корпус и отчёт."""
    docs, queries = R.load_raw()
    final, report = R.prepare_corpus(docs, queries)
    print("Разделов:", len(docs), "| Запросов:", len(queries))
    print("Форматы:", dict(Counter(doc["format"] for doc in docs)))
    print("Категории:", dict(Counter(doc["category"] for doc in docs)))
    print("Типы запросов:", dict(Counter(query["kind"] for query in queries)))
    lengths = sorted(len(doc["raw"]) for doc in docs)
    print(f"Длина raw, символы: min {lengths[0]}, медиана {lengths[len(lengths)//2]}, max {lengths[-1]}")
    print("\nЭвристики, было → стало (все 181 после починки, до фильтра):")
    print(_quality_table(report["quality_raw"], report["quality_cleaned_all"]))
    print(f"\nПосле фильтра заглушек и дедупа в индексе {report['n_final']} разделов.")
    print("Убраны заглушки:")
    for item in report["filtered"]:
        print(f"  {item['doc_id']:>3} {item['title']}: {item['reason']}")
    print("Убраны почти копии:")
    for item in report["duplicates"]:
        print(
            f"  {item['dropped_id']} «{item['dropped_title']}» → оставлен "
            f"{item['kept_id']} «{item['kept_title']}», Жаккар {item['jaccard']}"
        )
    examples = _before_after(docs, (111, 47, 115, 120, 60))
    print("\nПримеры было → стало:")
    print(examples)
    print("\nКонтроль индекса, уже после фильтра и дедупа:")
    print(_index_audit(final))
    return {"docs": docs, "queries": queries, "corpus": final, "report": report, "examples": examples}


def _quality_table(before: dict, after: dict) -> str:
    rows = []
    labels = [
        ("junk_mean", "средняя доля мусора"),
        ("junk_over_15", "разделов с мусором > 15%"),
        ("mojibake_docs", "разделов с mojibake"),
        ("replacement_docs", "разделов с символом �"),
        ("html_tags", "разделов с HTML-тегами"),
        ("shorter_than_40", "короче 40 символов"),
        ("word_len_outlier", "средняя длина слова вне 3–15"),
    ]
    for key, label in labels:
        left, right = before[key], after[key]
        if isinstance(left, float):
            rows.append([label, f"{left:.3f}", f"{right:.3f}"])
        else:
            rows.append([label, str(left), str(right)])
    return R.fmt_table(["эвристика", "было", "стало"], rows)


def _index_audit(corpus: list[dict]) -> str:
    """Следы разметки, битый текст и почти копии в том корпусе, который идёт в индекс."""
    import re

    tags = sum(bool(re.search(r"</?[a-zA-Z][^>]*>", doc["text"])) for doc in corpus)
    markdown = sum(bool(re.search(r"(^|\n)#{1,6}\s|\*\*", doc["text"])) for doc in corpus)
    broken = sum(("\ufffd" in doc["text"]) or ("Ð" in doc["text"]) for doc in corpus)
    short = sum(sum(ch.isalpha() for ch in doc["text"]) < 40 for doc in corpus)
    sets = [R.word_set(doc["text"]) for doc in corpus]
    near = 0
    for left in range(len(sets)):
        for right in range(left + 1, len(sets)):
            if R.jaccard(sets[left], sets[right]) >= 0.90:
                near += 1
    return (
        f"разделов {len(corpus)} | HTML-тегов {tags} | решёток и ** markdown {markdown} | "
        f"mojibake или � {broken} | короче 40 букв {short} | пар с Жаккаром ≥ 0.9: {near}"
    )


def _before_after(docs: list[dict], ids: tuple[int, ...]) -> str:
    blocks = []
    by_id = {int(doc["doc_id"]): doc for doc in docs}
    for doc_id in ids:
        doc = by_id[doc_id]
        cleaned = R.extract_text(doc)
        blocks.append(
            f"--- {doc_id} {doc['format']} «{doc['title']}» ---\n"
            f"мусор {R.junk_ratio(doc['raw']):.1%} → {R.junk_ratio(cleaned):.1%}, "
            f"длина {len(doc['raw'])} → {len(cleaned)}\n"
            f"БЫЛО: {doc['raw'][:280].replace(chr(10), ' ')}\n"
            f"СТАЛО: {cleaned[:280].replace(chr(10), ' ')}"
        )
    return "\n".join(blocks)


def stage2(corpus: list[dict], queries: list[dict], embedder):
    """Две нарезки, плотный поиск, выбор стратегии."""
    fixed = R.chunk_corpus(corpus, "fixed")
    structural = R.chunk_corpus(corpus, "structural")
    print("Фиксированное окно", R.FIXED_TOKENS, "overlap", R.FIXED_OVERLAP)
    print("Структурная нарезка, потолок", R.STRUCT_TOKENS)
    print(_chunk_table(R.chunk_stats(fixed), R.chunk_stats(structural)))
    longest = max(corpus, key=lambda doc: len(doc["text"]))
    print("\nСтык чанков на самом длинном разделе.")
    print("Фиксированное окно:")
    print(R.boundary_example(corpus, fixed, longest["doc_id"]))
    print("Структурная нарезка:")
    print(R.boundary_example(corpus, structural, longest["doc_id"]))
    query_vecs = R.embed_texts(embedder, [query["query"] for query in queries], R.E5_QUERY)
    fixed_vecs = R.embed_texts(embedder, [chunk["text"] for chunk in fixed], R.E5_PASSAGE)
    struct_vecs = R.embed_texts(embedder, [chunk["text"] for chunk in structural], R.E5_PASSAGE)
    fixed_rank = R.dense_rankings(query_vecs, fixed_vecs, R.FUSION_DEPTH)
    struct_rank = R.dense_rankings(query_vecs, struct_vecs, R.FUSION_DEPTH)
    fixed_rows = R.score_ranking(queries, fixed, fixed_rank)
    struct_rows = R.score_ranking(queries, structural, struct_rank)
    fixed_agg = R.aggregate(fixed_rows)
    struct_agg = R.aggregate(struct_rows)
    print("\nПлотный поиск, запросы с ответом в базе:")
    print(
        R.fmt_table(
            ["стратегия", "чанков", "precision@5", "recall@5", "MRR", "обрыв слова"],
            [
                ["fixed", R.chunk_stats(fixed)["n_chunks"], R.pct(fixed_agg["precision@5"]), R.pct(fixed_agg["recall@5"]), R.pct(fixed_agg["MRR"]), R.chunk_stats(fixed)["mid_word"]],
                ["structural", R.chunk_stats(structural)["n_chunks"], R.pct(struct_agg["precision@5"]), R.pct(struct_agg["recall@5"]), R.pct(struct_agg["MRR"]), R.chunk_stats(structural)["mid_word"]],
            ],
        )
    )
    chosen, reason = _choose_chunking(fixed_agg, struct_agg, R.chunk_stats(fixed), R.chunk_stats(structural))
    print("\nВыбор:", chosen)
    print(reason)
    chunks = structural if chosen == "structural" else fixed
    vectors = struct_vecs if chosen == "structural" else fixed_vecs
    return {
        "chosen": chosen,
        "reason": reason,
        "chunks": chunks,
        "vectors": vectors,
        "query_vecs": query_vecs,
        "fixed_agg": fixed_agg,
        "struct_agg": struct_agg,
        "fixed_stats": R.chunk_stats(fixed),
        "struct_stats": R.chunk_stats(structural),
    }


def _chunk_table(fixed: dict, structural: dict) -> str:
    rows = []
    for key, label in (
        ("n_chunks", "чанков"),
        ("median", "медиана токенов"),
        ("max", "максимум токенов"),
        ("short", "короче 40 токенов"),
        ("truncated", "не кончается на .?!"),
        ("mid_word", "обрыв слова"),
        ("multi_chunk_docs", "разделов из нескольких чанков"),
    ):
        rows.append([label, fixed[key], structural[key]])
    return R.fmt_table(["", "fixed", "structural"], rows)


def _choose_chunking(fixed_agg, struct_agg, fixed_stats, struct_stats) -> tuple[str, str]:
    """Recall решает, только если разрыв больше двух запросов. Иначе — целостность границ."""
    gap = struct_agg["recall@5"] - fixed_agg["recall@5"]
    if abs(gap) >= R.RECALL_TIE:
        winner = "structural" if gap > 0 else "fixed"
        reason = (
            f"recall@5 различается на {abs(gap):.3f}, это больше порога {R.RECALL_TIE:.3f} "
            f"(два запроса из {fixed_agg['n']}). Берём стратегию с большим recall."
        )
        return winner, reason
    if (struct_stats["mid_word"], struct_stats["truncated"]) <= (fixed_stats["mid_word"], fixed_stats["truncated"]):
        winner = "structural"
    else:
        winner = "fixed"
    reason = (
        f"Разрыв recall@5 равен {gap:+.3f} и не больше двух запросов, "
        "такой сдвиг на 56 запросах легко получить шумом. "
        "Решает целостность границы: меньше разрезанных слов и оборванных предложений. "
        f"Дальше в промпт пойдёт стратегия {winner}."
    )
    return winner, reason


def stage3(bundle, queries: list[dict]):
    """FAISS Flat, порог по плотному поиску, фильтр категории, baseline-метрики."""
    chunks, vectors, query_vecs = bundle["chunks"], bundle["vectors"], bundle["query_vecs"]
    index = R.build_faiss(vectors)
    numpy_top = R.dense_rankings(query_vecs[:1], vectors, 5)[0]
    _, faiss_top = R.faiss_search(index, query_vecs[0], 5)
    faiss_top = [int(item) for item in faiss_top]
    print("Проверка индекса: numpy", numpy_top, "FAISS", faiss_top, "совпало:", numpy_top == faiss_top)
    print(
        f"IndexFlatIP, размерность {vectors.shape[1]}, векторов {vectors.shape[0]}. "
        "Поиск точный. Примерно со 100 тысяч чанков, как в уроке про FAISS на MIRACL, "
        "имеет смысл сравнивать IVF или HNSW: там уже платят потерей соседей за скорость."
    )
    rankings = R.dense_rankings(query_vecs, vectors, R.FUSION_DEPTH)
    rows = R.score_ranking(queries, chunks, rankings)
    agg = R.aggregate(rows)
    print("\nBaseline, плотный поиск, без gap-запросов:")
    print(_metric_line(agg))
    print("Потолок precision@5:", R.pct(agg["precision_ceiling"]), "(среднее min(|R|, 5) / 5)")
    print("recall@K:", " ".join(f"{key}={R.pct(value)}" for key, value in agg["recall_curve"].items()))
    print("Срез recall@5 по типам:", {key: round(value, 3) for key, value in R.by_kind(rows, "recall@5").items()})
    demo = _category_demo(bundle, queries, vectors)
    print("\nФильтр категории «Подписка и оплата».")
    print(demo["text"])
    keep, gap = _dense_score_lists(queries, chunks, vectors, query_vecs, rankings)
    threshold = R.choose_threshold(keep, gap)
    print("\nРаспределение косинуса, по нему выбран порог.")
    print("Релевантный чанк в top-5:", _score_spread(keep))
    print("Лучший чанк на gap:", _score_spread(gap))
    print(
        f"Порог {threshold['threshold']:.3f}: на сетке он сохраняет не меньше чем лучший keep минус 0.02 "
        f"и среди таких порогов отсекает больше gap. "
        f"Доля найденных релевантных чанков не ниже порога: {threshold['keep_rate']:.3f}. "
        f"Доля gap, у которых лучший чанк ниже порога: {threshold['gap_block']:.3f}."
    )
    print(
        "В метриках recall@5 порог не участвует: это качество ранжирования top-5. "
        "Порог — ворота перед генерацией, чтобы не тащить в промпт слабый контекст."
    )
    return {
        "index": index,
        "rows": rows,
        "agg": agg,
        "rankings": rankings,
        "threshold": threshold,
        "demo": demo,
    }


def _score_spread(scores: list[float]) -> str:
    """Квантили сходства: по ним видно, пересекаются ли релевантные чанки и gap."""
    if not scores:
        return "нет оценок"
    arr = np.asarray(scores, dtype=float)
    p10, p50, p90 = np.percentile(arr, [10, 50, 90])
    return (
        f"n={len(scores)}  min={arr.min():.3f}  p10={p10:.3f}  "
        f"медиана={p50:.3f}  p90={p90:.3f}  max={arr.max():.3f}"
    )


def _metric_line(agg: dict) -> str:
    return (
        f"n={agg['n']}  precision@5={R.pct(agg['precision@5'])}  "
        f"recall@5={R.pct(agg['recall@5'])}  MRR={R.pct(agg['MRR'])}"
    )


def _category_demo(bundle, queries, vectors) -> dict:
    """Берёт запрос, у которого top-5 без фильтра смешивает категории."""
    target = "Подписка и оплата"
    picked = None
    for number, query in enumerate(queries):
        global_rank = R.dense_rankings(bundle["query_vecs"][number : number + 1], vectors, 5)[0]
        categories = {bundle["chunks"][index]["category"] for index in global_rank}
        if target in categories and len(categories) > 1:
            picked = (number, query, global_rank)
            break
    if picked is None:
        number, query = next(
            (n, q) for n, q in enumerate(queries) if q["relevant_docs"]
        )
        global_rank = R.dense_rankings(bundle["query_vecs"][number : number + 1], vectors, 5)[0]
        picked = (number, query, global_rank)
    number, query, global_rank = picked
    filtered = R.category_search(vectors, bundle["query_vecs"][number], bundle["chunks"], target, k=5)
    query_vec = bundle["query_vecs"][number]
    cosine = vectors @ query_vec
    global_lines = [
        (
            f"doc {bundle['chunks'][index]['doc_id']} | {float(cosine[index]):.3f} | "
            f"{bundle['chunks'][index]['category']} | {bundle['chunks'][index]['title']}"
        )
        for index in global_rank
    ]
    filtered_lines = [
        f"doc {hit['doc_id']} | {score:.3f} | {hit['category']} | {hit['title']}" for score, hit in filtered
    ]
    text = (
        f"Запрос: {query['query']}\n"
        f"Без фильтра: {global_lines}\n"
        f"Только «{target}»: {filtered_lines}"
    )
    return {"query": query["query"], "text": text}


def _dense_score_lists(queries, chunks, vectors, query_vecs, rankings):
    scores = query_vecs @ vectors.T
    keep, gap = [], []
    for number, query in enumerate(queries):
        order = rankings[number][:5]
        top = [
            {"doc_id": int(chunks[index]["doc_id"]), "score": float(scores[number, index])}
            for index in order
        ]
        if query["relevant_docs"]:
            keep.append(R.relevant_chunk_score(top, [int(item) for item in query["relevant_docs"]]))
        else:
            gap.append(R.top_score(top))
    return keep, gap


def stage4(bundle, baseline, queries):
    """Диагноз промахов и сравнение BM25, RRF и реранкера."""
    chunks = bundle["chunks"]
    vectors = bundle["vectors"]
    query_vecs = bundle["query_vecs"]
    dense_rows = baseline["rows"]
    bm25 = R.build_bm25(chunks)
    sparse = R.bm25_rankings(bm25, queries, R.FUSION_DEPTH)
    dense_deep = baseline["rankings"]
    sparse_rows = R.score_ranking(queries, chunks, {key: value[: R.RANK_DEPTH] for key, value in sparse.items()})
    # Для диагноза нужен ранг до 40, не до 20.
    dense_diag = R.score_ranking(queries, chunks, dense_deep, depth=R.FUSION_DEPTH)
    sparse_diag = R.score_ranking(queries, chunks, sparse, depth=R.FUSION_DEPTH)
    misses = R.diagnose_misses(dense_rows, dense_diag, sparse_diag)
    print(f"Запросов с recall@5 < 1 на baseline: {len(misses)} из {baseline['agg']['n']}")
    counts = Counter(note["diagnosis"] for miss in misses for note in miss["docs"])
    for label, count in counts.most_common():
        print(f"  {count:>3}  {label}")
    print("\nПримеры промахов:")
    for miss in misses[:4]:
        print(f"- [{miss['kind']}] {miss['query']}")
        for note in miss["docs"]:
            print(f"    doc {note['doc_id']}: плотный ранг {note['dense_rank']}, BM25 {note['bm25_rank']} — {note['diagnosis']}")
    fused = R.hybrid_rankings(dense_deep, sparse, R.FUSION_DEPTH)
    print("\nСчитаю cross-encoder: пул плотного поиска и пул RRF.")
    started = time.perf_counter()
    reranker = R.load_reranker()
    dense_hits = R.rerank_hits(reranker, queries, chunks, dense_deep, pool=R.RERANK_POOL)
    hits = R.rerank_hits(reranker, queries, chunks, fused, pool=R.RERANK_POOL)
    print(f"Два прогона реранкера: {time.perf_counter() - started:.1f} с")
    dense_rerank_rank = {
        number: [hit["chunk_id"] for hit in taken[: R.RANK_DEPTH]] for number, taken in dense_hits.items()
    }
    rerank_rank = {number: [hit["chunk_id"] for hit in taken[: R.RANK_DEPTH]] for number, taken in hits.items()}
    hybrid_rows = R.score_ranking(queries, chunks, {key: value[: R.RANK_DEPTH] for key, value in fused.items()})
    dense_rerank_rows = R.score_ranking(queries, chunks, dense_rerank_rank)
    rerank_rows = R.score_ranking(queries, chunks, rerank_rank)
    table = [
        ["dense", R.aggregate(dense_rows)],
        ["bm25", R.aggregate(sparse_rows)],
        ["hybrid RRF", R.aggregate(hybrid_rows)],
        ["dense + rerank", R.aggregate(dense_rerank_rows)],
        ["RRF + rerank", R.aggregate(rerank_rows)],
    ]
    print("\nДо → после, одни и те же запросы:")
    print(
        R.fmt_table(
            ["вариант", "precision@5", "recall@5", "MRR", "R@1", "R@20"],
            [
                [
                    name,
                    R.pct(agg["precision@5"]),
                    R.pct(agg["recall@5"]),
                    R.pct(agg["MRR"]),
                    R.pct(agg["recall_curve"]["1"]),
                    R.pct(agg["recall_curve"]["20"]),
                ]
                for name, agg in table
            ],
        )
    )
    dense_rerank_agg = R.aggregate(dense_rerank_rows)
    rerank_agg = R.aggregate(rerank_rows)
    # Реранкер нужен в обоих вариантах. BM25 окупается, только если RRF
    # поднимает recall заметнее, чем перестановка одного плотного списка.
    if rerank_agg["recall@5"] - dense_rerank_agg["recall@5"] >= R.RECALL_TIE:
        final_name = "RRF + rerank"
        final_hits = hits
        final_rows = rerank_rows
        final_reason = (
            "Пул RRF даёт recall@5 выше, чем реранкер поверх одного плотного поиска, "
            "и разрыв больше двух запросов. BM25 добавляет в пул чанки с кодами и названиями тарифов, "
            "которые плотный поиск ставит слишком низко."
        )
    else:
        final_name = "dense + rerank"
        final_hits = dense_hits
        final_rows = dense_rerank_rows
        final_reason = (
            "Реранкер поднимает recall и без BM25. Разница RRF против плотного пула "
            f"меньше двух запросов ({rerank_agg['recall@5'] - dense_rerank_agg['recall@5']:+.3f}), "
            "поэтому лишний индекс не окупается."
        )
    print("recall@5 по типам, dense → выбранный вариант:")
    left = R.by_kind(dense_rows, "recall@5")
    right = R.by_kind(final_rows, "recall@5")
    for kind in ("exact", "semantic", "multi"):
        print(f"  {kind}: {left.get(kind, 0):.3f} → {right.get(kind, 0):.3f}")
    boot = R.bootstrap_diff(
        [row["recall@5"] for row in dense_rows],
        [row["recall@5"] for row in final_rows],
    )
    print(
        f"Парный бутстрап recall@5, n={boot['n']}, 10000 перестановок, seed {R.SEED}: "
        f"разница {boot['delta']:+.3f}, 95% интервал [{boot['low']:+.3f}, {boot['high']:+.3f}]."
    )
    latency = _latency(queries, query_vecs, vectors, bm25, chunks, reranker)
    print(
        f"Медиана задержки на {latency['n']} запросах: "
        f"плотный поиск {latency['dense_ms']:.1f} мс, "
        f"гибрид с реранкером {latency['final_ms']:.1f} мс. "
        "Цена — вторая модель и около двух секунд на запрос на этом Mac. "
        "Для пилота поддержки это терпимо, для подсказок в строке поиска — нет."
    )
    keep, gap_scores = [], []
    for number, query in enumerate(queries):
        taken = final_hits[number][: R.PROMPT_K]
        if query["relevant_docs"]:
            keep.append(R.relevant_chunk_score(taken, [int(item) for item in query["relevant_docs"]]))
        else:
            gap_scores.append(R.top_score(taken))
    positive = [score for score in keep if score > 0]
    print(
        "Логиты реранкера. Релевантный чанк в top-5: "
        f"p10={np.quantile(positive, 0.1):.2f}, медиана={np.median(positive):.2f}, "
        f"p90={np.quantile(positive, 0.9):.2f}."
    )
    print(
        "Лучший чанк на gap: "
        f"p10={np.quantile(gap_scores, 0.1):.2f}, медиана={np.median(gap_scores):.2f}, "
        f"p90={np.quantile(gap_scores, 0.9):.2f}."
    )
    threshold = R.choose_threshold(keep, gap_scores)
    if threshold["gap_block"] < 0.2:
        threshold["applied"] = None
        print(
            f"Формальный порог {threshold['threshold']:.3f} почти не отделяет gap "
            f"(отсекается {threshold['gap_block']:.0%} таких запросов) и не режет найденные ответы. "
            "Шкалы пересекаются: жёсткий порог здесь не работает. "
            "В промпт идут top-5, отказ поручен инструкции модели."
        )
    else:
        threshold["applied"] = threshold["threshold"]
        print(
            "Порог логита перед генерацией:",
            f"{threshold['applied']:.3f}.",
            f"Релевантные попадания сохраняются в {threshold['keep_rate']:.3f} случаев,",
            f"лучший чанк gap ниже порога в {threshold['gap_block']:.3f} случаев.",
        )
    print("Дальше в генерацию идёт", final_name + ".", final_reason)
    print(
        "HyDE и query expansion локальной моделью 1.5B не включал: в уроке оба приёма на такой модели "
        "recall снизили, потому что модель дописывает факты, которых в запросе не было."
    )
    return {
        "bm25": bm25,
        "reranker": reranker,
        "hits": final_hits,
        "final_name": final_name,
        "final_reason": final_reason,
        "dense_rows": dense_rows,
        "rerank_rows": final_rows,
        "hybrid_agg": R.aggregate(hybrid_rows),
        "dense_rerank_agg": dense_rerank_agg,
        "rerank_agg": R.aggregate(final_rows),
        "bm25_agg": R.aggregate(sparse_rows),
        "bootstrap": boot,
        "latency": latency,
        "threshold": threshold,
        "misses": misses,
        "by_kind_before": left,
        "by_kind_after": right,
    }


def _latency(queries, query_vecs, vectors, bm25, chunks, reranker) -> dict:
    sample = [number for number, query in enumerate(queries) if query["relevant_docs"]][:12]
    dense_ms = []
    final_ms = []
    for number in sample:
        query = queries[number]["query"]
        started = time.perf_counter()
        _ = np.argsort(-(query_vecs[number] @ vectors.T))[: R.FUSION_DEPTH]
        dense_ms.append((time.perf_counter() - started) * 1000)
        started = time.perf_counter()
        _retrieve_one(query, query_vecs[number], vectors, bm25, chunks, reranker, threshold=None)
        final_ms.append((time.perf_counter() - started) * 1000)
    return {
        "n": len(sample),
        "dense_ms": float(np.median(dense_ms)),
        "final_ms": float(np.median(final_ms)),
    }


def _retrieve_one(query, query_vec, vectors, bm25, chunks, reranker, threshold):
    dense_idx = [int(index) for index in np.argsort(-(query_vec @ vectors.T))[: R.FUSION_DEPTH]]
    sparse_scores = np.asarray(bm25.get_scores(R.tokenize(query)))
    sparse_idx = [int(index) for index in np.argsort(-sparse_scores)[: R.FUSION_DEPTH]]
    fused = R.rrf_fuse([dense_idx, sparse_idx], depth=R.RERANK_POOL)
    pairs = [(query, chunks[index]["text"]) for index in fused]
    scores = np.asarray(reranker.predict(pairs, batch_size=16), dtype="float64")
    order = np.argsort(-scores)
    hits = []
    for position in order[: R.PROMPT_K]:
        score = float(scores[int(position)])
        if threshold is not None and score < threshold:
            continue
        chunk = chunks[fused[int(position)]]
        hits.append(
            {
                "chunk_id": fused[int(position)],
                "doc_id": int(chunk["doc_id"]),
                "title": chunk["title"],
                "category": chunk["category"],
                "text": chunk["text"],
                "score": score,
            }
        )
    return hits


def retrieve_for_generation(query, number, bundle, stage4_result):
    """Выдача в промпт: top-5 реранкера, чанки ниже порога отброшены."""
    return _retrieve_one(
        query,
        bundle["query_vecs"][number],
        bundle["vectors"],
        stage4_result["bm25"],
        bundle["chunks"],
        stage4_result["reranker"],
        threshold=stage4_result["threshold"]["threshold"],
    )


def hits_from_stage(number: int, stage4_result, threshold: float | None) -> list[dict]:
    """Берёт уже посчитанный реранкер, без второго прогона модели."""
    taken = []
    for hit in stage4_result["hits"][number][: R.PROMPT_K]:
        if threshold is not None and hit["score"] < threshold:
            continue
        taken.append(hit)
    return taken


def stage5(bundle, improved, queries, generator):
    """Четыре показательных ответа: exact, semantic, multi, gap."""
    shown = []
    wanted = ["exact", "semantic", "multi", "gap"]
    used = set()
    for kind in wanted:
        for number, query in enumerate(queries):
            if query["kind"] == kind and number not in used:
                used.add(number)
                hits = hits_from_stage(number, improved, improved["threshold"]["applied"])
                answer = generator(R.build_messages(query["query"], hits), max_tokens=180)
                shown.append({"kind": kind, "query": query, "hits": hits, "answer": answer})
                break
    for item in shown:
        titles = [hit["title"] for hit in item["hits"]] or ["(контекст пуст)"]
        print(f"\n[{item['kind']}] {item['query']['query']}")
        print("Контекст:", "; ".join(titles))
        print("Эталон:", item["query"]["gold"])
        print("Ответ:", item["answer"])
    return shown


def stage6(bundle, improved, queries, corpus, generator):
    """Полный прогон судьи, золотой контекст и вердикт по цифрам."""
    prompt_hits = [
        hits_from_stage(number, improved, improved["threshold"]["applied"]) for number in range(len(queries))
    ]
    fingerprint = _fingerprint(queries, prompt_hits)
    cache = R.load_json("judgements.json")
    if (
        cache
        and cache.get("stamp") == PIPELINE_STAMP + "|" + R.PROMPT_VERSION
        and cache.get("fingerprint") == fingerprint
    ):
        records = cache["records"]
        print(f"Судья и ответы прочитаны из artifacts/judgements.json, записей: {len(records)}")
    else:
        records = _judge_all(bundle, improved, queries, corpus, generator)
        R.save_json("judgements.json", {"stamp": PIPELINE_STAMP, "records": records})
        _write_stamp()
    profile = _profile(records, improved)
    print(profile["text"])
    return {"records": records, "profile": profile}


def _judge_all(bundle, improved, queries, corpus, generator) -> list[dict]:
    by_id = {doc["doc_id"]: doc for doc in corpus}
    records = []
    threshold = improved["threshold"]["applied"]
    total = len(queries)
    for number, query in enumerate(queries):
        hits = hits_from_stage(number, improved, threshold)
        answer = generator(R.build_messages(query["query"], hits), max_tokens=180)
        faith = _ask_judge(generator, R.JUDGE_FAITH, _faith_user(hits, answer), binary=False)
        relev = _ask_judge(generator, R.JUDGE_REL, _rel_user(query["query"], answer), binary=False)
        correct = _ask_judge(generator, R.JUDGE_CORRECT, _correct_user(query["gold"], answer), binary=True)
        if query["relevant_docs"]:
            gold_hits = [
                {
                    "title": by_id[int(doc_id)]["title"],
                    "category": by_id[int(doc_id)]["category"],
                    "text": by_id[int(doc_id)]["title"] + "\n" + by_id[int(doc_id)]["text"],
                    "score": 1.0,
                    "doc_id": int(doc_id),
                }
                for doc_id in query["relevant_docs"]
                if int(doc_id) in by_id
            ]
        else:
            gold_hits = []
        gold_answer = generator(R.build_messages(query["query"], gold_hits), max_tokens=180)
        gold_correct = _ask_judge(
            generator, R.JUDGE_CORRECT, _correct_user(query["gold"], gold_answer), binary=True
        )
        found_docs = []
        for hit in hits:
            if hit["doc_id"] not in found_docs:
                found_docs.append(hit["doc_id"])
        records.append(
            {
                "query": query["query"],
                "kind": query["kind"],
                "gold": query["gold"],
                "relevant": [int(item) for item in query["relevant_docs"]],
                "found_docs": found_docs,
                "titles": [hit["title"] for hit in hits],
                "context": "\n\n".join(hit["text"][:700] for hit in hits),
                "answer": answer,
                "refusal": R.is_refusal(answer),
                "faithfulness": faith,
                "relevance": relev,
                "correctness": correct,
                "gold_answer": gold_answer,
                "gold_correctness": gold_correct,
                "gold_refusal": R.is_refusal(gold_answer),
            }
        )
        if (number + 1) % 5 == 0 or number + 1 == total:
            print(f"  генерация и судья: {number + 1}/{total}")
    return records


def _ask_judge(generator, system: str, user: str, binary: bool) -> int | None:
    text = generator(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        max_tokens=16,
    )
    return R.parse_score(text, binary=binary)


def _faith_user(hits, answer: str) -> str:
    context = "\n\n".join(hit["text"][:700] for hit in hits) or "(пусто)"
    return f"Фрагменты:\n{context}\n\nОтвет: {answer}"


def _rel_user(query: str, answer: str) -> str:
    return f"Вопрос: {query}\n\nОтвет: {answer}"


def _correct_user(gold: str, answer: str) -> str:
    return f"Эталон: {gold}\n\nОтвет: {answer}"


def _profile(records: list[dict], improved) -> dict:
    def mean(field, subset):
        values = [row[field] for row in subset if row[field] is not None]
        return float(np.mean(values)) if values else float("nan")

    answered = [row for row in records if row["kind"] != "gap"]
    gaps = [row for row in records if row["kind"] == "gap"]
    lines = []
    lines.append("Сводный профиль.")
    lines.append(
        "Поиск (без gap): "
        + _metric_line(improved["rerank_agg"])
    )
    lines.append(
        "Генерация, все 66: "
        f"faithfulness={mean('faithfulness', records):.3f}  "
        f"answer relevance={mean('relevance', records):.3f}  "
        f"correctness={mean('correctness', records):.3f}"
    )
    lines.append(
        "Correctness по типам: "
        + ", ".join(
            f"{kind}={mean('correctness', [row for row in records if row['kind']==kind]):.3f}"
            for kind in ("exact", "semantic", "multi", "gap")
        )
    )
    lines.append(
        f"Gap: отказ фразой «{R.REFUSAL}» в {sum(row['refusal'] for row in gaps)}/{len(gaps)}. "
        f"На вопросах с ответом в базе ложный отказ: "
        f"{sum(row['refusal'] for row in answered)}/{len(answered)}."
    )
    lines.append(
        f"Correctness на золотом контексте: {mean('gold_correctness', records):.3f} "
        f"против {mean('correctness', records):.3f} на найденном."
    )
    lines.append("Худшие ответы (correctness = 0):")
    worst = [row for row in records if row["correctness"] == 0]
    for row in worst[:8]:
        lines.append(
            f"- [{row['kind']}] {row['query']}\n"
            f"  эталон: {row['gold']}\n"
            f"  ответ: {row['answer']}\n"
            f"  контекст: {row['titles'] or '(пусто)'}"
        )
    text = "\n".join(lines)
    return {
        "text": text,
        "faithfulness": mean("faithfulness", records),
        "relevance": mean("relevance", records),
        "correctness": mean("correctness", records),
        "gold_correctness": mean("gold_correctness", records),
        "gap_refusal": sum(row["refusal"] for row in gaps) / max(len(gaps), 1),
        "false_refusal": sum(row["refusal"] for row in answered) / max(len(answered), 1),
        "correct_by_kind": {
            kind: mean("correctness", [row for row in records if row["kind"] == kind])
            for kind in ("exact", "semantic", "multi", "gap")
        },
        "n_wrong": len(worst),
    }


def run_retrieval():
    """Этапы 1–4. Модель ответов ещё не грузится."""
    R.set_seed()
    first = stage1()
    print("\n" + "=" * 20 + " ЭТАП 2 " + "=" * 20)
    embedder = R.load_embedder()
    second = stage2(first["corpus"], first["queries"], embedder)
    print("\n" + "=" * 20 + " ЭТАП 3 " + "=" * 20)
    third = stage3(second, first["queries"])
    print("\n" + "=" * 20 + " ЭТАП 4 " + "=" * 20)
    fourth = stage4(second, third, first["queries"])
    return first, second, third, fourth


def dump_gen_input(first, fourth) -> None:
    """Сохраняет контексты для генерации, чтобы языковая модель грузилась отдельно.

    Эмбеддер и реранкер вместе с Qwen не помещаются в память. Файл читает
    следующий процесс, в котором живёт только генератор.
    """
    queries = first["queries"]
    prompt_hits = []
    for number, _query in enumerate(queries):
        prompt_hits.append(hits_from_stage(number, fourth, fourth["threshold"]["applied"]))
    payload = {
        "stamp": PIPELINE_STAMP,
        "fingerprint": _fingerprint(queries, prompt_hits),
        "queries": queries,
        "corpus": [
            {"doc_id": doc["doc_id"], "title": doc["title"], "category": doc["category"], "text": doc["text"]}
            for doc in first["corpus"]
        ],
        "hits": [
            [
                {
                    "doc_id": hit["doc_id"],
                    "title": hit["title"],
                    "category": hit["category"],
                    "text": hit["text"],
                    "score": hit["score"],
                }
                for hit in taken
            ]
            for taken in prompt_hits
        ],
        "final_name": fourth["final_name"],
        "rerank_agg": _plain(fourth["rerank_agg"]),
        "bootstrap": _plain(fourth["bootstrap"]),
        "by_kind_before": _plain(fourth["by_kind_before"]),
        "by_kind_after": _plain(fourth["by_kind_after"]),
    }
    R.save_json("gen_input.json", payload)
    print(f"Контексты для генерации: artifacts/gen_input.json, отпечаток {payload['fingerprint']}")


def _fingerprint(queries, hits) -> str:
    import hashlib

    lines = []
    for query, taken in zip(queries, hits):
        titles = "|".join(hit["title"] for hit in taken)
        lines.append(query["query"] + "\n" + titles)
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()[:16]


def _plain(value):
    """numpy-числа в обычные, чтобы json их записал."""
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    return value


def run_generation(first, second, fourth):
    """Этапы 5 и 6. Модель ответов грузится один раз."""
    print("\n" + "=" * 20 + " ЭТАП 5 " + "=" * 20)
    generator = R.LocalGenerator()
    stage5(second, fourth, first["queries"], generator)
    if os.environ.get("STOP_BEFORE_JUDGE") == "1":
        return None
    print("\n" + "=" * 20 + " ЭТАП 6 " + "=" * 20)
    return stage6(second, fourth, first["queries"], first["corpus"], generator)


if __name__ == "__main__":
    first, second, third, fourth = run_retrieval()
    dump_gen_input(first, fourth)
    if os.environ.get("STOP_BEFORE_JUDGE") == "1":
        raise SystemExit(0)
    run_generation(first, second, fourth)
