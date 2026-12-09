"""Генерация и судья в отдельном процессе: в памяти только Qwen.

Читает artifacts/gen_input.json, пишет artifacts/judgements.json.
Повторный запуск продолжает с последнего сохранённого запроса.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.0")

import analysis as A
import raglib as R


def main() -> None:
    R.set_seed()
    payload = R.load_json("gen_input.json")
    if not payload:
        raise SystemExit("нет artifacts/gen_input.json, сначала нужен поиск")
    queries = payload["queries"]
    hits = payload["hits"]
    corpus = {int(doc["doc_id"]): doc for doc in payload["corpus"]}
    cache = R.load_json("judgements.json") or {}
    records = cache.get("records") or []
    stamp = A.PIPELINE_STAMP + "|" + R.PROMPT_VERSION
    if cache.get("fingerprint") != payload["fingerprint"] or cache.get("stamp") != stamp:
        records = []
    generator = R.LocalGenerator()
    total = len(queries)
    for number in range(len(records), total):
        query = queries[number]
        taken = hits[number]
        answer = generator(R.build_messages(query["query"], taken), max_tokens=160)
        faith = A._ask_judge(generator, R.JUDGE_FAITH, A._faith_user(taken, answer), binary=False)
        relev = A._ask_judge(generator, R.JUDGE_REL, A._rel_user(query["query"], answer), binary=False)
        correct = A._ask_judge(generator, R.JUDGE_CORRECT, A._correct_user(query["gold"], answer), binary=True)
        if query["relevant_docs"]:
            gold_hits = [
                {
                    "title": corpus[int(doc_id)]["title"],
                    "category": corpus[int(doc_id)]["category"],
                    "text": corpus[int(doc_id)]["title"] + "\n" + corpus[int(doc_id)]["text"],
                    "score": 1.0,
                    "doc_id": int(doc_id),
                }
                for doc_id in query["relevant_docs"]
                if int(doc_id) in corpus
            ]
        else:
            gold_hits = []
        gold_answer = generator(R.build_messages(query["query"], gold_hits), max_tokens=160)
        gold_correct = A._ask_judge(
            generator, R.JUDGE_CORRECT, A._correct_user(query["gold"], gold_answer), binary=True
        )
        found_docs = []
        for hit in taken:
            if hit["doc_id"] not in found_docs:
                found_docs.append(hit["doc_id"])
        records.append(
            {
                "query": query["query"],
                "kind": query["kind"],
                "gold": query["gold"],
                "relevant": [int(item) for item in query["relevant_docs"]],
                "found_docs": found_docs,
                "titles": [hit["title"] for hit in taken],
                "context": "\n\n".join(hit["text"][:700] for hit in taken),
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
        R.save_json(
            "judgements.json",
            {
                "stamp": stamp,
                "fingerprint": payload["fingerprint"],
                "records": records,
            },
        )
        if (number + 1) % 3 == 0 or number + 1 == total:
            print(f"  {number + 1}/{total}", flush=True)
    profile = A._profile(records, {"rerank_agg": payload["rerank_agg"]})
    print(profile["text"])
    R.save_json("profile.json", {key: value for key, value in profile.items() if key != "text"})


if __name__ == "__main__":
    main()
