# RAG-ассистент поддержки «Фильмоскоп»

Ноутбук `filmoskop_rag.ipynb` проходит шесть этапов проекта: очистка корпуса, чанкинг, FAISS, улучшение поиска, генерация и оценка.

Функции лежат в `raglib.py`, сценарий этапов — в `analysis.py`. Генерация вынесена в `generate_answers.py`: на этой машине длинный промпт роняет MPS, поэтому ответы пишет Qwen2.5-1.5B на CPU (`RAG_LLM_DEVICE=cpu`), а эмбеддер и реранкер остаются на MPS.

Окружение лежит в `.venv` этой папки:

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m ipykernel install --user --name filmoskop-rag --display-name "Фильмоскоп RAG"
```

В Jupyter для ноутбука выберите ядро «Фильмоскоп RAG».

Запуск:

```bash
export OMP_NUM_THREADS=8 RAG_LLM_DEVICE=cpu
.venv/bin/python analysis.py
.venv/bin/python generate_answers.py
```

Ноутбук при повторном запуске читает `artifacts/judgements.json`, если отпечаток контекстов совпал.
