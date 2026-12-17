"""
Answer cache: the same question about the same, unchanged documents is answered from
storage instantly instead of running retrieval and the LLM again (~20-30 s on CPU).

    keys.py      question normalisation + fingerprints of the documents and the pipeline
    store.py     data/users/<user_id>/cache/answers.sqlite3 (one SQLite file per user)
    service.py   probe_main / probe_document -> hit, or save() after a miss; HIT/MISS logs

Wired into modules/rag.answer_question and answer_question_for_document, in front of
the IndicBERT stage, translation, retrieval and the LLM. ANSWER_CACHE_ENABLED=0 turns
it off.
"""
