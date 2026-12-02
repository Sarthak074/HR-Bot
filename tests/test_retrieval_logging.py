import logging

from app import main
from app.config import settings


class StubRetriever:
    def search(self, question):
        return [
            {
                "text": "Selected leave policy passage.",
                "metadata": {
                    "filename": "01_leave_policy.pdf",
                    "page": 1,
                    "section": "Annual Leave",
                    "chunk_index": 0,
                },
                "chunk_id": 0,
                "vector_rank": 1,
                "keyword_rank": 1,
                "vector_score": 0.8,
                "bm25_score": 1.0,
                "fusion_score": 0.04,
            },
            {
                "text": "Rejected conduct passage.",
                "metadata": {
                    "filename": "03_code_of_conduct.pdf",
                    "page": 2,
                    "section": "Conduct",
                    "chunk_index": 1,
                },
                "chunk_id": 1,
                "vector_rank": 2,
                "keyword_rank": 2,
                "vector_score": 0.1,
                "bm25_score": 0.0,
                "fusion_score": 0.03,
            },
        ]


def test_retrieval_log_identifies_candidates_and_selected_chunks(monkeypatch, caplog):
    monkeypatch.setattr(main, "retriever", StubRetriever())
    monkeypatch.setattr(settings, "similarity_threshold", 0.32)

    caplog.handler.setLevel(logging.INFO)
    main.logger.addHandler(caplog.handler)
    try:
        selected = main._relevant_evidence("How much annual leave?", "test-request", "/api/ask")
    finally:
        main.logger.removeHandler(caplog.handler)

    trace = next(record.getMessage() for record in caplog.records if "RAG RETRIEVAL" in record.getMessage())

    assert len(selected) == 1
    assert "Question: How much annual leave?" in trace
    assert "Chunks retrieved: 2 | Selected for answer: 1" in trace
    assert "[USED] Retrieval #1 | Chunk ID 0" in trace
    assert "[NOT USED] Retrieval #2 | Chunk ID 1" in trace
    assert "Selected leave policy passage." in trace
    assert "Rejected conduct passage." in trace
    assert "\033[" not in trace


def test_retrieval_log_uses_semantic_terminal_colors():
    message = (
        "RAG RETRIEVAL | Request test\n"
        "[USED] Retrieval #1\n"
        "[NOT USED] Retrieval #2\n"
        "Filter checks: vector PASS; BM25 FAIL; policy file REJECTED"
    )

    colored = main._colorize_rag_log(message, enabled=True)

    assert "\033[1;36mRAG RETRIEVAL" in colored
    assert "\033[1;32m[USED]" in colored
    assert "\033[1;33m[NOT USED]" in colored
    assert "\033[32mPASS\033[0m" in colored
    assert "\033[31mFAIL\033[0m" in colored
    assert "\033[31mREJECTED\033[0m" in colored
