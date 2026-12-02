import json
import logging
import os
import re
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import uvicorn
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from openai import OpenAIError

from app.answer import UNAVAILABLE, llm_answer, stream_llm_answer
from app.config import settings
from app.indexer import build_index
from app.retriever import HybridRetriever
from app.schemas import AskRequest, AskResponse, Source, TokenUsage

retriever: HybridRetriever | None = None
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
logger.propagate = False


def _terminal_supports_color() -> bool:
    return (
        sys.stderr.isatty()
        and "NO_COLOR" not in os.environ
        and os.environ.get("TERM") != "dumb"
    )


def _colorize_rag_log(message: str, enabled: bool) -> str:
    if not enabled:
        return message

    def paint(text: str, code: str) -> str:
        return f"\033[{code}m{text}\033[0m"

    colored_lines = []
    for line in message.splitlines():
        if "RAG RETRIEVAL |" in line:
            line = paint(line, "1;36")
        elif "RAG ANSWER |" in line:
            line = paint(line, "1;35")
        elif "[USED]" in line:
            line = paint(line, "1;32")
        elif "[NOT USED]" in line:
            line = paint(line, "1;33")
        elif "Filter checks:" in line:
            line = re.sub(
                r"\b(PASS|ALLOWED)\b",
                lambda match: paint(match.group(), "32"),
                line,
            )
            line = re.sub(
                r"\b(REJECTED|FAIL)\b",
                lambda match: paint(match.group(), "31"),
                line,
            )
        elif "Retriever available:" in line:
            line = paint(line, "32" if line.endswith("yes") else "31")
        elif "Chunks retrieved:" in line or "Question:" in line:
            line = paint(line, "36")
        elif "Source:" in line or "Scores:" in line or "Provider:" in line:
            line = paint(line, "94")
        elif "Tokens:" in line or "Generation time:" in line:
            line = paint(line, "35")
        elif "Retrieval time:" in line or "Answer length:" in line:
            line = paint(line, "34")
        elif "Chunk text:" in line:
            line = paint(line, "2")
        elif "=" * 20 in line or "-" * 20 in line:
            line = paint(line, "2")
        colored_lines.append(line)
    return "\n".join(colored_lines)


class _RagLogFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return _colorize_rag_log(super().format(record), _terminal_supports_color())


if not logger.handlers:
    log_handler = logging.StreamHandler()
    log_handler.setFormatter(_RagLogFormatter("%(levelname)s: %(name)s: %(message)s"))
    logger.addHandler(log_handler)


@asynccontextmanager
async def lifespan(_: FastAPI):
    global retriever
    index_file = Path(settings.indexes_dir) / "policies.faiss"
    if index_file.exists():
        try:
            retriever = HybridRetriever()
        except Exception:
            retriever = None
    yield


app = FastAPI(title=settings.app_name, version="1.0.0", lifespan=lifespan)


@app.get("/api/health")
def health():
    return {"status": "ok", "index_loaded": retriever is not None}


def _conversational_response(question: str) -> AskResponse | None:
    conversational = question.strip().lower()
    greetings = {"hi", "hello", "hey", "good morning", "good afternoon", "good evening", "how are you", "how's it going", "what's up", "greetings", "salutations", "yo", "hiya", "sup"}
    if conversational in greetings:
        return AskResponse(
            answer="Hello! I'm the HR Policy Assistant. I can answer questions about company HR policies such as leave, benefits, code of conduct, and remote work. What would you like to know?",
            sources=[],
            policy_found=True,
        )

    if conversational.startswith(("what can you do", "who are you", "what is your purpose")):
        return AskResponse(
            answer="I answer questions using the indexed company HR policy documents, including leave, benefits, conduct, performance, and remote work policies.",
            sources=[],
            policy_found=True,
        )

    return None


def _relevant_evidence(question: str, request_id: str, endpoint: str) -> list[dict]:
    started_at = perf_counter()
    if retriever is None:
        _log_retrieval_trace({
            "request_id": request_id,
            "endpoint": endpoint,
            "question": question,
            "retriever_available": False,
            "retrieved_count": 0,
            "selected_count": 0,
            "elapsed_ms": round((perf_counter() - started_at) * 1000, 2),
        })
        return []

    evidence = retriever.search(question)
    conversational = question.strip().lower()
    leave_terms = {"leave", "leaves", "sick", "casual", "annual", "maternity", "paternity", "absence", "holiday", "holidays"}
    leave_query = bool(set(conversational.replace("-", " ").split()) & leave_terms)
    keyword_threshold = 0.35 if leave_query else 0.5
    traces = []
    selected = []
    for rank, item in enumerate(evidence, start=1):
        vector_passed = item["vector_score"] >= settings.similarity_threshold
        keyword_passed = item["bm25_score"] > keyword_threshold
        filename_allowed = not leave_query or item["metadata"]["filename"] == "01_leave_policy.pdf"
        used = (vector_passed or keyword_passed) and filename_allowed
        if used:
            selected.append(item)
        traces.append({
            "retrieval_rank": rank,
            "chunk_id": item.get("chunk_id", item["metadata"].get("chunk_index")),
            "vector_rank": item.get("vector_rank"),
            "keyword_rank": item.get("keyword_rank"),
            "vector_score": item["vector_score"],
            "bm25_score": item["bm25_score"],
            "fusion_score": item["fusion_score"],
            "thresholds": {
                "vector": settings.similarity_threshold,
                "keyword": keyword_threshold,
            },
            "filter": {
                "vector_passed": vector_passed,
                "keyword_passed": keyword_passed,
                "filename_allowed": filename_allowed,
            },
            "used_for_answer": used,
            "metadata": item["metadata"],
            "text": item["text"],
        })

    _log_retrieval_trace({
        "request_id": request_id,
        "endpoint": endpoint,
        "question": question,
        "retriever_available": True,
        "retrieved_count": len(evidence),
        "selected_count": len(selected),
        "elapsed_ms": round((perf_counter() - started_at) * 1000, 2),
        "chunks": traces,
    })
    return selected


def _sources_for(evidence: list[dict]) -> list[Source]:
    return [
        Source(
            title=item["metadata"].get("title", "HR Policy"),
            filename=item["metadata"]["filename"],
            page=item["metadata"]["page"],
            section=item["metadata"]["section"],
        )
        for item in evidence[:5]
    ]


def _sse_event(event: dict) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


def _log_retrieval_trace(trace: dict) -> None:
    lines = [
        "",
        "=" * 88,
        f"RAG RETRIEVAL | Request {trace['request_id']} | {trace['endpoint']}",
        f"Question: {trace['question']}",
        f"Retriever available: {'yes' if trace['retriever_available'] else 'no'}",
        f"Chunks retrieved: {trace['retrieved_count']} | Selected for answer: {trace['selected_count']}",
    ]
    if "elapsed_ms" in trace:
        lines.append(f"Retrieval time: {trace['elapsed_ms']:.2f} ms")

    for chunk in trace.get("chunks", []):
        state = "USED" if chunk["used_for_answer"] else "NOT USED"
        metadata = chunk["metadata"]
        lines.extend([
            "-" * 88,
            f"[{state}] Retrieval #{chunk['retrieval_rank']} | Chunk ID {chunk['chunk_id']}",
            (
                f"Source: {metadata.get('filename', 'unknown')} | "
                f"Page {metadata.get('page', '?')} | Section: {metadata.get('section', 'unknown')}"
            ),
            (
                f"Ranks: vector={chunk['vector_rank'] or '-'}, keyword={chunk['keyword_rank'] or '-'} | "
                f"Scores: vector={chunk['vector_score']:.4f}, BM25={chunk['bm25_score']:.4f}, "
                f"RRF={chunk['fusion_score']:.4f}"
            ),
            (
                f"Filter checks: vector {'PASS' if chunk['filter']['vector_passed'] else 'FAIL'} "
                f"({chunk['vector_score']:.4f} vs {chunk['thresholds']['vector']:.4f}); "
                f"BM25 {'PASS' if chunk['filter']['keyword_passed'] else 'FAIL'} "
                f"({chunk['bm25_score']:.4f} vs {chunk['thresholds']['keyword']:.4f}); "
                f"policy file {'ALLOWED' if chunk['filter']['filename_allowed'] else 'REJECTED'}"
            ),
            "Chunk text:",
            chunk["text"],
        ])

    lines.extend(["=" * 88, ""])
    logger.info("%s", "\n".join(lines))


def _log_answer(details: dict) -> None:
    usage = details.get("usage", {})
    lines = [
        "",
        "-" * 88,
        f"RAG ANSWER | Request {details['request_id']} | {details['endpoint']}",
        f"Provider: {details['provider']}",
        f"Chunks used: {', '.join(map(str, details['selected_chunk_ids'])) or 'none'}",
    ]
    if "answer_characters" in details:
        lines.append(f"Answer length: {details['answer_characters']} characters")
    if usage:
        lines.append(
            "Tokens: "
            f"prompt={usage.get('prompt_tokens', 0)}, "
            f"completion={usage.get('completion_tokens', 0)}, "
            f"total={usage.get('total_tokens', 0)}"
        )
    if "generation_elapsed_ms" in details:
        lines.append(f"Generation time: {details['generation_elapsed_ms']:.2f} ms")
    lines.extend(["-" * 88, ""])
    logger.info("%s", "\n".join(lines))


@app.post("/api/ask", response_model=AskResponse)
def ask(request: AskRequest):
    request_id = uuid4().hex[:12]
    conversational_response = _conversational_response(request.question)
    if conversational_response is not None:
        logger.info(
            "RAG request %s | /api/ask | Conversational response; retrieval skipped | Question: %s",
            request_id,
            request.question,
        )
        return conversational_response

    relevant = _relevant_evidence(request.question, request_id, "/api/ask")
    if not relevant:
        return AskResponse(answer=UNAVAILABLE, sources=[], policy_found=False)

    generation_started = perf_counter()
    answer, usage = llm_answer(request.question, relevant)
    _log_answer({
        "request_id": request_id,
        "endpoint": "/api/ask",
        "provider": settings.llm_provider,
        "selected_chunk_ids": [item.get("chunk_id", item["metadata"].get("chunk_index")) for item in relevant],
        "answer_characters": len(answer),
        "usage": usage,
        "generation_elapsed_ms": round((perf_counter() - generation_started) * 1000, 2),
    })
    return AskResponse(answer=answer, sources=_sources_for(relevant), policy_found=True, usage=TokenUsage(**usage))


@app.post("/api/ask/stream")
def ask_stream(request: AskRequest):
    request_id = uuid4().hex[:12]

    def generate_events():
        conversational_response = _conversational_response(request.question)
        if conversational_response is not None:
            response = conversational_response
            logger.info(
                "RAG request %s | /api/ask/stream | Conversational response; retrieval skipped | Question: %s",
                request_id,
                request.question,
            )
            yield _sse_event({
                "type": "metadata",
                "sources": [],
                "policy_found": response.policy_found,
            })
            yield _sse_event({"type": "token", "text": response.answer})
            yield _sse_event({"type": "usage", "usage": response.usage.model_dump()})
            yield _sse_event({"type": "done"})
            return

        relevant = _relevant_evidence(request.question, request_id, "/api/ask/stream")
        if not relevant:
            yield _sse_event({"type": "metadata", "sources": [], "policy_found": False})
            yield _sse_event({"type": "token", "text": UNAVAILABLE})
            yield _sse_event({"type": "usage", "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}})
            yield _sse_event({"type": "done"})
            return

        sources = _sources_for(relevant)
        yield _sse_event({
            "type": "metadata",
            "sources": [source.model_dump() for source in sources],
            "policy_found": True,
        })
        try:
            generation_started = perf_counter()
            for event in stream_llm_answer(request.question, relevant):
                if event["type"] == "usage":
                    _log_answer({
                        "request_id": request_id,
                        "endpoint": "/api/ask/stream",
                        "provider": settings.llm_provider,
                        "selected_chunk_ids": [item.get("chunk_id", item["metadata"].get("chunk_index")) for item in relevant],
                        "usage": event["usage"],
                        "generation_elapsed_ms": round((perf_counter() - generation_started) * 1000, 2),
                    })
                yield _sse_event(event)
        except OpenAIError:
            logger.exception("Streaming answer generation failed")
            yield _sse_event({"type": "error", "message": "The answer service failed. Please try again."})
            return
        yield _sse_event({"type": "done"})

    return StreamingResponse(
        generate_events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/reindex")
def reindex():
    global retriever
    result = build_index()
    retriever = HybridRetriever()
    return {"status": "ok", **result}


app.mount("/", StaticFiles(directory="static", html=True), name="frontend")


if __name__ == "__main__":
    uvicorn.run("app.main:app", host=settings.app_host, port=settings.app_port, reload=False)
