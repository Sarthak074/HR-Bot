import json
import pickle
from pathlib import Path

import faiss
import numpy as np

from app.config import settings
from app.indexer import tokenize, local_embeddings


class HybridRetriever:
    def __init__(self):
        index_dir = Path(settings.indexes_dir)
        self.faiss_index = faiss.read_index(str(index_dir / "policies.faiss"))
        self.chunks = json.loads((index_dir / "chunks.json").read_text(encoding="utf-8"))
        with (index_dir / "bm25.pkl").open("rb") as handle:
            bm25_data = pickle.load(handle)
        self.bm25 = bm25_data["bm25"]

    def search(self, query: str) -> list[dict]:
        vector_query = local_embeddings([query])
        vector_scores, vector_ids = self.faiss_index.search(vector_query, min(settings.vector_k, len(self.chunks)))

        keyword_scores = self.bm25.get_scores(tokenize(query))
        keyword_ids = np.argsort(keyword_scores)[::-1][:settings.keyword_k].tolist()

        leave_terms = {"leave", "leaves", "sick", "casual", "annual", "maternity", "paternity", "absence", "holiday", "holidays"}
        query_tokens = set(tokenize(query))
        leave_query = bool(query_tokens & leave_terms)

        rrf: dict[int, float] = {}
        for rank, index in enumerate(vector_ids[0]):
            if index >= 0:
                rrf[int(index)] = rrf.get(int(index), 0.0) + 1.0 / (60 + rank + 1)
        for rank, index in enumerate(keyword_ids):
            rrf[int(index)] = rrf.get(int(index), 0.0) + 1.0 / (60 + rank + 1)

        if leave_query:
            for index in range(len(self.chunks)):
                if self.chunks[index]["metadata"]["filename"] == "01_leave_policy.pdf":
                    rrf[index] = rrf.get(index, 0.0) + 0.08

        ranked = sorted(rrf.items(), key=lambda item: item[1], reverse=True)[:settings.retrieval_k]
        results = []
        vector_rank_by_id = {
            int(index): rank
            for rank, index in enumerate(vector_ids[0], start=1)
            if index >= 0
        }
        vector_score_by_id = {
            int(index): float(score)
            for index, score in zip(vector_ids[0], vector_scores[0])
            if index >= 0
        }
        keyword_rank_by_id = {int(index): rank for rank, index in enumerate(keyword_ids, start=1)}

        for index, fusion_score in ranked:
            results.append({
                **self.chunks[index],
                "chunk_id": index,
                "vector_rank": vector_rank_by_id.get(index),
                "keyword_rank": keyword_rank_by_id.get(index),
                "vector_score": vector_score_by_id.get(index, 0.0),
                "bm25_score": float(keyword_scores[index]),
                "fusion_score": fusion_score,
            })
        return results
