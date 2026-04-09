from pathlib import Path
from typing import List, Dict
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

from ingest import process_documents, DATA_DIR


MODEL_NAME = "BAAI/bge-small-zh-v1.5"


class SimpleRetriever:
    def __init__(self, model_name: str = MODEL_NAME):
        self.model = SentenceTransformer(model_name)
        self.chunks: List[Dict] = []
        self.chunk_texts: List[str] = []
        self.embeddings = None

    def build_index(self, chunks: List[Dict]):
        self.chunks = chunks
        self.chunk_texts = [chunk["text"] for chunk in chunks]
        self.embeddings = self.model.encode(
            self.chunk_texts,
            normalize_embeddings=True,
            show_progress_bar=True,
        )
        print(f"[OK] Built index for {len(self.chunk_texts)} chunks")

    def search(self, query: str, top_k: int = 3, source_filter: str = None) -> List[Dict]:
        if self.embeddings is None or len(self.chunks) == 0:
            raise ValueError("Index is empty. Please build the index first.")

        query_embedding = self.model.encode(
            [query],
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        if source_filter:
            valid_indices = [
                i for i, chunk in enumerate(self.chunks)
                if chunk["source"] == source_filter
            ]
            if not valid_indices:
                return []

            filtered_embeddings = self.embeddings[valid_indices]
            scores = cosine_similarity(query_embedding, filtered_embeddings)[0]
            top_local_indices = np.argsort(scores)[::-1][:top_k]

            results = []
            for local_idx in top_local_indices:
                global_idx = valid_indices[local_idx]
                results.append({
                    "score": float(scores[local_idx]),
                    "source": self.chunks[global_idx]["source"],
                    "chunk_id": self.chunks[global_idx]["chunk_id"],
                    "text": self.chunks[global_idx]["text"],
                })
            return results

        scores = cosine_similarity(query_embedding, self.embeddings)[0]
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            results.append({
                "score": float(scores[idx]),
                "source": self.chunks[idx]["source"],
                "chunk_id": self.chunks[idx]["chunk_id"],
                "text": self.chunks[idx]["text"],
            })

        return results


if __name__ == "__main__":
    chunks = process_documents(DATA_DIR)
    if not chunks:
        print("No chunks found. Please check your data folder.")
        raise SystemExit

    retriever = SimpleRetriever()
    retriever.build_index(chunks)

    while True:
        query = input("\n请输入问题（输入 q 退出）：").strip()
        if query.lower() == "q":
            break

        results = retriever.search(query, top_k=3)

        print("\nTop results:")
        for i, item in enumerate(results, start=1):
            print(f"\n[{i}] score={item['score']:.4f} source={item['source']} chunk_id={item['chunk_id']}")
            print(item["text"][:300])
            print("-" * 60)