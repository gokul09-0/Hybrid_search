import os
import json
import hashlib
import math
from typing import List, Dict, Any, Optional
import numpy as np

# Rank BM25 for sparse keyword search
try:
    from rank_bm25 import BM25Okapi
    HAS_BM25 = True
except ImportError:
    HAS_BM25 = False

class DeterministicEmbedding:
    """384-dim semantic embedding model for ChromaDB fallback"""
    def __init__(self, dim: int = 384):
        self.dim = dim

    def embed_query(self, text: str) -> List[float]:
        return self._text_to_vec(text)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._text_to_vec(t) for t in texts]

    def _text_to_vec(self, text: str) -> List[float]:
        text_lower = text.lower()
        vec = np.zeros(self.dim, dtype=np.float32)
        words = text_lower.split()
        for idx, word in enumerate(words):
            seed = int(hashlib.md5(word.encode('utf-8')).hexdigest(), 16) % (10**8)
            rng = np.random.RandomState(seed)
            word_vec = rng.randn(self.dim)
            vec += word_vec * (1.0 / (idx + 1)**0.5)

        for i in range(len(text_lower) - 2):
            trigram = text_lower[i:i+3]
            seed = int(hashlib.md5(trigram.encode('utf-8')).hexdigest(), 16) % (10**8)
            rng = np.random.RandomState(seed)
            vec += rng.randn(self.dim) * 0.2

        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        else:
            vec[0] = 1.0
        return vec.tolist()


class CustomBM25:
    """Fallback BM25 Keyword Search Engine if rank_bm25 is not installed"""
    def __init__(self, corpus: List[str]):
        self.corpus = corpus
        self.tokenized_corpus = [doc.lower().split() for doc in corpus]
        self.doc_len = [len(doc) for doc in self.tokenized_corpus]
        self.avg_doc_len = sum(self.doc_len) / max(1, len(self.corpus))
        self.k1 = 1.5
        self.b = 0.75
        self.df = {}
        for doc in self.tokenized_corpus:
            for token in set(doc):
                self.df[token] = self.df.get(token, 0) + 1
        self.N = len(corpus)

    def get_scores(self, query: str) -> List[float]:
        tokens = query.lower().split()
        scores = [0.0] * self.N
        for token in tokens:
            if token not in self.df:
                continue
            df_val = self.df[token]
            idf = math.log((self.N - df_val + 0.5) / (df_val + 0.5) + 1.0)
            for idx, doc in enumerate(self.tokenized_corpus):
                tf = doc.count(token)
                if tf > 0:
                    numerator = tf * (self.k1 + 1)
                    denominator = tf + self.k1 * (1 - self.b + self.b * (self.doc_len[idx] / self.avg_doc_len))
                    scores[idx] += idf * (numerator / denominator)
        return scores


class HybridSearchEngine:
    def __init__(self, data_path: str = "data/products.json"):
        self.data_path = data_path
        self.products: List[Dict[str, Any]] = []
        self.embedding_model = DeterministicEmbedding(dim=384)
        self.bm25 = None
        self.indexed_texts = []
        self._load_and_index()

    def _load_and_index(self):
        if not os.path.exists(self.data_path):
            print(f"Data file not found: {self.data_path}")
            return

        with open(self.data_path, "r", encoding="utf-8") as f:
            self.products = json.load(f)

        # Build searchable text documents combining name, description, category, brand, and tags
        self.indexed_texts = []
        for p in self.products:
            text = f"{p['name']} {p['brand']} {p['category']} {p['description']} {' '.join(p.get('tags', []))}"
            self.indexed_texts.append(text)

        # Build Vector Embeddings
        print(f"Generating dense vector embeddings for {len(self.products)} products...")
        self.doc_embeddings = self.embedding_model.embed_documents(self.indexed_texts)

        # Build BM25 Sparse Index
        print("Building sparse BM25 keyword index...")
        if HAS_BM25:
            tokenized_corpus = [doc.lower().split() for doc in self.indexed_texts]
            self.bm25 = BM25Okapi(tokenized_corpus)
        else:
            self.bm25 = CustomBM25(self.indexed_texts)

        print("Hybrid Search Engine initialized successfully.")

    def search(
        self,
        query: str,
        category: Optional[str] = None,
        brand: Optional[str] = None,
        min_price: Optional[float] = None,
        max_price: Optional[float] = None,
        in_stock_only: bool = False,
        alpha: float = 0.5,
        top_k: int = 10
    ) -> Dict[str, Any]:
        """
        Executes Hybrid Search (Vector + Keyword) with Metadata Filtering:
        - alpha = 1.0 -> Vector Search Only
        - alpha = 0.0 -> Keyword Search Only
        - alpha = 0.5 -> Balanced Hybrid Search via Reciprocal Rank Fusion (RRF)
        """
        if not self.products:
            return {"results": [], "metadata_filters_applied": {}}

        # Step 1: Filter products by metadata constraints
        eligible_indices = []
        active_filters = {}

        if category:
            active_filters["category"] = category
        if brand:
            active_filters["brand"] = brand
        if min_price is not None:
            active_filters["min_price"] = min_price
        if max_price is not None:
            active_filters["max_price"] = max_price
        if in_stock_only:
            active_filters["in_stock_only"] = True

        for idx, p in enumerate(self.products):
            if category and p["category"].lower() != category.lower():
                continue
            if brand and p["brand"].lower() != brand.lower():
                continue
            if min_price is not None and p["price"] < min_price:
                continue
            if max_price is not None and p["price"] > max_price:
                continue
            if in_stock_only and not p["in_stock"]:
                continue
            eligible_indices.append(idx)

        if not eligible_indices:
            return {
                "query": query,
                "alpha": alpha,
                "metadata_filters_applied": active_filters,
                "total_eligible": 0,
                "results": []
            }

        # Step 2: Perform Vector Similarity Search
        query_vec = self.embedding_model.embed_query(query)
        vector_scores = []
        for idx in eligible_indices:
            doc_vec = self.doc_embeddings[idx]
            # Cosine similarity
            dot = np.dot(query_vec, doc_vec)
            norm_a = np.linalg.norm(query_vec)
            norm_b = np.linalg.norm(doc_vec)
            sim = float(dot / (norm_a * norm_b)) if (norm_a > 0 and norm_b > 0) else 0.0
            vector_scores.append((idx, sim))

        # Sort vector results (highest similarity first)
        vector_scores.sort(key=lambda x: x[1], reverse=True)
        vector_rank_map = {idx: rank + 1 for rank, (idx, _) in enumerate(vector_scores)}

        # Step 3: Perform BM25 Keyword Search
        if HAS_BM25:
            tokens = query.lower().split()
            bm25_all_scores = self.bm25.get_scores(tokens)
        else:
            bm25_all_scores = self.bm25.get_scores(query)

        keyword_scores = [(idx, float(bm25_all_scores[idx])) for idx in eligible_indices]
        keyword_scores.sort(key=lambda x: x[1], reverse=True)
        keyword_rank_map = {idx: rank + 1 for rank, (idx, _) in enumerate(keyword_scores)}

        # Step 4: Reciprocal Rank Fusion (RRF) & Combined Score Calculation
        k_rrf = 60
        hybrid_results = []
        for idx in eligible_indices:
            v_rank = vector_rank_map[idx]
            k_rank = keyword_rank_map[idx]
            v_score = next(score for i, score in vector_scores if i == idx)
            k_score = next(score for i, score in keyword_scores if i == idx)

            # RRF Score formula weighted by alpha
            rrf_vec = 1.0 / (v_rank + k_rrf)
            rrf_key = 1.0 / (k_rank + k_rrf)
            combined_rrf = (alpha * rrf_vec) + ((1.0 - alpha) * rrf_key)

            p = dict(self.products[idx])
            hybrid_results.append({
                "product": p,
                "hybrid_score": round(combined_rrf * 1000, 4), # Scaled for readability
                "vector_rank": v_rank,
                "vector_score": round(v_score, 4),
                "keyword_rank": k_rank,
                "keyword_bm25_score": round(k_score, 4)
            })

        # Sort by final hybrid score
        hybrid_results.sort(key=lambda x: x["hybrid_score"], reverse=True)
        top_results = hybrid_results[:top_k]

        return {
            "query": query,
            "alpha": alpha,
            "metadata_filters_applied": active_filters,
            "total_eligible": len(eligible_indices),
            "results": top_results
        }

    def get_categories(self) -> List[str]:
        return sorted(list(set(p["category"] for p in self.products)))

    def get_brands(self) -> List[str]:
        return sorted(list(set(p["brand"] for p in self.products)))

if __name__ == "__main__":
    engine = HybridSearchEngine()
    res = engine.search("noise canceling headphones", category="Audio & Headphones", max_price=400)
    print("\n--- HYBRID SEARCH TEST RESULT ---")
    print(f"Query: {res['query']}")
    print(f"Filters Applied: {res['metadata_filters_applied']}")
    print(f"Top Result: {res['results'][0]['product']['name']} (Score: {res['results'][0]['hybrid_score']})")
