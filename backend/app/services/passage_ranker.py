"""Dual Evidence Ranking Service utilizing Scikit-learn (TF-IDF) and rank_bm25 (BM25)."""
import re
from typing import List, Set
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from rank_bm25 import BM25Okapi
from app.models.schemas import EvidencePassage, RankedEvidencePassage

try:
    from nltk.corpus import stopwords
    ENGLISH_STOPWORDS: Set[str] = set(stopwords.words("english"))
except Exception:
    ENGLISH_STOPWORDS: Set[str] = {
        "a", "an", "the", "in", "on", "at", "by", "for", "with", "about", 
        "against", "between", "into", "through", "during", "before", "after",
        "above", "below", "to", "from", "up", "down", "is", "are", "was", "were",
        "be", "been", "being", "have", "has", "had", "do", "does", "did", "and", "or", "of"
    }


class PassageRanker:
    """Ranks evidence passages using both TF-IDF and BM25 relevance scoring."""

    def __init__(self):
        pass

    def tokenize(self, text: str) -> List[str]:
        """Stopword-filtered alphanumeric tokenization for BM25 indexing."""
        tokens = re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())
        return [t for t in tokens if len(t) > 1 and t not in ENGLISH_STOPWORDS]

    def rank_passages(
        self,
        claim_text: str,
        passages: List[EvidencePassage],
        top_k: int = 5
    ) -> List[RankedEvidencePassage]:
        """Compute dual TF-IDF and BM25 scores for all candidate passages and return top-k."""
        if not passages or not claim_text.strip():
            return []

        passage_texts = [p.text for p in passages]

        # ---------------------------------------------------------
        # 1. TF-IDF Cosine Similarity Ranking (Scikit-Learn)
        # ---------------------------------------------------------
        tfidf_scores: List[float] = [0.0] * len(passages)
        try:
            corpus = [claim_text] + passage_texts
            vectorizer = TfidfVectorizer(stop_words="english")
            tfidf_matrix = vectorizer.fit_transform(corpus)
            
            # Cosine similarity between claim (index 0) and each passage (index 1..N)
            claim_vec = tfidf_matrix[0:1]
            passage_vecs = tfidf_matrix[1:]
            sim_matrix = cosine_similarity(claim_vec, passage_vecs)
            tfidf_scores = [float(score) for score in sim_matrix[0]]
        except Exception:
            tfidf_scores = [0.0] * len(passages)

        # ---------------------------------------------------------
        # 2. BM25 Probabilistic Ranking (rank_bm25)
        # ---------------------------------------------------------
        bm25_scores: List[float] = [0.0] * len(passages)
        try:
            tokenized_passages = [self.tokenize(t) for t in passage_texts]
            tokenized_query = self.tokenize(claim_text)
            
            if any(tokenized_passages) and tokenized_query:
                bm25 = BM25Okapi(tokenized_passages)
                raw_bm25 = bm25.get_scores(tokenized_query)
                
                # Bounded saturation normalization: s / (s + k) in [0.0, 1.0)
                # Prevents weak single-word overlaps from inflating to 1.0
                bm25_k_norm = 1.0
                bm25_scores = [
                    float(s / (s + bm25_k_norm)) if s > 0.0 else 0.0
                    for s in raw_bm25
                ]
        except Exception:
            bm25_scores = [0.0] * len(passages)

        # ---------------------------------------------------------
        # 3. Combine Scores and Rank Passages
        # ---------------------------------------------------------
        ranked_items: List[RankedEvidencePassage] = []
        for i, passage in enumerate(passages):
            t_score = round(tfidf_scores[i], 4)
            b_score = round(bm25_scores[i], 4)
            # Combined score: 60% TF-IDF (stronger lexical precision), 40% BM25
            c_score = round(0.60 * t_score + 0.40 * b_score, 4)

            ranked_items.append(
                RankedEvidencePassage(
                    passage=passage,
                    tfidf_score=t_score,
                    bm25_score=b_score,
                    combined_score=c_score,
                    rank=1
                )
            )

        # Sort descending by combined score (secondary tie-break on TF-IDF)
        ranked_items.sort(key=lambda x: (x.combined_score, x.tfidf_score), reverse=True)

        # Assign 1-based ranks
        for rank_idx, item in enumerate(ranked_items, start=1):
            item.rank = rank_idx

        return ranked_items[:top_k]
