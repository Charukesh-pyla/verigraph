"""Unit tests for Phase 4: Evidence Retrieval, Extraction, and Dual Ranking (TF-IDF & BM25)."""
import unittest
from app.services.tavily_service import TavilyService
from app.services.webpage_extractor import WebpageExtractor
from app.services.passage_ranker import PassageRanker
from app.models.schemas import (
    SemanticRoles,
    ExtractedAttributes,
    EvidenceSource,
    EvidencePassage
)


class TestEvidenceRanking(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tavily = TavilyService()
        cls.extractor = WebpageExtractor(target_word_count=40, min_word_count=10)
        cls.ranker = PassageRanker()

    def test_query_generation(self):
        roles = SemanticRoles(
            predicate="discovered",
            predicate_lemma="discover",
            agent="Marie Curie",
            patient="radium"
        )
        attrs = ExtractedAttributes(
            time="1898",
            years=["1898"],
            location="Paris",
            polarity="positive"
        )
        query = self.tavily.generate_search_query("Marie Curie discovered radium in 1898 in Paris.", roles, attrs)
        self.assertIn("Marie Curie", query)
        self.assertIn("discovered", query)
        self.assertIn("radium", query)
        self.assertIn("1898", query)

    def test_webpage_cleaning(self):
        dirty_html = """
        <html>
            <head><script>alert('noise');</script><style>.bad{color:red;}</style></head>
            <body>
                <nav><a href='/home'>Home</a></nav>
                <article>
                    <h1>Marie Curie Discovery</h1>
                    <p>In 1898, Marie Curie and her husband Pierre discovered the element radium in Paris.</p>
                </article>
                <footer>Copyright 2026</footer>
            </body>
        </html>
        """
        cleaned = self.extractor.clean_html(dirty_html)
        self.assertNotIn("alert", cleaned)
        self.assertNotIn("style", cleaned)
        self.assertNotIn("Copyright", cleaned)
        self.assertIn("Marie Curie and her husband Pierre discovered the element radium", cleaned)

    def test_passage_segmentation(self):
        source = EvidenceSource(
            title="Marie Curie - NobelPrize.org",
            url="https://www.nobelprize.org/marie-curie",
            snippet="Marie Curie won the Nobel Prize in Physics in 1903 and Chemistry in 1911.",
            raw_content="Marie Curie was a pioneering physicist. Together with Pierre Curie, she discovered radium and polonium in 1898. She became the first woman to win a Nobel Prize in 1903. Later in 1911, she received a second Nobel Prize in Chemistry for isolating pure radium."
        )
        passages = self.extractor.segment_passages(source, claim_id="claim_1")
        self.assertGreaterEqual(len(passages), 1)
        
        # Verify provenance is retained
        for p in passages:
            self.assertEqual(p.source_url, "https://www.nobelprize.org/marie-curie")
            self.assertEqual(p.source_title, "Marie Curie - NobelPrize.org")
            self.assertIn("claim_1", p.id)
            self.assertGreater(p.word_count, 0)

    def test_dual_ranking_tfidf_and_bm25(self):
        claim_text = "Marie Curie discovered radium in 1898."
        passages = [
            EvidencePassage(
                id="pass_1",
                text="Marie Curie and Pierre Curie announced the discovery of radium in December 1898 in Paris.",
                source_url="https://example.com/curie-discovery",
                source_title="Discovery of Radium",
                word_count=15
            ),
            EvidencePassage(
                id="pass_2",
                text="The Golden Gate Bridge is a suspension bridge spanning the Golden Gate strait in San Francisco.",
                source_url="https://example.com/bridge",
                source_title="Golden Gate Bridge",
                word_count=16
            ),
            EvidencePassage(
                id="pass_3",
                text="Radium is a radioactive chemical element discovered by Marie Curie in the late nineteenth century.",
                source_url="https://example.com/radium",
                source_title="Chemical Elements",
                word_count=14
            )
        ]

        ranked = self.ranker.rank_passages(claim_text, passages, top_k=3)
        self.assertEqual(len(ranked), 3)

        # The relevant passages should rank higher than the bridge passage
        top_passage = ranked[0]
        self.assertIn(top_passage.passage.id, ["pass_1", "pass_3"])
        self.assertGreater(top_passage.tfidf_score, 0.2)
        self.assertGreater(top_passage.bm25_score, 0.4)

        # The irrelevant bridge passage should be ranked last with lowest score
        last_passage = ranked[-1]
        self.assertEqual(last_passage.passage.id, "pass_2")
        self.assertEqual(last_passage.tfidf_score, 0.0)
        self.assertEqual(last_passage.bm25_score, 0.0)


if __name__ == "__main__":
    unittest.main()
