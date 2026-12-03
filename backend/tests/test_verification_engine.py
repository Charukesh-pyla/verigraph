"""Unit tests for Phase 5: Evidence Processing, Knowledge Graph Alignment, and Verification Engine."""
import unittest
from app.services.claim_decomposer import ClaimDecomposer
from app.services.srl_service import SRLService
from app.services.attribute_extractor import AttributeExtractor
from app.services.event_extractor import EventExtractor
from app.services.graph_builder import ClaimGraphBuilder
from app.services.evidence_processor import EvidenceProcessor
from app.services.graph_aligner import GraphAligner
from app.services.verification_engine import VerificationEngine
from app.models.schemas import (
    AnalyzedClaim,
    ClaimEvidenceResult,
    EvidencePassage,
    RankedEvidencePassage,
    VerificationVerdict,
)


class TestVerificationEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.decomposer = ClaimDecomposer()
        cls.srl = SRLService()
        cls.attr = AttributeExtractor()
        cls.event = EventExtractor()
        cls.builder = ClaimGraphBuilder()
        cls.processor = EvidenceProcessor()
        cls.aligner = GraphAligner()
        cls.engine = VerificationEngine(
            graph_builder=cls.builder,
            evidence_processor=cls.processor,
            graph_aligner=cls.aligner,
        )

    def _analyze(self, text: str, claim_id: str = "claim_1") -> AnalyzedClaim:
        claims = self.decomposer.decompose(text)
        claim = claims[0]
        claim.id = claim_id
        roles = self.srl.extract_roles(claim.text)
        attrs = self.attr.extract_attributes(claim.text)
        event = self.event.extract_event(roles, attrs)
        return AnalyzedClaim(
            claim=claim,
            semantic_roles=roles,
            event=event,
            attributes=attrs
        )

    def _create_mock_evidence(
        self,
        claim_id: str,
        claim_text: str,
        passage_text: str,
        score: float = 0.85
    ) -> ClaimEvidenceResult:
        passage = EvidencePassage(
            id="pass_1",
            text=passage_text,
            source_url="https://en.wikipedia.org/wiki/Marie_Curie",
            source_title="Marie Curie - Wikipedia",
            word_count=len(passage_text.split()),
        )
        ranked = RankedEvidencePassage(
            passage=passage,
            tfidf_score=score,
            bm25_score=score,
            combined_score=score,
            rank=1,
        )
        return ClaimEvidenceResult(
            claim_id=claim_id,
            claim_text=claim_text,
            search_query=claim_text,
            sources_count=1,
            passages_count=1,
            ranked_passages=[ranked],
        )

    def test_evidence_processor_sentence_selection(self):
        claim = self._analyze("Marie Curie discovered radium.")
        passage = (
            "Marie Curie was born in Warsaw, Poland. "
            "In 1898, Marie Curie discovered radium and polonium. "
            "She passed away in 1934."
        )
        analyzed_ev, ev_graph = self.processor.process_passage(claim, passage)
        
        self.assertIn("discovered radium", analyzed_ev.claim.text)
        self.assertEqual(ev_graph.graph_type, "EVIDENCE")
        self.assertGreater(len(ev_graph.nodes), 2)

    def test_supported_claim_verification(self):
        claim_text = "Marie Curie discovered radium in 1898 in Paris."
        claim = self._analyze(claim_text)

        evidence_text = "In 1898, Marie and Pierre Curie discovered radium while conducting research in Paris."
        evidence = self._create_mock_evidence(claim.claim.id, claim_text, evidence_text, score=0.88)

        result = self.engine.verify_claim(claim, evidence)

        self.assertEqual(result.verdict, VerificationVerdict.SUPPORTED)
        self.assertGreaterEqual(result.confidence, 0.70)
        self.assertTrue(result.alignment.entity_match)
        self.assertTrue(result.alignment.predicate_match)
        self.assertTrue(result.alignment.temporal_match)
        self.assertIsNotNone(result.evidence_graph)
        self.assertIn("CLAIM SUPPORTED", result.explanation)

    def test_contradicted_claim_temporal_mismatch(self):
        claim_text = "Marie Curie discovered radium in 1903."
        claim = self._analyze(claim_text)

        # External evidence documents discovery in 1898
        evidence_text = "In 1898, Marie and Pierre Curie discovered radium while researching pitchblende."
        evidence = self._create_mock_evidence(claim.claim.id, claim_text, evidence_text, score=0.82)

        result = self.engine.verify_claim(claim, evidence)

        self.assertEqual(result.verdict, VerificationVerdict.CONTRADICTED)
        self.assertFalse(result.alignment.temporal_match)
        self.assertIn("TEMPORAL CONTRADICTION", result.explanation)
        self.assertIn("1903", result.explanation)
        self.assertIn("1898", result.explanation)

    def test_contradicted_claim_polarity_mismatch(self):
        claim_text = "Marie Curie did not discover radium."
        claim = self._analyze(claim_text)

        evidence_text = "Marie Curie discovered radium in 1898 in Paris."
        evidence = self._create_mock_evidence(claim.claim.id, claim_text, evidence_text, score=0.75)

        result = self.engine.verify_claim(claim, evidence)

        self.assertEqual(result.verdict, VerificationVerdict.CONTRADICTED)
        self.assertFalse(result.alignment.polarity_match)
        self.assertIn("CONTRADICTION", result.explanation)

    def test_insufficient_evidence_when_no_passages(self):
        claim = self._analyze("An uncorroborated esoteric assertion occurred in antiquity.")
        result = self.engine.verify_claim(claim, evidence=None)

        self.assertEqual(result.verdict, VerificationVerdict.INSUFFICIENT_EVIDENCE)
        self.assertEqual(result.confidence, 0.0)
        self.assertIsNone(result.evidence_graph)
        self.assertIn("INSUFFICIENT EVIDENCE", result.explanation)

    def test_stage_a_role_binding_contradiction(self):
        claim_text = "ESPN owns Telemundo."
        claim = self._analyze(claim_text)
        evidence = self._create_mock_evidence(
            claim.claim.id, claim_text, "Telemundo is owned by NBCUniversal.", score=0.70
        )
        result = self.engine.verify_claim(claim, evidence)
        self.assertEqual(result.verdict, VerificationVerdict.CONTRADICTED)
        self.assertTrue(result.alignment.alignment_details.get("role_conflict", {}).get("conflict"))

    def test_stage_a_candidate_aggregation_and_predicate_binding(self):
        claim_text = "Mel B released music through Virgin Records in 2007."
        claim = self._analyze(claim_text)
        p1 = EvidencePassage(
            id="pass_1",
            text="Mel B left Virgin records in July 2001.",
            source_url="https://example.com/1",
            source_title="Source 1",
            word_count=8,
        )
        p2 = EvidencePassage(
            id="pass_2",
            text="Mel B released music through Virgin Records in 2007.",
            source_url="https://example.com/2",
            source_title="Source 2",
            word_count=9,
        )
        evidence = ClaimEvidenceResult(
            claim_id=claim.claim.id,
            claim_text=claim_text,
            search_query=claim_text,
            sources_count=2,
            passages_count=2,
            ranked_passages=[
                RankedEvidencePassage(passage=p1, tfidf_score=0.5, bm25_score=0.8, combined_score=0.65, rank=1),
                RankedEvidencePassage(passage=p2, tfidf_score=0.45, bm25_score=0.75, combined_score=0.60, rank=2),
            ],
        )
        result = self.engine.verify_claim(claim, evidence)
        self.assertEqual(result.verdict, VerificationVerdict.SUPPORTED)


if __name__ == "__main__":
    unittest.main()
