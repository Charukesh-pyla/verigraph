"""Verification Engine service orchestrating evidence processing, graph alignment, and decision logic."""
from typing import Optional, List
from app.models.schemas import (
    AnalyzedClaim,
    ClaimEvidenceResult,
    ClaimVerificationResult,
    GraphAlignmentResult,
    KnowledgeGraphData,
    VerificationVerdict,
)
from app.services.graph_builder import ClaimGraphBuilder
from app.services.evidence_processor import EvidenceProcessor
from app.services.graph_aligner import GraphAligner
from app.services.explanation_generator import ExplanationGenerator


class VerificationEngine:
    """Orchestrates end-to-end verification, graph alignment, and deterministic decision logic."""

    def __init__(
        self,
        graph_builder: Optional[ClaimGraphBuilder] = None,
        evidence_processor: Optional[EvidenceProcessor] = None,
        graph_aligner: Optional[GraphAligner] = None,
        explanation_generator: Optional[ExplanationGenerator] = None,
    ):
        self.builder = graph_builder or ClaimGraphBuilder()
        self.processor = evidence_processor or EvidenceProcessor()
        self.aligner = graph_aligner or GraphAligner()
        self.explainer = explanation_generator or ExplanationGenerator()

    def verify_claim(
        self,
        claim: AnalyzedClaim,
        evidence: Optional[ClaimEvidenceResult] = None,
        claim_graph: Optional[KnowledgeGraphData] = None,
    ) -> ClaimVerificationResult:
        """
        Verify an analyzed atomic claim against its retrieved evidence using Knowledge Graph Alignment.
        """
        # 1. Ensure Claim Graph is built
        if claim_graph is None:
            claim_graph = self.builder.build_claim_graph(claim)

        # 2. Check for missing or inadequate evidence
        if (
            evidence is None
            or not evidence.ranked_passages
            or evidence.ranked_passages[0].combined_score < 0.10
        ):
            alignment = GraphAlignmentResult(
                claim_id=claim.claim.id,
                matched_components=[],
                mismatched_components=["No relevant evidence retrieved"],
                alignment_score=0.0,
            )
            explanation = self.explainer.generate_explanation(
                claim=claim,
                verdict=VerificationVerdict.INSUFFICIENT_EVIDENCE,
                alignment=alignment,
                top_evidence=None,
            )
            return ClaimVerificationResult(
                claim_id=claim.claim.id,
                claim_text=claim.claim.text,
                verdict=VerificationVerdict.INSUFFICIENT_EVIDENCE,
                confidence=0.0,
                explanation=explanation,
                claim_graph=claim_graph,
                evidence_graph=None,
                alignment=alignment,
                top_evidence=None,
                source_url=None,
                source_title=None,
            )

        top_passage = evidence.ranked_passages[0]

        # 3. Process Evidence into Evidence Knowledge Graph
        analyzed_evidence, evidence_graph = self.processor.process_passage(
            claim=claim,
            passage_text=top_passage.passage.text,
        )

        # 4. Perform Graph Alignment
        alignment = self.aligner.align(claim, analyzed_evidence)

        # 5. Apply Deterministic Decision Logic
        verdict, confidence = self._decide_verdict(alignment, top_passage.combined_score)

        # 6. Generate Explainable Reasoning Report
        explanation = self.explainer.generate_explanation(
            claim=claim,
            verdict=verdict,
            alignment=alignment,
            top_evidence=top_passage,
            evidence_text=analyzed_evidence.claim.text,
        )

        return ClaimVerificationResult(
            claim_id=claim.claim.id,
            claim_text=claim.claim.text,
            verdict=verdict,
            confidence=confidence,
            explanation=explanation,
            claim_graph=claim_graph,
            evidence_graph=evidence_graph,
            alignment=alignment,
            top_evidence=top_passage,
            source_url=top_passage.passage.source_url,
            source_title=top_passage.passage.source_title,
        )

    def _decide_verdict(
        self, alignment: GraphAlignmentResult, retrieval_score: float
    ) -> tuple[VerificationVerdict, float]:
        """Deterministic decision tree mapping graph alignment features to verification verdicts."""
        # 1. Contradictions take highest precedence
        if not alignment.polarity_match:
            return VerificationVerdict.CONTRADICTED, 0.92

        if alignment.temporal_match is False:
            return VerificationVerdict.CONTRADICTED, 0.90

        if alignment.location_match is False and alignment.entity_match:
            return VerificationVerdict.CONTRADICTED, 0.85

        # 2. Supported conditions
        if (
            alignment.entity_match
            and (alignment.predicate_match or alignment.event_type_match)
            and alignment.alignment_score >= 0.50
        ):
            confidence = min(0.98, max(0.70, round(alignment.alignment_score * 0.9 + retrieval_score * 0.1, 2)))
            return VerificationVerdict.SUPPORTED, confidence

        if alignment.entity_match and alignment.alignment_score >= 0.40:
            confidence = round(alignment.alignment_score, 2)
            return VerificationVerdict.SUPPORTED, confidence

        # 3. Insufficient Evidence fallback
        return VerificationVerdict.INSUFFICIENT_EVIDENCE, round(alignment.alignment_score, 2)
