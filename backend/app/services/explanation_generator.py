"""Explanation Generator service for producing deterministic, transparent verification reports."""
from typing import Optional
from app.models.schemas import (
    AnalyzedClaim,
    GraphAlignmentResult,
    RankedEvidencePassage,
    VerificationVerdict,
)


class ExplanationGenerator:
    """Generates deterministic, evidence-grounded natural language explanations for verification verdicts."""

    def generate_explanation(
        self,
        claim: AnalyzedClaim,
        verdict: VerificationVerdict,
        alignment: GraphAlignmentResult,
        top_evidence: Optional[RankedEvidencePassage] = None,
        evidence_text: Optional[str] = None,
    ) -> str:
        """Compose a structured, academic explanation detailing the graph-aligned reasoning."""
        source_title = top_evidence.passage.source_title if top_evidence else "External Source"
        source_url = top_evidence.passage.source_url if top_evidence else ""

        # 1. Contradiction Explanations
        if verdict == VerificationVerdict.CONTRADICTED:
            # Check polarity contradiction
            if not alignment.polarity_match:
                return (
                    f"CONTRADICTION DETECTED: The claim asserts an affirmative/negative proposition, "
                    f"whereas verified evidence from '{source_title}' states the direct opposite. "
                    f"Evidence reference: \"{evidence_text or ''}\""
                )

            # Check temporal contradiction
            if alignment.temporal_match is False:
                claim_year = claim.attributes.years[0] if claim.attributes.years else "stated year"
                ev_year = (
                    alignment.alignment_details.get("temporal_alignment", {}).get("evidence_years", ["documented date"])[0]
                )
                return (
                    f"TEMPORAL CONTRADICTION: The claim asserts that this event occurred in {claim_year}. "
                    f"However, authoritative evidence from '{source_title}' confirms that the event occurred in {ev_year}. "
                    f"Verified source text: \"{evidence_text or ''}\""
                )

            # Check location contradiction
            if alignment.location_match is False:
                c_loc = claim.attributes.location or "stated location"
                e_loc = (
                    alignment.alignment_details.get("location_alignment", {}).get("evidence_location", "documented location")
                )
                return (
                    f"GEOGRAPHIC CONTRADICTION: The claim associates the event with '{c_loc}', "
                    f"whereas retrieved evidence from '{source_title}' documents the location as '{e_loc}'. "
                    f"Evidence reference: \"{evidence_text or ''}\""
                )

            # Generic contradiction fallback
            mismatches = "; ".join(alignment.mismatched_components)
            return (
                f"FACTUAL CONTRADICTION: The claim conflicts with retrieved evidence from '{source_title}'. "
                f"Conflicting elements: {mismatches}."
            )

        # 2. Supported Explanations
        elif verdict == VerificationVerdict.SUPPORTED:
            matches = "; ".join(alignment.matched_components[:4])
            time_confirmation = ""
            if alignment.temporal_match is True:
                yr = claim.attributes.years[0] if claim.attributes.years else ""
                time_confirmation = f" Temporal validation confirms the year {yr}."

            return (
                f"CLAIM SUPPORTED: External evidence from '{source_title}' fully corroborates this claim. "
                f"Key matching components: {matches}.{time_confirmation} "
                f"Grounding evidence: \"{evidence_text or ''}\""
            )

        # 3. Insufficient Evidence Explanations
        else:
            if not top_evidence or top_evidence.combined_score < 0.10:
                return (
                    "INSUFFICIENT EVIDENCE: No external web evidence reached the relevance threshold "
                    "required to corroborate or refute this claim with high statistical confidence."
                )

            missing = "; ".join(alignment.mismatched_components)
            return (
                f"INSUFFICIENT EVIDENCE: While search retrieved related documents from '{source_title}', "
                f"the evidence does not provide decisive corroboration for the specific relational assertions. "
                f"Uncorroborated elements: {missing or 'Core predicate-argument binding'}."
            )
