"""Graph Alignment service for semantic graph matching and conflict detection."""
import re
from typing import Dict, Any, List, Optional, Tuple, Set
from app.models.schemas import (
    AnalyzedClaim,
    GraphAlignmentResult,
)


class GraphAligner:
    """Aligns Claim Knowledge Graph with Evidence Knowledge Graph to detect factual matches and contradictions."""

    # Lexical synonyms and equivalences for predicates
    SYNONYM_SETS = [
        {"discover", "find", "observe", "detect", "isolate", "unearth", "identify", "reveal"},
        {"win", "receive", "award", "confer", "bestow", "honor", "grant", "obtain"},
        {"invent", "create", "author", "write", "compose", "build", "construct", "develop", "found", "establish", "design"},
        {"die", "pass", "perish", "expire"},
        {"buy", "purchase", "acquire"},
        {"lead", "head", "govern", "rule", "preside"},
    ]

    def __init__(self):
        self.stop_words = {
            "the", "a", "an", "and", "or", "of", "in", "on", "at", "to", "for", 
            "by", "with", "dr", "prof", "mr", "mrs", "ms", "sir", "her", "his"
        }

    def align(self, claim: AnalyzedClaim, evidence: AnalyzedClaim) -> GraphAlignmentResult:
        """Perform multi-level semantic alignment between a claim and retrieved evidence."""
        matched_components: List[str] = []
        mismatched_components: List[str] = []
        details: Dict[str, Any] = {}

        # 1. Entity Alignment
        entity_match, matched_ents, missing_ents = self._align_entities(claim, evidence)
        details["entity_alignment"] = {
            "match": entity_match,
            "matched_entities": matched_ents,
            "unmatched_entities": missing_ents,
        }
        for ent in matched_ents:
            matched_components.append(f"Entity: '{ent}' confirmed in evidence")
        for ent in missing_ents:
            mismatched_components.append(f"Entity: '{ent}' not corroborated in evidence")

        # 2. Predicate Alignment
        pred_match, pred_reason = self._align_predicates(claim, evidence)
        details["predicate_alignment"] = {
            "match": pred_match,
            "reason": pred_reason,
            "claim_predicate": claim.semantic_roles.predicate,
            "evidence_predicate": evidence.semantic_roles.predicate,
        }
        if pred_match:
            matched_components.append(f"Predicate: '{claim.semantic_roles.predicate}' aligns with evidence '{evidence.semantic_roles.predicate}' ({pred_reason})")
        else:
            mismatched_components.append(f"Predicate mismatch: Claim '{claim.semantic_roles.predicate}' does not align with evidence '{evidence.semantic_roles.predicate}'")

        # 3. Event Type Alignment
        event_match = self._align_event_types(claim, evidence, pred_match)
        details["event_alignment"] = {
            "match": event_match,
            "claim_event": claim.event.event_type,
            "evidence_event": evidence.event.event_type,
        }
        if event_match and claim.event.event_type != "GenericEvent":
            matched_components.append(f"Event: Both characterize '{claim.event.event_type}'")

        # 4. Attribute Alignment (Temporal, Location, Numbers)
        temporal_match, temp_msg = self._align_temporal(claim, evidence)
        details["temporal_alignment"] = {
            "match": temporal_match,
            "message": temp_msg,
            "claim_years": claim.attributes.years,
            "evidence_years": evidence.attributes.years,
        }
        if temporal_match is True:
            matched_components.append(f"Temporal: {temp_msg}")
        elif temporal_match is False:
            mismatched_components.append(f"Temporal Conflict: {temp_msg}")

        location_match, loc_msg = self._align_location(claim, evidence)
        details["location_alignment"] = {
            "match": location_match,
            "message": loc_msg,
            "claim_location": claim.attributes.location,
            "evidence_location": evidence.attributes.location,
        }
        if location_match is True:
            matched_components.append(f"Location: {loc_msg}")
        elif location_match is False:
            mismatched_components.append(f"Location Conflict: {loc_msg}")

        # 5. Polarity Alignment
        polarity_match, pol_msg = self._align_polarity(claim, evidence)
        details["polarity_alignment"] = {
            "match": polarity_match,
            "message": pol_msg,
            "claim_polarity": claim.attributes.polarity,
            "evidence_polarity": evidence.attributes.polarity,
        }
        if polarity_match:
            matched_components.append(f"Polarity: Both affirmative/consistent")
        else:
            mismatched_components.append(f"Polarity Contradiction: {pol_msg}")

        # 6. Composite Alignment Score Calculation
        score = self._compute_alignment_score(
            entity_match=entity_match,
            predicate_match=pred_match,
            event_match=event_match,
            temporal_match=temporal_match,
            location_match=location_match,
            polarity_match=polarity_match,
            matched_ents_count=len(matched_ents),
            claim_ents_count=len(matched_ents) + len(missing_ents),
        )

        return GraphAlignmentResult(
            claim_id=claim.claim.id,
            matched_components=matched_components,
            mismatched_components=mismatched_components,
            entity_match=entity_match,
            predicate_match=pred_match,
            event_type_match=event_match,
            temporal_match=temporal_match,
            location_match=location_match,
            polarity_match=polarity_match,
            alignment_score=score,
            alignment_details=details,
        )

    def _align_entities(
        self, claim: AnalyzedClaim, evidence: AnalyzedClaim
    ) -> Tuple[bool, List[str], List[str]]:
        """Identify matching and missing entity participants between claim and evidence."""
        # Gather key entity mentions from claim
        claim_entities: List[str] = []
        if claim.semantic_roles.agent:
            claim_entities.append(claim.semantic_roles.agent)
        if claim.semantic_roles.patient:
            claim_entities.append(claim.semantic_roles.patient)
        for ent in claim.attributes.entities:
            text = ent.get("text", "")
            if text and text not in claim_entities and ent.get("label") not in ["DATE", "TIME", "CARDINAL"]:
                claim_entities.append(text)

        evidence_text = evidence.claim.text.lower()
        evidence_participants = [p.lower() for p in evidence.event.participants]
        if evidence.semantic_roles.agent:
            evidence_participants.append(evidence.semantic_roles.agent.lower())
        if evidence.semantic_roles.patient:
            evidence_participants.append(evidence.semantic_roles.patient.lower())

        matched: List[str] = []
        missing: List[str] = []

        for entity in claim_entities:
            ent_clean = self._clean_token_str(entity)
            if not ent_clean:
                continue

            # Check exact or partial presence in evidence participants or text
            found = False
            # Check against evidence text tokens
            ent_words = set(ent_clean.split()) - self.stop_words
            if not ent_words:
                continue

            # Direct substring check
            if ent_clean in evidence_text or any(ent_clean in p for p in evidence_participants):
                found = True
            elif ent_words:
                # Token overlap check (e.g. "Marie Curie" in "Marie and Pierre Curie")
                ev_tokens = set(self._clean_token_str(evidence_text).split())
                overlap = ent_words.intersection(ev_tokens)
                if len(overlap) / len(ent_words) >= 0.5:
                    found = True

            if found:
                matched.append(entity)
            else:
                missing.append(entity)

        # Entity match is True if at least 1 key entity matches or if 50%+ match
        entity_match = len(matched) > 0 and (len(matched) >= len(missing))
        return entity_match, matched, missing

    def _align_predicates(
        self, claim: AnalyzedClaim, evidence: AnalyzedClaim
    ) -> Tuple[bool, str]:
        """Determine if claim action/predicate aligns with evidence action/predicate."""
        c_lemma = claim.semantic_roles.predicate_lemma.lower()
        e_lemma = evidence.semantic_roles.predicate_lemma.lower()
        c_pred = claim.semantic_roles.predicate.lower()
        e_pred = evidence.semantic_roles.predicate.lower()

        # 1. Exact lemma equality
        if c_lemma and e_lemma and c_lemma == e_lemma:
            return True, "Exact lemma match"

        # 2. Exact word equality
        if c_pred == e_pred:
            return True, "Exact predicate match"

        # 3. Synonym dictionary membership
        for syn_set in self.SYNONYM_SETS:
            if (c_lemma in syn_set or c_pred in syn_set) and (e_lemma in syn_set or e_pred in syn_set):
                return True, f"Synonym match in category: {list(syn_set)[:3]}"

        # 4. Check if claim predicate appears in evidence sentence text
        ev_clean = self._clean_token_str(evidence.claim.text)
        if c_lemma in ev_clean or c_pred in ev_clean:
            return True, "Predicate found in evidence sentence text"

        return False, "Distinct predicates"

    def _align_event_types(
        self, claim: AnalyzedClaim, evidence: AnalyzedClaim, pred_matched: bool
    ) -> bool:
        """Compare high-level event taxonomy categories."""
        c_type = claim.event.event_type
        e_type = evidence.event.event_type

        if c_type == e_type and c_type != "GenericEvent":
            return True
        if pred_matched and (c_type == "GenericEvent" or e_type == "GenericEvent"):
            return True
        return False

    def _align_temporal(
        self, claim: AnalyzedClaim, evidence: AnalyzedClaim
    ) -> Tuple[Optional[bool], str]:
        """
        Verify temporal assertions (years, dates).
        Returns:
            True: Years match/corroborated.
            False: Contradiction detected (e.g. 1903 vs 1898).
            None: No temporal assertions in claim or evidence.
        """
        c_years = claim.attributes.years
        e_years = evidence.attributes.years

        if not c_years or not e_years:
            return None, "No dual temporal attributes to compare"

        # Check for year intersection
        shared_years = set(c_years).intersection(set(e_years))
        if shared_years:
            return True, f"Year {list(shared_years)[0]} confirmed by evidence"

        # If claim asserts a specific year and evidence asserts a different year for the event
        c_year = c_years[0]
        e_year = e_years[0]
        return False, f"Claim specifies {c_year}, but evidence documents {e_year}"

    def _align_location(
        self, claim: AnalyzedClaim, evidence: AnalyzedClaim
    ) -> Tuple[Optional[bool], str]:
        """Verify geographical locations."""
        c_loc = claim.attributes.location
        e_loc = evidence.attributes.location

        if not c_loc or not e_loc:
            return None, "No dual location attributes to compare"

        c_clean = self._clean_token_str(c_loc)
        e_clean = self._clean_token_str(e_loc)

        if c_clean in e_clean or e_clean in c_clean:
            return True, f"Location '{c_loc}' aligns with '{e_loc}'"

        c_tokens = set(c_clean.split()) - self.stop_words
        e_tokens = set(e_clean.split()) - self.stop_words
        if c_tokens and c_tokens.intersection(e_tokens):
            return True, f"Location '{c_loc}' aligns with '{e_loc}'"

        return False, f"Claim specifies '{c_loc}', but evidence specifies '{e_loc}'"

    def _align_polarity(
        self, claim: AnalyzedClaim, evidence: AnalyzedClaim
    ) -> Tuple[bool, str]:
        """Check for affirmative vs negative polarity conflicts."""
        c_pol = claim.attributes.polarity
        e_pol = evidence.attributes.polarity

        c_neg = bool(claim.semantic_roles.negation)
        e_neg = bool(evidence.semantic_roles.negation)

        # Both affirmative or both negative
        if c_pol == e_pol and c_neg == e_neg:
            return True, "Consistent polarity"

        if c_pol != e_pol or c_neg != e_neg:
            return False, f"Polarity conflict: claim is '{c_pol}' (neg={c_neg}) while evidence is '{e_pol}' (neg={e_neg})"

        return True, "Consistent polarity"

    def _compute_alignment_score(
        self,
        entity_match: bool,
        predicate_match: bool,
        event_match: bool,
        temporal_match: Optional[bool],
        location_match: Optional[bool],
        polarity_match: bool,
        matched_ents_count: int,
        claim_ents_count: int,
    ) -> float:
        """Compute normalized composite graph alignment score [0.0, 1.0]."""
        # Fatal contradictions
        if not polarity_match:
            return 0.10
        if temporal_match is False:
            # Significant contradiction penalty: entity & action may match, but assertion is wrong
            return 0.35

        score = 0.0
        total_weight = 0.0

        # 1. Entity Weight (0.40)
        ent_weight = 0.40
        total_weight += ent_weight
        if claim_ents_count > 0:
            score += ent_weight * (matched_ents_count / claim_ents_count)
        elif entity_match:
            score += ent_weight

        # 2. Predicate Weight (0.35)
        pred_weight = 0.35
        total_weight += pred_weight
        if predicate_match:
            score += pred_weight
        elif event_match:
            score += pred_weight * 0.7

        # 3. Temporal Weight (0.15) if present
        if temporal_match is not None:
            temp_weight = 0.15
            total_weight += temp_weight
            if temporal_match is True:
                score += temp_weight

        # 4. Location Weight (0.10) if present
        if location_match is not None:
            loc_weight = 0.10
            total_weight += loc_weight
            if location_match is True:
                score += loc_weight

        normalized_score = score / total_weight if total_weight > 0 else 0.0
        return round(min(max(normalized_score, 0.0), 1.0), 3)

    def _clean_token_str(self, text: str) -> str:
        """Strip punctuation and normalize string to lowercase tokens."""
        return re.sub(r"[^\w\s]", "", str(text)).strip().lower()
