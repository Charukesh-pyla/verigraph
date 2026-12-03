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

        # 5b. Functional Role-Binding Conflict (same predicate + same patient, conflicting agent)
        role_conflict, role_msg = self._detect_role_conflict(claim, evidence, pred_match or event_match)
        details["role_conflict"] = {
            "conflict": role_conflict,
            "message": role_msg,
        }
        if role_conflict:
            mismatched_components.append(f"Role Conflict: {role_msg}")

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
        """Identify matching and missing entity participants, distinguishing core vs optional arguments."""
        # Core arguments: ARG0 (Agent), ARG1 (Patient), and proper/named entities
        core_entities: List[str] = []
        optional_entities: List[str] = []

        def _add_unique(target_list: List[str], val: str):
            val_clean = self._clean_token_str(val)
            if not val_clean:
                return
            # Skip generic temporal/filler noun phrases as core entities
            generic_fillers = {"a time", "time", "the date", "date", "office", "the office"}
            if val_clean in generic_fillers:
                optional_entities.append(val)
                return
            if not any(self._clean_token_str(x) == val_clean for x in target_list):
                target_list.append(val)

        if claim.semantic_roles.agent:
            _add_unique(core_entities, claim.semantic_roles.agent)
        if claim.semantic_roles.patient:
            _add_unique(core_entities, claim.semantic_roles.patient)

        for ent in claim.attributes.entities:
            text = ent.get("text", "")
            if text and ent.get("label") not in ["DATE", "TIME", "CARDINAL"]:
                # Avoid adding a shorter duplicate if a core entity already contains it
                t_clean = self._clean_token_str(text)
                if not any(t_clean in self._clean_token_str(c) for c in core_entities):
                    _add_unique(core_entities, text)

        if claim.semantic_roles.recipient:
            _add_unique(optional_entities, claim.semantic_roles.recipient)

        evidence_text = evidence.claim.text.lower()
        evidence_participants = [p.lower() for p in evidence.event.participants]
        if evidence.semantic_roles.agent:
            evidence_participants.append(evidence.semantic_roles.agent.lower())
        if evidence.semantic_roles.patient:
            evidence_participants.append(evidence.semantic_roles.patient.lower())

        ev_tokens = set(self._clean_token_str(evidence_text).split())

        def _is_present(entity_str: str) -> bool:
            ent_clean = self._clean_token_str(entity_str)
            if not ent_clean:
                return False
            # Strip possessive 's / s for matching (e.g. "platos" -> "plato", "macmillans" -> "macmillan")
            ent_words = set()
            for w in ent_clean.split():
                if w not in self.stop_words:
                    ent_words.add(w)
                    if w.endswith("s") and len(w) > 3:
                        ent_words.add(w[:-1])
            if not ent_words:
                return False
            if ent_clean in evidence_text or any(ent_clean in p for p in evidence_participants):
                return True
            overlap = ent_words.intersection(ev_tokens)
            # Adjust denominator when possessive variants were added
            raw_words = set(ent_clean.split()) - self.stop_words
            return len(overlap) / max(len(raw_words), 1) >= 0.5

        core_matched: List[str] = []
        core_missing: List[str] = []
        for entity in core_entities:
            if _is_present(entity):
                core_matched.append(entity)
            else:
                core_missing.append(entity)

        # Optional arguments contribute to matched/missing reporting without blocking core entity_match
        opt_matched = [e for e in optional_entities if _is_present(e)]
        matched = core_matched + opt_matched
        missing = core_missing

        # Entity match is governed by core arguments (ARG0, ARG1, Named Entities)
        entity_match = len(core_matched) > 0 and (len(core_matched) >= len(core_missing))
        return entity_match, matched, missing

    def _align_predicates(
        self, claim: AnalyzedClaim, evidence: AnalyzedClaim
    ) -> Tuple[bool, str]:
        """Determine if claim action/predicate aligns with evidence action/predicate."""
        c_lemma = claim.semantic_roles.predicate_lemma.lower()
        e_lemma = evidence.semantic_roles.predicate_lemma.lower()
        c_pred = claim.semantic_roles.predicate.lower()
        e_pred = evidence.semantic_roles.predicate.lower()
        ev_clean = self._clean_token_str(evidence.claim.text)
        cl_clean = self._clean_token_str(claim.claim.text)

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

        # 4. Copular / attributive equivalences (e.g., "birthplace was X" vs "was born in X")
        if ("birthplace" in cl_clean or "born" in cl_clean) and ("born" in ev_clean or "birthplace" in ev_clean or "birth" in ev_clean):
            return True, "Birthplace/born semantic equivalence"

        if ("death" in cl_clean or "died" in cl_clean) and ("died" in ev_clean or "death" in ev_clean or "passed away" in ev_clean):
            return True, "Death/died semantic equivalence"

        if ("attend" in c_lemma or "attend" in cl_clean) and ("student" in ev_clean or "studied" in ev_clean or "study" in ev_clean or "academy" in ev_clean):
            return True, "Academic attendance/study equivalence"

        if ("hold" in c_lemma and "office" in cl_clean) and ("prime minister" in ev_clean or "served" in ev_clean or "was" in ev_clean):
            return True, "Office/role copular equivalence"

        if c_lemma == "be" and claim.semantic_roles.patient:
            pat_clean = self._clean_token_str(claim.semantic_roles.patient)
            if pat_clean and pat_clean in ev_clean:
                return True, "Copular attribute corroborated in evidence"

        # 5. Check if claim predicate appears in evidence sentence text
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

    def _extract_month_day(self, text: str) -> Optional[Tuple[str, int]]:
        """Extract (month_lower, day_int) from natural date strings like 'December 19, 1986' or '19 December 1986'."""
        months = (
            "january|february|march|april|may|june|july|august|september|october|november|december"
        )
        m1 = re.search(rf"\b({months})\s+(\d{{1,2}})\b", text, re.IGNORECASE)
        if m1:
            return (m1.group(1).lower(), int(m1.group(2)))
        m2 = re.search(rf"\b(\d{{1,2}})\s+({months})\b", text, re.IGNORECASE)
        if m2:
            return (m2.group(2).lower(), int(m2.group(1)))
        return None

    def _align_temporal(
        self, claim: AnalyzedClaim, evidence: AnalyzedClaim
    ) -> Tuple[Optional[bool], str]:
        """
        Verify temporal assertions (full dates and years).
        Returns:
            True: Dates/years match or are corroborated.
            False: Contradiction detected (e.g. 1903 vs 1898, or Dec 19 vs Dec 29).
            None: No temporal assertions in claim or evidence.
        """
        c_years = claim.attributes.years
        e_years = evidence.attributes.years

        if not c_years or not e_years:
            return None, "No dual temporal attributes to compare"

        # Check for year intersection
        shared_years = set(c_years).intersection(set(e_years))
        if not shared_years:
            return False, f"Claim specifies {c_years[0]}, but evidence documents {e_years[0]}"

        # Same year confirmed — check if both also specify month + day
        c_md = self._extract_month_day(claim.claim.text)
        e_md = self._extract_month_day(evidence.claim.text)
        if c_md and e_md and c_md != e_md:
            return (
                False,
                f"Claim specifies {c_md[0].title()} {c_md[1]}, {list(shared_years)[0]}, "
                f"but evidence documents {e_md[0].title()} {e_md[1]}, {list(shared_years)[0]}",
            )

        return True, f"Year {list(shared_years)[0]} confirmed by evidence"

    def _align_location(
        self, claim: AnalyzedClaim, evidence: AnalyzedClaim
    ) -> Tuple[Optional[bool], str]:
        """Verify geographical locations across all extracted location mentions."""
        c_locs: List[str] = claim.attributes.raw_attributes.get("all_locations") or (
            [claim.attributes.location] if claim.attributes.location else []
        )
        e_locs: List[str] = evidence.attributes.raw_attributes.get("all_locations") or (
            [evidence.attributes.location] if evidence.attributes.location else []
        )

        if not c_locs or not e_locs:
            return None, "No dual location attributes to compare"

        ev_text_clean = self._clean_token_str(evidence.claim.text)

        for c_loc in c_locs:
            c_clean = self._clean_token_str(c_loc)
            if not c_clean:
                continue
            # Match if claim location appears anywhere in evidence text or matches any evidence location
            if c_clean in ev_text_clean:
                return True, f"Location '{c_loc}' confirmed in evidence"
            c_tokens = set(c_clean.split()) - self.stop_words
            for e_loc in e_locs:
                e_clean = self._clean_token_str(e_loc)
                if c_clean in e_clean or e_clean in c_clean:
                    return True, f"Location '{c_loc}' aligns with '{e_loc}'"
                e_tokens = set(e_clean.split()) - self.stop_words
                if c_tokens and c_tokens.intersection(e_tokens):
                    return True, f"Location '{c_loc}' aligns with '{e_loc}'"

        return False, f"Claim specifies '{c_locs[0]}', but evidence specifies '{e_locs[0]}'"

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

    def _detect_role_conflict(
        self, claim: AnalyzedClaim, evidence: AnalyzedClaim, action_bound: bool
    ) -> Tuple[bool, str]:
        """Detect ARG0 agent substitution when action and ARG1 patient match (e.g., ESPN owns Telemundo vs NBCUniversal owns Telemundo)."""
        if not action_bound:
            return False, "Action not bound"

        c_agent = claim.semantic_roles.agent
        e_agent = evidence.semantic_roles.agent
        c_pat = claim.semantic_roles.patient
        e_pat = evidence.semantic_roles.patient

        if not (c_agent and e_agent and c_pat and e_pat):
            return False, "Missing core ARG0/ARG1 roles"

        c_pat_tokens = set(self._clean_token_str(c_pat).split()) - self.stop_words
        e_pat_tokens = set(self._clean_token_str(e_pat).split()) - self.stop_words
        if not (c_pat_tokens and c_pat_tokens.intersection(e_pat_tokens)):
            return False, "Distinct patients"

        # Exclude pronouns ("he", "she", "it", "they") from agent conflict
        pronouns = {"he", "she", "it", "they", "who", "which", "that", "we", "you"}
        c_ag_tokens = set(self._clean_token_str(c_agent).split()) - self.stop_words - pronouns
        e_ag_tokens = set(self._clean_token_str(e_agent).split()) - self.stop_words - pronouns
        if not c_ag_tokens or not e_ag_tokens:
            return False, "Pronominal or empty agent"

        if not c_ag_tokens.intersection(e_ag_tokens):
            # Ensure the claim agent isn't mentioned in the evidence sentence at all
            ev_text_tokens = set(self._clean_token_str(evidence.claim.text).split())
            if not c_ag_tokens.intersection(ev_text_tokens):
                return True, f"Claim attributes action on '{c_pat}' to '{c_agent}', whereas evidence attributes it to '{e_agent}'"

        return False, "Consistent agent"

    def _clean_token_str(self, text: str) -> str:
        """Strip punctuation and normalize string to lowercase tokens."""
        return re.sub(r"[^\w\s]", "", str(text)).strip().lower()
