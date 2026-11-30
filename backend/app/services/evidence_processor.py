"""Evidence Processor service for analyzing external evidence and constructing Evidence Knowledge Graphs."""
import re
from typing import List, Optional, Tuple, Dict, Any
import spacy
from app.services.preprocessing import get_nlp
from app.services.srl_service import SRLService
from app.services.attribute_extractor import AttributeExtractor
from app.services.event_extractor import EventExtractor
from app.services.graph_builder import ClaimGraphBuilder
from app.models.schemas import (
    AnalyzedClaim,
    AtomicClaim,
    KnowledgeGraphData,
)


class EvidenceProcessor:
    """Processes retrieved text passages, extracts semantic representations, and builds Evidence KGs."""

    def __init__(
        self,
        nlp: Optional[spacy.language.Language] = None,
        srl_service: Optional[SRLService] = None,
        attr_extractor: Optional[AttributeExtractor] = None,
        event_extractor: Optional[EventExtractor] = None,
        graph_builder: Optional[ClaimGraphBuilder] = None,
    ):
        self.nlp = nlp or get_nlp()
        self.srl = srl_service or SRLService(self.nlp)
        self.attr = attr_extractor or AttributeExtractor(self.nlp)
        self.event = event_extractor or EventExtractor()
        self.builder = graph_builder or ClaimGraphBuilder()

    def find_best_sentence(self, claim: AnalyzedClaim, text: str) -> str:
        """Identify the most relevant sentence in the text targeting the claim's core propositions."""
        doc = self.nlp(text.strip())
        sentences = [sent.text.strip() for sent in doc.sents if len(sent.text.strip().split()) >= 3]
        
        if not sentences:
            return text.strip()
        if len(sentences) == 1:
            return sentences[0]

        claim_roles = claim.semantic_roles
        claim_attrs = claim.attributes
        claim_lemma = claim_roles.predicate_lemma.lower()
        
        # Build keywords from claim
        claim_keywords = set()
        if claim_roles.agent:
            claim_keywords.update(re.findall(r"\w+", claim_roles.agent.lower()))
        if claim_roles.patient:
            claim_keywords.update(re.findall(r"\w+", claim_roles.patient.lower()))
        if claim_roles.recipient:
            claim_keywords.update(re.findall(r"\w+", claim_roles.recipient.lower()))
        for ent in claim_attrs.entities:
            claim_keywords.update(re.findall(r"\w+", ent.get("text", "").lower()))
        
        # Stopword filtering
        stopwords = {"the", "a", "an", "in", "on", "at", "to", "for", "of", "and", "or", "by", "is", "was", "were", "are"}
        claim_keywords = {w for w in claim_keywords if w not in stopwords and len(w) > 2}

        best_sent = sentences[0]
        best_score = -1.0

        for sent in sentences:
            sent_lower = sent.lower()
            sent_doc = self.nlp(sent)
            sent_lemmas = {tok.lemma_.lower() for tok in sent_doc if not tok.is_stop and not tok.is_punct}
            sent_tokens = set(re.findall(r"\w+", sent_lower))

            score = 0.0

            # Predicate match bonus
            if claim_lemma and (claim_lemma in sent_lemmas or claim_roles.predicate.lower() in sent_lower):
                score += 3.0

            # Entity / participant token overlap
            common_kw = claim_keywords.intersection(sent_tokens)
            score += len(common_kw) * 2.0

            # Year overlap
            for yr in claim_attrs.years:
                if yr in sent:
                    score += 1.5

            if score > best_score:
                best_score = score
                best_sent = sent

        return best_sent

    def process_passage(
        self,
        claim: AnalyzedClaim,
        passage_text: str,
    ) -> Tuple[AnalyzedClaim, KnowledgeGraphData]:
        """
        Extract the most salient sentence from the evidence passage,
        perform PropBank SRL, attribute extraction, and event classification,
        then build an Evidence Knowledge Graph.
        """
        best_sentence = self.find_best_sentence(claim, passage_text)

        # 1. Semantic extraction on the selected evidence sentence
        roles = self.srl.extract_roles(best_sentence)
        attrs = self.attr.extract_attributes(best_sentence)
        event = self.event.extract_event(roles, attrs)

        # 2. Package as AnalyzedClaim
        ev_id = f"ev_{claim.claim.id}"
        atomic = AtomicClaim(
            id=ev_id,
            text=best_sentence,
            source_sentence=best_sentence,
            index=claim.claim.index
        )
        analyzed_evidence = AnalyzedClaim(
            claim=atomic,
            semantic_roles=roles,
            event=event,
            attributes=attrs
        )

        # 3. Construct Evidence Knowledge Graph
        evidence_graph = self.builder.build_graph(analyzed_evidence, graph_type="EVIDENCE")

        return analyzed_evidence, evidence_graph
