"""Atomic Claim Decomposer for splitting multi-sentence and compound LLM responses."""
import re
from typing import List
import spacy
from app.services.preprocessing import get_nlp, clean_text
from app.models.schemas import AtomicClaim


class ClaimDecomposer:
    """Decomposes complex paragraphs into atomic, independently verifiable factual claims."""

    def __init__(self, nlp: spacy.language.Language = None):
        self.nlp = nlp or get_nlp()

    def decompose(self, text: str) -> List[AtomicClaim]:
        """Process input text and return a list of self-contained AtomicClaim objects."""
        cleaned = clean_text(text)
        if not cleaned:
            return []

        doc = self.nlp(cleaned)
        claims: List[AtomicClaim] = []
        claim_counter = 1

        for sent in doc.sents:
            sent_text = sent.text.strip()
            if not sent_text:
                continue

            # Attempt clause-level decomposition on the sentence
            decomposed_clauses = self._decompose_sentence(sent)
            
            for clause in decomposed_clauses:
                # Ensure clause ends with proper punctuation
                if not re.search(r"[.!?]$", clause):
                    clause = f"{clause}."
                
                # Check for duplicate claims
                if any(existing.text.lower() == clause.lower() for existing in claims):
                    continue

                claims.append(
                    AtomicClaim(
                        id=f"claim_{claim_counter}",
                        text=clause,
                        source_sentence=sent_text,
                        index=claim_counter - 1,
                    )
                )
                claim_counter += 1

        return claims

    def _decompose_sentence(self, sent: spacy.tokens.Span) -> List[str]:
        """Split compound sentences with coordinate clauses and shared subjects."""
        # Find root verb
        root = [tok for tok in sent if tok.dep_ == "ROOT"]
        if not root:
            return [sent.text.strip()]
        root_verb = root[0]

        # Check for coordinated verbs/auxiliaries (e.g., "discovered ... and received ...", "was ... and wrote ...")
        conj_verbs = [
            tok for tok in sent 
            if tok.dep_ == "conj" and tok.pos_ in ["VERB", "AUX"] and tok.head == root_verb
        ]

        if not conj_verbs:
            # Check for semicolon-separated independent clauses
            if ";" in sent.text:
                parts = [p.strip() for p in sent.text.split(";") if len(p.strip().split()) >= 3]
                if len(parts) > 1:
                    return parts
            return [sent.text.strip()]

        # Extract the subject from the root verb
        root_subjects = [tok for tok in root_verb.children if "subj" in tok.dep_]
        if not root_subjects:
            return [sent.text.strip()]
        
        subj_token = root_subjects[0]
        # Get the full subject phrase (including determiners, compound nouns, etc.)
        subj_subtree = list(subj_token.subtree)
        subj_subtree.sort(key=lambda t: t.i)
        subj_text = "".join(t.text_with_ws for t in subj_subtree).strip()

        clauses = []
        
        # Build first clause (tokens belonging to root verb, excluding the conjunction and conj_verb subtree)
        # Find the conjunction token ('and', 'but') attached to the conjunction
        cc_tokens = [tok for tok in sent if tok.dep_ == "cc" and tok.head == root_verb]
        split_idx = conj_verbs[0].i
        if cc_tokens:
            split_idx = min(split_idx, cc_tokens[0].i)

        first_clause_tokens = [tok for tok in sent if tok.i < split_idx and tok.text not in [",", ";"]]
        first_clause = "".join(tok.text_with_ws for tok in first_clause_tokens).strip()

        if len(first_clause.split()) >= 3:
            clauses.append(first_clause)

        # For each conjunct verb, build an independent clause
        for conj_verb in conj_verbs:
            # Check if this conjunct verb already has its own subject
            conj_subjs = [tok for tok in conj_verb.children if "subj" in tok.dep_]
            
            # Extract tokens in conj_verb's subtree
            conj_tokens = list(conj_verb.subtree)
            conj_tokens.sort(key=lambda t: t.i)
            
            # Remove leading conjunctions or punctuation
            filtered_tokens = [
                tok for tok in conj_tokens 
                if tok.dep_ not in ["cc", "punct"] or tok.text not in ["and", "but", "yet", ",", ";"]
            ]
            
            clause_body = "".join(tok.text_with_ws for tok in filtered_tokens).strip()

            if conj_subjs:
                # Already has subject
                if len(clause_body.split()) >= 3:
                    clauses.append(clause_body)
            else:
                # Prepend the propagated subject
                synthesized = f"{subj_text} {clause_body}".strip()
                if len(synthesized.split()) >= 3:
                    clauses.append(synthesized)

        # If splitting failed to yield multiple valid clauses, return original sentence
        if len(clauses) <= 1:
            return [sent.text.strip()]

        return clauses
