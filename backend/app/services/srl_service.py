"""Semantic Role Labeling (SRL) Service implementing PropBank semantic role extraction."""
import spacy
from typing import Optional, Dict, Any, List
from app.services.preprocessing import get_nlp
from app.models.schemas import SemanticRoles


class SRLService:
    """Extracts PropBank-compliant semantic predicate-argument frames from text."""

    def __init__(self, nlp: spacy.language.Language = None):
        self.nlp = nlp or get_nlp()

    def extract_roles(self, sentence: str) -> SemanticRoles:
        """Analyze a sentence and extract Predicate, Agent, Patient/Theme, Recipient, and Modifiers."""
        doc = self.nlp(sentence.strip())
        
        # 1. Locate the primary predicate verb
        root_tokens = [tok for tok in doc if tok.dep_ == "ROOT"]
        if not root_tokens:
            return SemanticRoles(predicate="is", predicate_lemma="be")

        root = root_tokens[0]
        
        # If the root is an auxiliary or copula, check if there's a verbal or adjectival complement
        predicate_token = root
        if root.pos_ not in ["VERB", "AUX"]:
            # Fallback search for first main verb
            verbs = [t for t in doc if t.pos_ in ["VERB", "AUX"]]
            if verbs:
                predicate_token = verbs[0]

        is_passive = any(tok.dep_ == "auxpass" or tok.dep_ == "nsubjpass" for tok in doc)
        
        agent: Optional[str] = None
        patient: Optional[str] = None
        recipient: Optional[str] = None
        temporal: Optional[str] = None
        location: Optional[str] = None
        manner: Optional[str] = None
        negation: Optional[str] = None
        raw_args: Dict[str, str] = {}

        # 2. Extract arguments based on syntactic dependency & active/passive voice
        if is_passive:
            # Passive: Syntactic subject is ARG1 (Patient/Theme)
            passive_subjs = [t for t in predicate_token.children if t.dep_ == "nsubjpass"]
            if not passive_subjs:
                passive_subjs = [t for t in doc if t.dep_ == "nsubjpass"]
            
            if passive_subjs:
                patient = self._get_subtree_span(passive_subjs[0])
                raw_args["ARG1"] = patient

            # Passive: Agent is introduced via 'by' prepositional phrase (agent/prep -> pobj)
            for prep in predicate_token.children:
                if prep.dep_ in ["agent", "prep"] and prep.text.lower() == "by":
                    pobjs = [t for t in prep.children if t.dep_ == "pobj"]
                    if pobjs:
                        agent = self._get_subtree_span(pobjs[0])
                        raw_args["ARG0"] = agent

        else:
            # Active voice: Syntactic subject is ARG0 (Agent)
            active_subjs = [t for t in predicate_token.children if "subj" in t.dep_]
            if not active_subjs:
                active_subjs = [t for t in doc if "subj" in t.dep_]

            if active_subjs:
                agent = self._get_subtree_span(active_subjs[0])
                raw_args["ARG0"] = agent

            # Active voice: Direct object is ARG1 (Patient/Theme)
            direct_objs = [t for t in predicate_token.children if t.dep_ in ["dobj", "obj"]]
            if direct_objs:
                patient = self._get_subtree_span(direct_objs[0])
                raw_args["ARG1"] = patient
            elif any(t.dep_ in ["attr", "acomp"] for t in predicate_token.children):
                # Copular verb attribute or adjectival complement (e.g. "She was a physicist", "He is vegan")
                attrs = [t for t in predicate_token.children if t.dep_ in ["attr", "acomp"]]
                patient = self._get_subtree_span(attrs[0])
                raw_args["ARG1"] = patient

            # Recipient: Indirect object / dative
            datives = [t for t in predicate_token.children if t.dep_ in ["dative", "iobj"]]
            if datives:
                recipient = self._get_subtree_span(datives[0])
                raw_args["ARG2"] = recipient

        # 3. Check for prepositional arguments (Recipient, Location, Temporal)
        for prep in predicate_token.children:
            if prep.dep_ == "prep":
                pobjs = [t for t in prep.children if t.dep_ == "pobj"]
                if not pobjs:
                    continue
                pobj_span = self._get_subtree_span(pobjs[0])
                prep_phrase = f"{prep.text} {pobj_span}"

                # Recipient through "to" or "for"
                if prep.text.lower() in ["to", "for"] and not recipient:
                    # If pobj is a person or organization
                    if pobjs[0].ent_type_ in ["PERSON", "ORG"]:
                        recipient = pobj_span
                        raw_args["ARG2"] = recipient

                # Temporal adjuncts
                if prep.text.lower() in ["in", "on", "at", "during", "before", "after", "since"]:
                    if any(t.ent_type_ in ["DATE", "TIME"] for t in pobjs[0].subtree) or any(t.shape_.isdigit() for t in pobjs[0].subtree):
                        temporal = pobj_span
                        raw_args["ARGM-TMP"] = temporal

                # Location adjuncts
                if prep.text.lower() in ["in", "at", "from", "near"]:
                    if any(t.ent_type_ in ["GPE", "LOC", "FAC"] for t in pobjs[0].subtree) and not location:
                        location = pobj_span
                        raw_args["ARGM-LOC"] = location

        # 4. Check for adverbial modifiers (Temporal, Manner, Negation)
        for adv in predicate_token.children:
            if adv.dep_ == "neg":
                negation = adv.text
                raw_args["ARGM-NEG"] = negation
            elif adv.dep_ in ["advmod", "npadvmod"]:
                if any(t.ent_type_ in ["DATE", "TIME"] for t in adv.subtree) and not temporal:
                    temporal = self._get_subtree_span(adv)
                    raw_args["ARGM-TMP"] = temporal
                elif adv.pos_ == "ADV" and not manner:
                    manner = adv.text
                    raw_args["ARGM-MNR"] = manner

        # 5. Extract multi-word predicate / phrasal verbs (e.g. "awarded", "took place")
        pred_tokens = [predicate_token]
        # Include verb particles (e.g., "carried out", "set up")
        particles = [t for t in predicate_token.children if t.dep_ == "prt"]
        pred_tokens.extend(particles)
        pred_tokens.sort(key=lambda t: t.i)
        pred_text = " ".join(t.text for t in pred_tokens)

        return SemanticRoles(
            predicate=pred_text,
            predicate_lemma=predicate_token.lemma_.lower(),
            agent=agent,
            patient=patient,
            recipient=recipient,
            temporal=temporal,
            location=location,
            manner=manner,
            negation=negation,
            is_passive=is_passive,
            raw_arguments=raw_args,
        )

    def _get_subtree_span(self, token: spacy.tokens.Token) -> str:
        """Extract the full phrase subtree belonging to a token, excluding trailing punctuation."""
        subtree_tokens = list(token.subtree)
        # Sort by linear index in sentence
        subtree_tokens.sort(key=lambda t: t.i)
        # Exclude trailing commas or periods
        while subtree_tokens and subtree_tokens[-1].pos_ == "PUNCT":
            subtree_tokens.pop()
        return "".join(t.text_with_ws for t in subtree_tokens).strip()
