"""Attribute Extraction and Normalization service for contextual verification features."""
import re
from typing import Dict, Any, List, Optional
import spacy
from app.services.preprocessing import get_nlp
from app.models.schemas import ExtractedAttributes


class AttributeExtractor:
    """Extracts dates, years, numbers, locations, named entities, and polarity."""

    def __init__(self, nlp: spacy.language.Language = None):
        self.nlp = nlp or get_nlp()
        self.year_pattern = re.compile(r"\b(1[0-9]{3}|20[0-9]{2})\b")
        self.number_pattern = re.compile(r"\b\d+(?:,\d+)*(?:\.\d+)?\b")

    def extract_attributes(self, sentence: str) -> ExtractedAttributes:
        """Extract and normalize all verifiable factual attributes from a claim."""
        doc = self.nlp(sentence.strip())
        
        entities_list: List[Dict[str, str]] = []
        locations: List[str] = []
        temporal_expressions: List[str] = []
        extracted_numbers: List[str] = []

        # 1. Named Entity Extraction
        for ent in doc.ents:
            entities_list.append({
                "text": ent.text.strip(),
                "label": ent.label_,
                "start": ent.start_char,
                "end": ent.end_char
            })
            if ent.label_ in ["GPE", "LOC", "FAC"]:
                locations.append(ent.text.strip())
            elif ent.label_ in ["DATE", "TIME"]:
                temporal_expressions.append(ent.text.strip())
            elif ent.label_ in ["CARDINAL", "QUANTITY", "PERCENT", "MONEY"]:
                extracted_numbers.append(ent.text.strip())

        # 2. Dedicated 4-digit Year Detection (e.g. 1898, 1911)
        years = list(set(self.year_pattern.findall(sentence)))
        years.sort()

        # 3. Dedicated Number Extraction
        all_numeric_matches = self.number_pattern.findall(sentence)
        for num in all_numeric_matches:
            if num not in years and num not in extracted_numbers:
                extracted_numbers.append(num)

        # 4. Canonical Primary Time Selection
        primary_time = None
        if years:
            primary_time = years[0]
        elif temporal_expressions:
            primary_time = temporal_expressions[0]

        # 5. Canonical Primary Location Selection
        primary_loc = locations[0] if locations else None

        # 6. Predicate-Scoped Polarity and Negation Detection
        polarity = "positive"
        negation_tokens = []
        roots = [t for t in doc if t.dep_ == "ROOT"]
        root_tok = roots[0] if roots else None

        # Ignore epistemic hedging phrases ("may or may not", "whether or not")
        has_hedging = bool(re.search(r"\b(may or may not|might or might not|whether or not)\b", sentence, re.IGNORECASE))

        for token in doc:
            is_neg_word = token.dep_ == "neg" or token.lower_ in ["not", "never", "n't", "no", "neither", "nor", "cannot"]
            if not is_neg_word:
                continue

            if has_hedging and token.lower_ == "not":
                continue

            # Scope check: negation attached to root verb, its auxiliaries, or its direct object/complement
            in_root_scope = (
                root_tok is None
                or token.head == root_tok
                or token.head.head == root_tok
                or token.head.dep_ in ["ROOT", "aux", "auxpass", "attr", "dobj", "obj"]
            )
            if in_root_scope:
                polarity = "negative"
                negation_tokens.append(token.text)

        # Look for negative prefix verbs or adverbs (e.g., "failed to", "denied")
        if re.search(r"\b(failed to|denied|refused to|never)\b", sentence, re.IGNORECASE):
            polarity = "negative"

        return ExtractedAttributes(
            time=primary_time,
            years=years,
            location=primary_loc,
            numbers=extracted_numbers,
            entities=entities_list,
            polarity=polarity,
            raw_attributes={
                "all_locations": locations,
                "all_temporals": temporal_expressions,
                "negation_tokens": negation_tokens,
            }
        )
