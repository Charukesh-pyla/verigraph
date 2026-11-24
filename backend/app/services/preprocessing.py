"""Text preprocessing and shared NLP pipeline manager."""
import re
import spacy
from typing import Optional

_nlp_pipeline: Optional[spacy.language.Language] = None


def get_nlp() -> spacy.language.Language:
    """Retrieve or initialize the cached spaCy language model singleton."""
    global _nlp_pipeline
    if _nlp_pipeline is None:
        try:
            _nlp_pipeline = spacy.load("en_core_web_sm")
        except OSError:
            from spacy.cli import download as spacy_download
            spacy_download("en_core_web_sm")
            _nlp_pipeline = spacy.load("en_core_web_sm")
    return _nlp_pipeline


def clean_text(text: str) -> str:
    """Clean and standardize input text string."""
    if not text:
        return ""
    
    # Standardize unicode quotes and dashes
    cleaned = text.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
    cleaned = cleaned.replace("—", " - ").replace("–", " - ")
    
    # Normalize multiple whitespace and newlines
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def normalize_string(s: str) -> str:
    """Case-fold and strip punctuation for canonical comparison."""
    if not s:
        return ""
    s_clean = re.sub(r"[^\w\s]", "", s).strip().lower()
    return re.sub(r"\s+", " ", s_clean)
