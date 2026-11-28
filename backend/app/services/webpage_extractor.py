"""Webpage extraction and passage segmentation service."""
import re
from typing import List
from bs4 import BeautifulSoup
from app.models.schemas import EvidenceSource, EvidencePassage


class WebpageExtractor:
    """Extracts readable article content from web sources and segments it into coherent passages."""

    def __init__(self, target_word_count: int = 100, min_word_count: int = 15):
        self.target_word_count = target_word_count
        self.min_word_count = min_word_count

    def clean_html(self, html_or_text: str) -> str:
        """Strip HTML tags, scripts, styles, and navigational chrome."""
        if not html_or_text:
            return ""

        # If it looks like HTML, parse with BeautifulSoup
        if "<" in html_or_text and ">" in html_or_text:
            soup = BeautifulSoup(html_or_text, "html.parser")
            
            # Remove scripts, styles, navigations, footers
            for elem in soup(["script", "style", "nav", "footer", "header", "aside", "noscript", "svg"]):
                elem.decompose()

            text = soup.get_text(separator=" ")
        else:
            text = html_or_text

        # Normalize whitespace
        cleaned = re.sub(r"\s+", " ", text).strip()
        return cleaned

    def segment_passages(
        self,
        source: EvidenceSource,
        claim_id: str,
        start_counter: int = 1
    ) -> List[EvidencePassage]:
        """Divide the webpage content or snippet into meaningful, verifiable passages."""
        content = source.raw_content or source.snippet or ""
        cleaned_content = self.clean_html(content)

        if not cleaned_content:
            return []

        # Split content into raw sentence-like chunks
        sentences = re.split(r"(?<=[.!?])\s+", cleaned_content)
        passages: List[EvidencePassage] = []
        
        current_chunk: List[str] = []
        current_word_count = 0
        passage_idx = start_counter

        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue

            words = sent.split()
            word_count = len(words)

            current_chunk.append(sent)
            current_word_count += word_count

            # If current chunk has reached the target passage length, save it
            if current_word_count >= self.target_word_count:
                passage_text = " ".join(current_chunk).strip()
                passages.append(
                    EvidencePassage(
                        id=f"pass_{claim_id}_{passage_idx}",
                        text=passage_text,
                        source_url=source.url,
                        source_title=source.title,
                        word_count=current_word_count
                    )
                )
                passage_idx += 1
                current_chunk = []
                current_word_count = 0

        # Handle remaining residual chunk if it meets minimum threshold
        if current_chunk and current_word_count >= self.min_word_count:
            passage_text = " ".join(current_chunk).strip()
            passages.append(
                EvidencePassage(
                    id=f"pass_{claim_id}_{passage_idx}",
                    text=passage_text,
                    source_url=source.url,
                    source_title=source.title,
                    word_count=current_word_count
                )
            )

        # Fallback: if snippet was short and didn't trigger segmentation, return the snippet directly
        if not passages and source.snippet and len(source.snippet.split()) >= self.min_word_count:
            passages.append(
                EvidencePassage(
                    id=f"pass_{claim_id}_{passage_idx}",
                    text=self.clean_html(source.snippet),
                    source_url=source.url,
                    source_title=source.title,
                    word_count=len(source.snippet.split())
                )
            )

        return passages
