"""Automated Evidence Retrieval service utilizing the Tavily Search API."""
import logging
from typing import List, Optional
import httpx
from app.config import settings
from app.models.schemas import EvidenceSource, SemanticRoles, ExtractedAttributes

logger = logging.getLogger("verigraph.tavily")


class TavilyService:
    """Interfaces with Tavily Search API for evidence retrieval with provenance tracking."""

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or settings.TAVILY_API_KEY
        self.endpoint = "https://api.tavily.com/search"

    def is_configured(self) -> bool:
        """Check if a valid non-placeholder Tavily API key is present."""
        return bool(self.api_key and self.api_key.strip() and self.api_key != "tvly-your-api-key-here")

    def generate_search_query(
        self,
        claim_text: str,
        roles: Optional[SemanticRoles] = None,
        attributes: Optional[ExtractedAttributes] = None
    ) -> str:
        """Formulate an optimal keyword search query from an atomic claim and its semantic roles."""
        query_parts: List[str] = []

        if roles and (roles.agent or roles.patient):
            # Prioritize semantic participants and action
            if roles.agent:
                query_parts.append(roles.agent)
            if roles.predicate:
                query_parts.append(roles.predicate)
            if roles.patient:
                query_parts.append(roles.patient)
            if attributes:
                if attributes.time:
                    query_parts.append(attributes.time)
                elif attributes.years:
                    query_parts.append(attributes.years[0])
                if attributes.location:
                    query_parts.append(attributes.location)
            query = " ".join(query_parts)
        else:
            # Fallback to cleaning the claim text directly
            query = claim_text.rstrip(".?!")

        return query.strip()

    def search(self, query: str, max_results: int = 5) -> List[EvidenceSource]:
        """Execute search on Tavily API and return structured evidence sources."""
        if not self.is_configured():
            logger.warning("Tavily API key is not configured or is a placeholder. Skipping live retrieval.")
            return []

        payload = {
            "api_key": self.api_key,
            "query": query,
            "search_depth": "advanced",
            "include_raw_content": True,
            "max_results": max_results,
        }

        try:
            with httpx.Client(timeout=15.0) as client:
                response = client.post(self.endpoint, json=payload)
                if response.status_code != 200:
                    logger.error(f"Tavily API returned status {response.status_code}: {response.text}")
                    return []

                data = response.json()
                results = data.get("results", [])
                sources: List[EvidenceSource] = []

                for item in results:
                    title = item.get("title", "Untitled Source").strip()
                    url = item.get("url", "").strip()
                    snippet = item.get("content", "").strip()
                    raw_content = item.get("raw_content") or snippet

                    if url and (snippet or raw_content):
                        sources.append(
                            EvidenceSource(
                                title=title,
                                url=url,
                                snippet=snippet,
                                raw_content=raw_content
                            )
                        )
                return sources

        except Exception as exc:
            logger.error(f"Error during Tavily search retrieval: {exc}")
            return []
