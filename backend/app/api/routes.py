"""API route definitions for VeriGraph."""
from typing import List
from fastapi import APIRouter, HTTPException
from app.models.schemas import (
    HealthCheckResponse, 
    VerificationRequest, 
    AnalyzedClaim, 
    AtomicClaim,
    KnowledgeGraphData
)
from app.config import settings
from app.services.preprocessing import get_nlp
from app.services.claim_decomposer import ClaimDecomposer
from app.services.srl_service import SRLService
from app.services.attribute_extractor import AttributeExtractor
from app.services.event_extractor import EventExtractor
from app.services.graph_builder import ClaimGraphBuilder

router = APIRouter()

# Initialize NLP and Graph singletons for request handling
decomposer = ClaimDecomposer()
srl_service = SRLService()
attr_extractor = AttributeExtractor()
event_extractor = EventExtractor()
graph_builder = ClaimGraphBuilder()


@router.get("/health", response_model=HealthCheckResponse)
def health_check():
    """Verify backend health and status of underlying NLP engines."""
    nlp = get_nlp()
    nlp_status = "ready" if nlp is not None else "unavailable"

    return HealthCheckResponse(
        status="healthy",
        project=settings.PROJECT_NAME,
        version=settings.PROJECT_VERSION,
        services={
            "api": "online",
            "spacy": nlp_status,
            "tavily_configured": "yes" if bool(settings.TAVILY_API_KEY and settings.TAVILY_API_KEY != "tvly-your-api-key-here") else "no",
        }
    )


@router.post("/analyze-claims", response_model=List[AnalyzedClaim])
def analyze_claims(request: VerificationRequest):
    """Decompose input LLM response into atomic claims and perform SRL, event, and attribute extraction."""
    if not request.text or not request.text.strip():
        raise HTTPException(status_code=400, detail="Input text cannot be empty.")

    atomic_claims = decomposer.decompose(request.text)
    if not atomic_claims:
        raise HTTPException(status_code=400, detail="Could not extract any verifiable atomic factual claims.")

    analyzed: List[AnalyzedClaim] = []
    for claim in atomic_claims:
        roles = srl_service.extract_roles(claim.text)
        attributes = attr_extractor.extract_attributes(claim.text)
        event = event_extractor.extract_event(roles, attributes)

        analyzed.append(
            AnalyzedClaim(
                claim=claim,
                semantic_roles=roles,
                event=event,
                attributes=attributes
            )
        )

    return analyzed


@router.post("/build-graphs", response_model=List[KnowledgeGraphData])
def build_claim_graphs(request: VerificationRequest):
    """Decompose text, extract semantic roles, and construct Knowledge Graphs for all claims."""
    analyzed_list = analyze_claims(request)
    graphs: List[KnowledgeGraphData] = []
    for analyzed in analyzed_list:
        kg = graph_builder.build_claim_graph(analyzed)
        graphs.append(kg)
    return graphs
