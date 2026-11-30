"""API route definitions for VeriGraph."""
from typing import List
from fastapi import APIRouter, HTTPException
from app.models.schemas import (
    HealthCheckResponse, 
    VerificationRequest, 
    AnalyzedClaim, 
    KnowledgeGraphData,
    ClaimEvidenceResult,
    EvidenceSource,
    EvidencePassage,
    RankedEvidencePassage,
    ClaimVerificationResult,
    FullVerificationResponse,
    VerificationVerdict,
)
from app.config import settings
from app.services.preprocessing import get_nlp
from app.services.claim_decomposer import ClaimDecomposer
from app.services.srl_service import SRLService
from app.services.attribute_extractor import AttributeExtractor
from app.services.event_extractor import EventExtractor
from app.services.graph_builder import ClaimGraphBuilder
from app.services.tavily_service import TavilyService
from app.services.webpage_extractor import WebpageExtractor
from app.services.passage_ranker import PassageRanker
from app.services.verification_engine import VerificationEngine

router = APIRouter()

# Initialize singletons for request handling
decomposer = ClaimDecomposer()
srl_service = SRLService()
attr_extractor = AttributeExtractor()
event_extractor = EventExtractor()
graph_builder = ClaimGraphBuilder()
tavily_service = TavilyService()
web_extractor = WebpageExtractor()
passage_ranker = PassageRanker()
verification_engine = VerificationEngine(graph_builder=graph_builder)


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
            "tavily_configured": "yes" if tavily_service.is_configured() else "no",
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


@router.post("/retrieve-evidence", response_model=List[ClaimEvidenceResult])
def retrieve_evidence(request: VerificationRequest):
    """Retrieve external web sources via Tavily, segment into passages, and perform dual TF-IDF and BM25 ranking."""
    analyzed_list = analyze_claims(request)
    evidence_results: List[ClaimEvidenceResult] = []

    for analyzed in analyzed_list:
        claim = analyzed.claim
        roles = analyzed.semantic_roles
        attrs = analyzed.attributes

        # 1. Generate targeted search query
        search_query = tavily_service.generate_search_query(claim.text, roles, attrs)

        # 2. Query Tavily API
        sources = tavily_service.search(search_query, max_results=4)

        # 3. Webpage Content Cleaning & Passage Segmentation
        all_passages: List[EvidencePassage] = []
        passage_counter = 1
        for source in sources:
            passages = web_extractor.segment_passages(source, claim.id, start_counter=passage_counter)
            all_passages.extend(passages)
            passage_counter += len(passages)

        # 4. Dual Ranking (TF-IDF & BM25)
        ranked_passages = passage_ranker.rank_passages(claim.text, all_passages, top_k=5)

        evidence_results.append(
            ClaimEvidenceResult(
                claim_id=claim.id,
                claim_text=claim.text,
                search_query=search_query,
                sources_count=len(sources),
                sources=sources,
                passages_count=len(all_passages),
                ranked_passages=ranked_passages
            )
        )

    return evidence_results


@router.post("/verify", response_model=FullVerificationResponse)
def verify_text(request: VerificationRequest):
    """
    End-to-end factual verification pipeline:
    1. Atomic Claim Decomposition
    2. PropBank Semantic Role Labeling, Event & Attribute Extraction
    3. Claim Knowledge Graph Construction
    4. Tavily External Search & Webpage Extraction
    5. Dual Relevance Ranking (TF-IDF + BM25)
    6. Evidence Semantic Processing & Evidence Knowledge Graph Construction
    7. Multi-level Graph Alignment & Conflict Detection
    8. Deterministic Decision Engine & Explainable Verification Reporting
    """
    analyzed_claims = analyze_claims(request)
    results: List[ClaimVerificationResult] = []

    for analyzed in analyzed_claims:
        claim = analyzed.claim
        roles = analyzed.semantic_roles
        attrs = analyzed.attributes

        # Build Claim Knowledge Graph
        claim_graph = graph_builder.build_claim_graph(analyzed)

        # Retrieve External Evidence via Tavily
        search_query = tavily_service.generate_search_query(claim.text, roles, attrs)
        sources = tavily_service.search(search_query, max_results=4)

        all_passages: List[EvidencePassage] = []
        passage_counter = 1
        for source in sources:
            passages = web_extractor.segment_passages(source, claim.id, start_counter=passage_counter)
            all_passages.extend(passages)
            passage_counter += len(passages)

        ranked_passages = passage_ranker.rank_passages(claim.text, all_passages, top_k=5)

        evidence_result = ClaimEvidenceResult(
            claim_id=claim.id,
            claim_text=claim.text,
            search_query=search_query,
            sources_count=len(sources),
            sources=sources,
            passages_count=len(all_passages),
            ranked_passages=ranked_passages,
        )

        # Verification through Evidence KG & Graph Alignment
        verification_result = verification_engine.verify_claim(
            claim=analyzed,
            evidence=evidence_result,
            claim_graph=claim_graph,
        )
        results.append(verification_result)

    # Compute aggregate counts
    supported_cnt = sum(1 for r in results if r.verdict == VerificationVerdict.SUPPORTED)
    contradicted_cnt = sum(1 for r in results if r.verdict == VerificationVerdict.CONTRADICTED)
    insufficient_cnt = sum(1 for r in results if r.verdict == VerificationVerdict.INSUFFICIENT_EVIDENCE)

    return FullVerificationResponse(
        original_text=request.text,
        total_claims=len(results),
        supported_count=supported_cnt,
        contradicted_count=contradicted_cnt,
        insufficient_evidence_count=insufficient_cnt,
        results=results,
        analyzed_claims=analyzed_claims,
    )
