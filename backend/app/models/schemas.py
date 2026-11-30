"""Pydantic schemas for request validation, pipeline data contracts, and responses."""
from typing import List, Optional, Dict, Any
from enum import Enum
from pydantic import BaseModel, Field


class HealthCheckResponse(BaseModel):
    status: str = "healthy"
    project: str = "VeriGraph"
    version: str = "1.0.0"
    services: Dict[str, str] = Field(default_factory=dict)


class VerificationRequest(BaseModel):
    text: str = Field(..., min_length=5, description="The LLM-generated response to verify.")


class AtomicClaim(BaseModel):
    id: str = Field(..., description="Unique claim identifier, e.g., claim_1")
    text: str = Field(..., description="The self-contained atomic factual proposition.")
    source_sentence: str = Field(..., description="The original sentence from which this claim was extracted.")
    index: int = Field(0, description="Order index in the decomposed sequence.")


class SemanticRoles(BaseModel):
    predicate: str = Field(..., description="Main action verb or relation.")
    predicate_lemma: str = Field("", description="Base/lemmatized form of the predicate.")
    agent: Optional[str] = Field(None, description="ARG0: Entity performing or instigating the action.")
    patient: Optional[str] = Field(None, description="ARG1: Entity affected, theme, or topic.")
    recipient: Optional[str] = Field(None, description="ARG2: Beneficiary or secondary recipient.")
    temporal: Optional[str] = Field(None, description="ARGM-TMP: Time or date expression.")
    location: Optional[str] = Field(None, description="ARGM-LOC: Geographic or physical location.")
    manner: Optional[str] = Field(None, description="ARGM-MNR: Manner or method.")
    negation: Optional[str] = Field(None, description="ARGM-NEG: Negation particle if present.")
    is_passive: bool = Field(False, description="Whether the original syntax was passive voice.")
    raw_arguments: Dict[str, str] = Field(default_factory=dict, description="Complete dictionary of extracted arguments.")


class ExtractedEvent(BaseModel):
    event_type: str = Field("GenericEvent", description="Semantic category of the event (e.g. Discovery, Award).")
    trigger: str = Field(..., description="Lexical trigger or verb initiating the event.")
    participants: List[str] = Field(default_factory=list, description="Entities involved in the event.")
    main_action: str = Field(..., description="Normalized action representation.")


class ExtractedAttributes(BaseModel):
    time: Optional[str] = Field(None, description="Normalized temporal expression or year.")
    years: List[str] = Field(default_factory=list, description="4-digit calendar years identified.")
    location: Optional[str] = Field(None, description="Extracted city, country, or place.")
    numbers: List[str] = Field(default_factory=list, description="Extracted numerical values.")
    entities: List[Dict[str, Any]] = Field(default_factory=list, description="Named entities with their labels and offsets.")
    polarity: str = Field("positive", description="Polarity of the statement: 'positive' or 'negative'.")
    raw_attributes: Dict[str, Any] = Field(default_factory=dict, description="Raw attribute mapping.")


class AnalyzedClaim(BaseModel):
    claim: AtomicClaim
    semantic_roles: SemanticRoles
    event: ExtractedEvent
    attributes: ExtractedAttributes


# -------------------------------------------------------------
# Knowledge Graph Schemas (Phase 3)
# -------------------------------------------------------------

class GraphNode(BaseModel):
    id: str = Field(..., description="Unique node identifier in the Knowledge Graph.")
    label: str = Field(..., description="Human-readable display text.")
    node_type: str = Field(..., description="Top-level type: 'ENTITY', 'EVENT', or 'ATTRIBUTE'.")
    sub_type: Optional[str] = Field(None, description="Subcategory: e.g. 'PERSON', 'Discovery', 'TIME', 'LOCATION'.")
    properties: Dict[str, Any] = Field(default_factory=dict, description="Associated semantic properties.")


class GraphEdge(BaseModel):
    id: str = Field(..., description="Unique edge identifier.")
    source: str = Field(..., description="Source node id.")
    target: str = Field(..., description="Target node id.")
    relation: str = Field(..., description="Semantic relation type, e.g., 'AGENT', 'THEME', 'TIME'.")
    properties: Dict[str, Any] = Field(default_factory=dict, description="Associated edge metadata.")


class ReactFlowNode(BaseModel):
    id: str
    type: str = "default"
    data: Dict[str, Any]
    position: Dict[str, float]
    style: Optional[Dict[str, Any]] = None


class ReactFlowEdge(BaseModel):
    id: str
    source: str
    target: str
    label: str
    animated: bool = False
    style: Optional[Dict[str, Any]] = None


class KnowledgeGraphData(BaseModel):
    claim_id: str = Field(..., description="ID of the originating claim.")
    graph_type: str = Field("CLAIM", description="Type of graph: 'CLAIM' or 'EVIDENCE'.")
    nodes: List[GraphNode] = Field(default_factory=list)
    edges: List[GraphEdge] = Field(default_factory=list)
    react_flow: Dict[str, Any] = Field(default_factory=dict, description="Nodes and edges formatted for React Flow.")
    summary: Dict[str, Any] = Field(default_factory=dict, description="Summary statistics (node counts, edge counts).")


# -------------------------------------------------------------
# Evidence Retrieval & Ranking Schemas (Phase 4)
# -------------------------------------------------------------

class EvidenceSource(BaseModel):
    title: str = Field(..., description="Title of the retrieved web page.")
    url: str = Field(..., description="Canonical URL of the source.")
    snippet: str = Field("", description="Search snippet or summary returned by Tavily.")
    raw_content: Optional[str] = Field(None, description="Full or extracted article text.")


class EvidencePassage(BaseModel):
    id: str = Field(..., description="Unique passage identifier, e.g., pass_1")
    text: str = Field(..., description="Extracted paragraph or passage text.")
    source_url: str = Field(..., description="Source URL reference.")
    source_title: str = Field(..., description="Source page title.")
    word_count: int = Field(0, description="Word count of this passage.")


class RankedEvidencePassage(BaseModel):
    passage: EvidencePassage
    tfidf_score: float = Field(..., description="TF-IDF cosine similarity score against claim.")
    bm25_score: float = Field(..., description="BM25 probabilistic relevance score against claim.")
    combined_score: float = Field(..., description="Normalized weighted relevance score.")
    rank: int = Field(1, description="Rank position (1-based).")


class ClaimEvidenceResult(BaseModel):
    claim_id: str
    claim_text: str
    search_query: str
    sources_count: int
    sources: List[EvidenceSource] = Field(default_factory=list)
    passages_count: int
    ranked_passages: List[RankedEvidencePassage] = Field(default_factory=list)


# -------------------------------------------------------------
# Graph Alignment & Verification Engine Schemas (Phase 5)
# -------------------------------------------------------------

class VerificationVerdict(str, Enum):
    SUPPORTED = "SUPPORTED"
    CONTRADICTED = "CONTRADICTED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT EVIDENCE"


class GraphAlignmentResult(BaseModel):
    claim_id: str
    matched_components: List[str] = Field(default_factory=list, description="Labels of matched graph components.")
    mismatched_components: List[str] = Field(default_factory=list, description="Labels of conflicting graph components.")
    entity_match: bool = Field(False, description="Whether core actors/entities match.")
    predicate_match: bool = Field(False, description="Whether predicate action aligns.")
    event_type_match: bool = Field(False, description="Whether high-level event taxonomy aligns.")
    temporal_match: Optional[bool] = Field(None, description="True if years align, False if conflict, None if absent.")
    location_match: Optional[bool] = Field(None, description="True if location aligns, False if conflict, None if absent.")
    polarity_match: bool = Field(True, description="Whether affirmative/negative polarity matches.")
    alignment_score: float = Field(0.0, description="Composite semantic graph alignment score [0.0, 1.0].")
    alignment_details: Dict[str, Any] = Field(default_factory=dict, description="Detailed component comparison.")


class ClaimVerificationResult(BaseModel):
    claim_id: str
    claim_text: str
    verdict: VerificationVerdict
    confidence: float = Field(0.0, description="Verification confidence score [0.0, 1.0].")
    explanation: str = Field(..., description="Deterministic explainable reasoning report.")
    claim_graph: KnowledgeGraphData
    evidence_graph: Optional[KnowledgeGraphData] = None
    alignment: GraphAlignmentResult
    top_evidence: Optional[RankedEvidencePassage] = None
    source_url: Optional[str] = None
    source_title: Optional[str] = None


class FullVerificationResponse(BaseModel):
    original_text: str
    total_claims: int
    supported_count: int
    contradicted_count: int
    insufficient_evidence_count: int
    results: List[ClaimVerificationResult]
    analyzed_claims: List[AnalyzedClaim] = Field(default_factory=list)
