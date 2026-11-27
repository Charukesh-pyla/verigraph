"""Pydantic schemas for request validation, pipeline data contracts, and responses."""
from typing import List, Optional, Dict, Any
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
