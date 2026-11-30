"""Knowledge Graph construction service using NetworkX for Semantic Role Graphs."""
import re
from typing import Dict, Any, List, Optional
import networkx as nx
from app.models.schemas import (
    AnalyzedClaim,
    KnowledgeGraphData,
    GraphNode,
    GraphEdge,
    ReactFlowNode,
    ReactFlowEdge,
)


class ClaimGraphBuilder:
    """Constructs directed semantic Knowledge Graphs using NetworkX from analyzed claims."""

    def __init__(self):
        pass

    def build_claim_graph(self, analyzed: AnalyzedClaim) -> KnowledgeGraphData:
        """Construct a NetworkX directed graph from an AnalyzedClaim and serialize it."""
        return self.build_graph(analyzed, graph_type="CLAIM")

    def build_graph(self, analyzed: AnalyzedClaim, graph_type: str = "CLAIM") -> KnowledgeGraphData:
        """Construct a NetworkX directed graph from an AnalyzedClaim (or Evidence) and serialize it."""
        claim = analyzed.claim
        roles = analyzed.semantic_roles
        event = analyzed.event
        attrs = analyzed.attributes

        # 1. Initialize NetworkX Directed Graph
        G = nx.DiGraph(
            claim_id=claim.id,
            claim_text=claim.text,
            event_type=event.event_type,
            polarity=attrs.polarity,
            graph_type=graph_type
        )

        prefix = "ev_" if graph_type == "EVIDENCE" else ""
        claim_slug = prefix + re.sub(r"[^\w]", "_", claim.id).lower()

        # 2. Add Central Event Node
        event_node_id = f"event_{claim_slug}_{self._slugify(event.event_type)}"
        event_label = f"{event.event_type}\n({roles.predicate})"
        
        G.add_node(
            event_node_id,
            label=event_label,
            node_type="EVENT",
            sub_type=event.event_type,
            predicate=roles.predicate,
            predicate_lemma=roles.predicate_lemma,
            polarity=attrs.polarity,
            claim_id=claim.id
        )

        # 3. Add Core Role Nodes and Edges
        # Agent (ARG0)
        if roles.agent:
            agent_id = f"{prefix}entity_{self._slugify(roles.agent)}"
            G.add_node(
                agent_id,
                label=roles.agent,
                node_type="ENTITY",
                sub_type="AGENT",
                canonical_name=roles.agent.strip()
            )
            G.add_edge(agent_id, event_node_id, relation="AGENT", id=f"e_{agent_id}_{event_node_id}")

        # Patient / Theme (ARG1)
        if roles.patient:
            patient_id = f"{prefix}entity_{self._slugify(roles.patient)}"
            G.add_node(
                patient_id,
                label=roles.patient,
                node_type="ENTITY",
                sub_type="THEME",
                canonical_name=roles.patient.strip()
            )
            G.add_edge(event_node_id, patient_id, relation="THEME", id=f"e_{event_node_id}_{patient_id}")

        # Recipient (ARG2)
        if roles.recipient:
            recip_id = f"{prefix}entity_{self._slugify(roles.recipient)}"
            G.add_node(
                recip_id,
                label=roles.recipient,
                node_type="ENTITY",
                sub_type="RECIPIENT",
                canonical_name=roles.recipient.strip()
            )
            G.add_edge(event_node_id, recip_id, relation="RECIPIENT", id=f"e_{event_node_id}_{recip_id}")

        # 4. Add Contextual Attribute Nodes and Edges
        # Time / Years
        time_val = attrs.time or (attrs.years[0] if attrs.years else roles.temporal)
        if time_val:
            time_id = f"attr_{claim_slug}_time_{self._slugify(time_val)}"
            G.add_node(
                time_id,
                label=time_val,
                node_type="ATTRIBUTE",
                sub_type="TIME",
                normalized_value=time_val
            )
            G.add_edge(event_node_id, time_id, relation="TIME", id=f"e_{event_node_id}_{time_id}")

        # Location
        loc_val = attrs.location or roles.location
        if loc_val:
            loc_id = f"attr_{claim_slug}_loc_{self._slugify(loc_val)}"
            G.add_node(
                loc_id,
                label=loc_val,
                node_type="ATTRIBUTE",
                sub_type="LOCATION",
                normalized_value=loc_val
            )
            G.add_edge(event_node_id, loc_id, relation="LOCATION", id=f"e_{event_node_id}_{loc_id}")

        # Numbers / Quantities
        if attrs.numbers:
            for num in attrs.numbers[:2]:  # Limit to key numbers to prevent graph clutter
                num_id = f"attr_{claim_slug}_num_{self._slugify(num)}"
                G.add_node(
                    num_id,
                    label=num,
                    node_type="ATTRIBUTE",
                    sub_type="QUANTITY",
                    normalized_value=num
                )
                G.add_edge(event_node_id, num_id, relation="QUANTITY", id=f"e_{event_node_id}_{num_id}")

        # 5. Serialize to KnowledgeGraphData & React Flow Format
        return self.serialize_graph(G, claim.id, graph_type)

    def serialize_graph(self, G: nx.DiGraph, claim_id: str, graph_type: str = "CLAIM") -> KnowledgeGraphData:
        """Convert a NetworkX graph into serializable KnowledgeGraphData with React Flow layout."""
        nodes: List[GraphNode] = []
        edges: List[GraphEdge] = []
        rf_nodes: List[Dict[str, Any]] = []
        rf_edges: List[Dict[str, Any]] = []

        # Find central event node for anchor positioning
        event_nodes = [n for n, data in G.nodes(data=True) if data.get("node_type") == "EVENT"]
        central_event_id = event_nodes[0] if event_nodes else list(G.nodes())[0]

        # Layout coordinate assignments (Canvas size ~ 750 x 400)
        positions: Dict[str, Dict[str, float]] = {
            central_event_id: {"x": 320.0, "y": 180.0}
        }

        # Position other nodes relative to the central event
        for u, v, data in G.edges(data=True):
            relation = data.get("relation", "")
            if relation == "AGENT" and u not in positions:
                positions[u] = {"x": 60.0, "y": 180.0}
            elif relation == "THEME" and v not in positions:
                positions[v] = {"x": 580.0, "y": 180.0}
            elif relation == "RECIPIENT" and v not in positions:
                positions[v] = {"x": 540.0, "y": 290.0}
            elif relation == "TIME" and v not in positions:
                positions[v] = {"x": 180.0, "y": 290.0}
            elif relation == "LOCATION" and v not in positions:
                positions[v] = {"x": 320.0, "y": 60.0}
            elif relation == "QUANTITY" and v not in positions:
                positions[v] = {"x": 420.0, "y": 290.0}

        # Fallback coordinates for any remaining unpositioned nodes
        curr_x, curr_y = 60.0, 60.0
        for n in G.nodes():
            if n not in positions:
                positions[n] = {"x": curr_x, "y": curr_y}
                curr_x += 120.0

        # Construct GraphNode and ReactFlowNode objects
        for node_id, data in G.nodes(data=True):
            node_type = data.get("node_type", "ENTITY")
            sub_type = data.get("sub_type", "")
            label = data.get("label", node_id)

            nodes.append(
                GraphNode(
                    id=node_id,
                    label=label,
                    node_type=node_type,
                    sub_type=sub_type,
                    properties=data
                )
            )

            # Styling for React Flow based on node category
            bg_color, border_color, text_color = self._get_node_colors(node_type, sub_type, graph_type)
            rf_nodes.append({
                "id": node_id,
                "data": {
                    "label": label,
                    "node_type": node_type,
                    "sub_type": sub_type,
                    "properties": data
                },
                "position": positions.get(node_id, {"x": 100.0, "y": 100.0}),
                "style": {
                    "background": bg_color,
                    "border": f"1px solid {border_color}",
                    "color": text_color,
                    "borderRadius": "8px",
                    "padding": "10px 14px",
                    "fontSize": "12px",
                    "fontWeight": "500",
                    "boxShadow": "0 4px 6px -1px rgba(0, 0, 0, 0.3)",
                    "textAlign": "center",
                    "minWidth": "110px",
                }
            })

        # Construct GraphEdge and ReactFlowEdge objects
        for u, v, data in G.edges(data=True):
            edge_id = data.get("id", f"e_{u}_{v}")
            rel = data.get("relation", "RELATED_TO")

            edges.append(
                GraphEdge(
                    id=edge_id,
                    source=u,
                    target=v,
                    relation=rel,
                    properties=data
                )
            )

            rf_edges.append({
                "id": edge_id,
                "source": u,
                "target": v,
                "label": rel,
                "animated": data.get("node_type") == "EVENT",
                "style": {
                    "stroke": "#4B5563",
                    "strokeWidth": 2,
                },
                "labelStyle": {
                    "fill": "#9CA3AF",
                    "fontSize": 10,
                    "fontWeight": 600,
                },
                "labelBgStyle": {
                    "fill": "#111827",
                    "fillOpacity": 0.85,
                }
            })

        return KnowledgeGraphData(
            claim_id=claim_id,
            graph_type=graph_type,
            nodes=nodes,
            edges=edges,
            react_flow={"nodes": rf_nodes, "edges": rf_edges},
            summary={
                "total_nodes": len(nodes),
                "total_edges": len(edges),
                "event_nodes": len(event_nodes),
                "entity_nodes": len([n for n in nodes if n.node_type == "ENTITY"]),
                "attribute_nodes": len([n for n in nodes if n.node_type == "ATTRIBUTE"]),
            }
        )

    def reconstruct_graph(self, graph_data: KnowledgeGraphData) -> nx.DiGraph:
        """Reconstruct a NetworkX DiGraph from serialized KnowledgeGraphData."""
        G = nx.DiGraph(claim_id=graph_data.claim_id, graph_type=graph_data.graph_type)
        for node in graph_data.nodes:
            props = dict(node.properties)
            props["label"] = node.label
            props["node_type"] = node.node_type
            props["sub_type"] = node.sub_type
            G.add_node(node.id, **props)
        for edge in graph_data.edges:
            edge_props = dict(edge.properties)
            edge_props["id"] = edge.id
            edge_props["relation"] = edge.relation
            G.add_edge(edge.source, edge.target, **edge_props)
        return G

    def _slugify(self, text: str) -> str:
        """Generate a clean identifier token from arbitrary text."""
        cleaned = re.sub(r"[^\w\s]", "", str(text)).strip().lower()
        return re.sub(r"\s+", "_", cleaned)[:30]

    def _get_node_colors(self, node_type: str, sub_type: str, graph_type: str = "CLAIM") -> tuple:
        """Return (background, border, text) colors for dark theme node styling."""
        if graph_type == "EVIDENCE":
            if node_type == "EVENT":
                return ("#064E3B", "#10B981", "#A7F3D0")  # Emerald / Mint
            elif node_type == "ENTITY":
                return ("#164E63", "#06B6D4", "#A5F3FC")  # Cyan / Teal
            elif node_type == "ATTRIBUTE":
                if sub_type == "TIME":
                    return ("#312E81", "#818CF8", "#E0E7FF")  # Indigo
                elif sub_type == "LOCATION":
                    return ("#4C1D95", "#A855F7", "#F3E8FF")  # Purple
                return ("#1F2937", "#6B7280", "#E5E7EB")
            return ("#111827", "#374151", "#D1D5DB")

        if node_type == "EVENT":
            return ("#1E1B4B", "#6366F1", "#A5B4FC")  # Indigo/Purple
        elif node_type == "ENTITY":
            return ("#0F2942", "#2563EB", "#93C5FD")  # Blue
        elif node_type == "ATTRIBUTE":
            if sub_type == "TIME":
                return ("#2D1F08", "#D97706", "#FDE68A")  # Amber / Gold
            elif sub_type == "LOCATION":
                return ("#2E1026", "#DB2777", "#FBCFE8")  # Pink / Magenta
            return ("#1F2937", "#4B5563", "#E5E7EB")      # Neutral dark gray
        return ("#111827", "#374151", "#D1D5DB")
