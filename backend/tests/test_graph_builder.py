"""Unit tests for Phase 3: Claim Knowledge Graph Construction."""
import unittest
import networkx as nx
from app.services.claim_decomposer import ClaimDecomposer
from app.services.srl_service import SRLService
from app.services.attribute_extractor import AttributeExtractor
from app.services.event_extractor import EventExtractor
from app.services.graph_builder import ClaimGraphBuilder
from app.models.schemas import AnalyzedClaim


class TestClaimGraphBuilder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.decomposer = ClaimDecomposer()
        cls.srl = SRLService()
        cls.attr_extractor = AttributeExtractor()
        cls.event_extractor = EventExtractor()
        cls.graph_builder = ClaimGraphBuilder()

    def test_claim_knowledge_graph_construction(self):
        sentence = "Marie Curie discovered radium in 1898 in Paris."
        claims = self.decomposer.decompose(sentence)
        self.assertEqual(len(claims), 1)

        claim = claims[0]
        roles = self.srl.extract_roles(claim.text)
        attrs = self.attr_extractor.extract_attributes(claim.text)
        event = self.event_extractor.extract_event(roles, attrs)

        analyzed = AnalyzedClaim(
            claim=claim,
            semantic_roles=roles,
            event=event,
            attributes=attrs
        )

        kg_data = self.graph_builder.build_claim_graph(analyzed)

        self.assertEqual(kg_data.claim_id, "claim_1")
        self.assertEqual(kg_data.graph_type, "CLAIM")
        self.assertGreater(len(kg_data.nodes), 3)
        self.assertGreater(len(kg_data.edges), 2)

        # Check node types
        node_types = {n.node_type for n in kg_data.nodes}
        self.assertIn("EVENT", node_types)
        self.assertIn("ENTITY", node_types)
        self.assertIn("ATTRIBUTE", node_types)

        # Check edge relations
        relations = {e.relation for e in kg_data.edges}
        self.assertIn("AGENT", relations)
        self.assertIn("THEME", relations)
        self.assertIn("TIME", relations)
        self.assertIn("LOCATION", relations)

        # Check React Flow serialization
        self.assertIn("nodes", kg_data.react_flow)
        self.assertIn("edges", kg_data.react_flow)
        self.assertEqual(len(kg_data.react_flow["nodes"]), len(kg_data.nodes))
        self.assertEqual(len(kg_data.react_flow["edges"]), len(kg_data.edges))

        # Check that coordinates are present
        for rf_node in kg_data.react_flow["nodes"]:
            self.assertIn("position", rf_node)
            self.assertIn("x", rf_node["position"])
            self.assertIn("y", rf_node["position"])

    def test_reconstruct_networkx_graph(self):
        sentence = "Alexander Fleming discovered penicillin in 1928."
        claims = self.decomposer.decompose(sentence)
        analyzed = AnalyzedClaim(
            claim=claims[0],
            semantic_roles=self.srl.extract_roles(claims[0].text),
            event=self.event_extractor.extract_event(
                self.srl.extract_roles(claims[0].text),
                self.attr_extractor.extract_attributes(claims[0].text)
            ),
            attributes=self.attr_extractor.extract_attributes(claims[0].text)
        )

        kg_data = self.graph_builder.build_claim_graph(analyzed)
        nx_graph = self.graph_builder.reconstruct_graph(kg_data)

        self.assertIsInstance(nx_graph, nx.DiGraph)
        self.assertEqual(nx_graph.number_of_nodes(), len(kg_data.nodes))
        self.assertEqual(nx_graph.number_of_edges(), len(kg_data.edges))


if __name__ == "__main__":
    unittest.main()
