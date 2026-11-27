"""Tests for API routes including /api/analyze-claims and /api/build-graphs."""
import unittest
from app.api.routes import analyze_claims, build_claim_graphs
from app.models.schemas import VerificationRequest, AnalyzedClaim, KnowledgeGraphData


class TestAPIRoutes(unittest.TestCase):
    def test_analyze_claims_endpoint(self):
        req = VerificationRequest(text="Marie Curie discovered radium in 1898. She received the Nobel Prize in 1911.")
        results = analyze_claims(req)
        self.assertEqual(len(results), 2)
        
        # Validate claim 1
        claim1 = results[0]
        self.assertEqual(claim1.claim.id, "claim_1")
        self.assertEqual(claim1.semantic_roles.predicate_lemma, "discover")
        self.assertIn("Marie Curie", claim1.semantic_roles.agent or "")
        self.assertEqual(claim1.event.event_type, "Discovery")
        self.assertEqual(claim1.attributes.time, "1898")
        
        # Validate claim 2
        claim2 = results[1]
        self.assertEqual(claim2.claim.id, "claim_2")
        self.assertEqual(claim2.event.event_type, "Award")
        self.assertEqual(claim2.attributes.time, "1911")

    def test_build_graphs_endpoint(self):
        req = VerificationRequest(text="Marie Curie discovered radium in 1898 in Paris.")
        graphs = build_claim_graphs(req)
        self.assertEqual(len(graphs), 1)
        kg = graphs[0]
        self.assertEqual(kg.claim_id, "claim_1")
        self.assertGreaterEqual(len(kg.nodes), 4)
        self.assertGreaterEqual(len(kg.edges), 3)
        self.assertIn("nodes", kg.react_flow)
        self.assertIn("edges", kg.react_flow)


if __name__ == "__main__":
    unittest.main()
