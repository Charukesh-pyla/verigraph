"""Unit tests for VeriGraph NLP Core Pipeline (Phase 2)."""
import unittest
from app.services.claim_decomposer import ClaimDecomposer
from app.services.srl_service import SRLService
from app.services.attribute_extractor import AttributeExtractor
from app.services.event_extractor import EventExtractor


class TestNLPPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.decomposer = ClaimDecomposer()
        cls.srl = SRLService()
        cls.attr_extractor = AttributeExtractor()
        cls.event_extractor = EventExtractor()

    def test_single_claim_decomposition(self):
        text = "Marie Curie discovered radium in 1898."
        claims = self.decomposer.decompose(text)
        self.assertEqual(len(claims), 1)
        self.assertEqual(claims[0].id, "claim_1")
        self.assertIn("Marie Curie discovered radium in 1898", claims[0].text)

    def test_multi_sentence_decomposition(self):
        text = "Marie Curie discovered radium in 1898. She received the Nobel Prize in Chemistry in 1911."
        claims = self.decomposer.decompose(text)
        self.assertEqual(len(claims), 2)
        self.assertEqual(claims[0].id, "claim_1")
        self.assertEqual(claims[1].id, "claim_2")
        self.assertIn("1898", claims[0].text)
        self.assertIn("1911", claims[1].text)

    def test_compound_sentence_decomposition(self):
        text = "Albert Einstein published the theory of general relativity in 1915 and won the Nobel Prize in Physics in 1921."
        claims = self.decomposer.decompose(text)
        self.assertGreaterEqual(len(claims), 2)
        # Check that the second claim has the subject 'Albert Einstein' synthesized/preserved
        self.assertTrue(any("Albert Einstein" in c.text and "Nobel Prize" in c.text for c in claims))

    def test_srl_active_voice(self):
        sentence = "Marie Curie discovered radium in 1898."
        roles = self.srl.extract_roles(sentence)
        self.assertEqual(roles.predicate_lemma, "discover")
        self.assertFalse(roles.is_passive)
        self.assertIsNotNone(roles.agent)
        self.assertIn("Marie Curie", roles.agent)
        self.assertIsNotNone(roles.patient)
        self.assertIn("radium", roles.patient)

    def test_srl_passive_voice(self):
        sentence = "Radium was discovered by Marie Curie in 1898."
        roles = self.srl.extract_roles(sentence)
        self.assertTrue(roles.is_passive)
        # In passive voice, the agent should still be correctly mapped to Marie Curie
        self.assertIsNotNone(roles.agent)
        self.assertIn("Marie Curie", roles.agent)
        # In passive voice, the patient should be Radium
        self.assertIsNotNone(roles.patient)
        self.assertIn("Radium", roles.patient)

    def test_event_extraction(self):
        sentence = "Marie Curie discovered radium in 1898."
        roles = self.srl.extract_roles(sentence)
        attrs = self.attr_extractor.extract_attributes(sentence)
        event = self.event_extractor.extract_event(roles, attrs)
        self.assertEqual(event.event_type, "Discovery")
        self.assertIn("Marie Curie", event.participants)
        self.assertIn("radium", event.participants)

    def test_award_event_extraction(self):
        sentence = "Marie Curie received the Nobel Prize in Chemistry."
        roles = self.srl.extract_roles(sentence)
        attrs = self.attr_extractor.extract_attributes(sentence)
        event = self.event_extractor.extract_event(roles, attrs)
        self.assertEqual(event.event_type, "Award")

    def test_attribute_extraction_year_and_location(self):
        sentence = "Marie Curie discovered radium in 1898 in Paris."
        attrs = self.attr_extractor.extract_attributes(sentence)
        self.assertIn("1898", attrs.years)
        self.assertEqual(attrs.time, "1898")
        self.assertIsNotNone(attrs.location)
        self.assertEqual(attrs.location, "Paris")
        self.assertEqual(attrs.polarity, "positive")

    def test_attribute_negation_detection(self):
        sentence = "Marie Curie did not discover penicillin in 1928."
        attrs = self.attr_extractor.extract_attributes(sentence)
        self.assertEqual(attrs.polarity, "negative")


if __name__ == "__main__":
    unittest.main()
