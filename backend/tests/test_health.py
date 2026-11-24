"""Tests for health check endpoint."""
import unittest
from app.api.routes import health_check
from app.models.schemas import HealthCheckResponse


class TestHealthEndpoint(unittest.TestCase):
    def test_health_check(self):
        """Verify health check handler returns healthy status and services dict."""
        response = health_check()
        self.assertIsInstance(response, HealthCheckResponse)
        self.assertEqual(response.status, "healthy")
        self.assertEqual(response.project, "VeriGraph")
        self.assertIn("services", response.model_dump())
        self.assertEqual(response.services["api"], "online")
        self.assertIn(response.services["spacy"], ("ready", "unavailable"))


if __name__ == "__main__":
    unittest.main()
