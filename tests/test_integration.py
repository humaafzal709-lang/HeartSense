import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, MagicMock

from streamlit.testing.v1 import AppTest
from ai_features import generate

class GenerationTests(unittest.TestCase):
    def test_explanation_response(self):
        client = MagicMock()
        client.models.generate_content.return_value = SimpleNamespace(
            text='{"explanation":"This is a demo band.","limitation":"Not a diagnosis."}')
        with patch("google.genai.Client", return_value=client):
            result = generate("explain", {"demo_band": "Low"}, "test-key")
        self.assertEqual(result.limitation, "Not a diagnosis.")
        client.close.assert_called_once()

    def test_quiz_validation(self):
        client = MagicMock()
        client.models.generate_content.return_value = SimpleNamespace(
            text='{"question":"Example?","options":["A"],"correct_index":0,"rationale":"Demo"}')
        with patch("google.genai.Client", return_value=client):
            with self.assertRaises(ValueError):
                generate("quiz", {"topic": "Recall"}, "test-key")
        client.close.assert_called_once()

class InterfaceTests(unittest.TestCase):
    def test_random_profile(self):
        with patch("model.train", return_value=(None, "Demo", {"Demo": .8},
                   {"Accuracy": .8}, [[1, 0], [0, 1]])), patch("model.predict", return_value=.5):
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"),
                                    default_timeout=30).run()
            self.assertFalse(app.exception)
            next(b for b in app.button if b.label == "Generate Random Synthetic Profile").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.session_state["starting_example"], "Random synthetic")
            next(b for b in app.button if b.label == "Calculate Demo Score").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.session_state["score"], .5)

    def test_app_and_prediction(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}):
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"),
                                    default_timeout=120).run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.tabs), 3)
            button = next(b for b in app.button if b.label == "Calculate Demo Score")
            button.click().run(timeout=120)
            self.assertFalse(app.exception)
            self.assertIn("score", app.session_state)
            self.assertTrue(0 <= app.session_state["score"] <= 1)

if __name__ == "__main__":
    unittest.main()
