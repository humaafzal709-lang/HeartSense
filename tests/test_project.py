import unittest
import random
from unittest.mock import patch

from ai_features import Explanation, Quiz, make_prompt, generate
from model import FEATURES, band, load_data, predict, synthetic_profile, train, validate

EXAMPLES = [
    dict(zip(FEATURES, [45, 0, 2, 120, 190, 0, 0, 155, 0, .5, 2, 0, 3])),
    dict(zip(FEATURES, [62, 1, 4, 150, 270, 1, 1, 115, 1, 2., 1, 2, 7])),
]

class SyntheticProfileTests(unittest.TestCase):
    def test_generated_profiles_are_valid(self):
        rng = random.Random(42)
        profiles = [synthetic_profile(rng) for _ in range(100)]
        self.assertTrue(all(not validate(profile) for profile in profiles))
        self.assertNotEqual(profiles[0], profiles[1])

class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.selected, cls.cv, cls.metrics, cls.matrix = train()

    def test_dataset_shape(self):
        x, y = load_data()
        self.assertEqual(x.shape, (303, 13))
        self.assertEqual(set(y.unique()), {0, 1})

    def test_examples(self):
        for values in EXAMPLES:
            self.assertEqual(validate(values), [])
            self.assertTrue(0 <= predict(self.model, values) <= 1)

    def test_invalid_inputs(self):
        for bad in [dict(EXAMPLES[0], age=-1), dict(EXAMPLES[0], thal=5),
                    dict(EXAMPLES[0], chol=float("nan")), {}]:
            self.assertTrue(validate(bad))
            with self.assertRaises(ValueError):
                predict(self.model, bad)

    def test_band_boundaries(self):
        self.assertEqual([band(v) for v in [0, .349, .35, .649, .65, 1]],
                         ["Low", "Low", "Moderate", "Moderate", "High", "High"])
        with self.assertRaises(ValueError):
            band(1.1)

    def test_metrics(self):
        self.assertEqual(len(self.cv), 3)
        self.assertEqual(int(self.matrix.sum()), 61)
        self.assertTrue(all(0 <= v <= 1 for v in self.metrics.values()))

class AITests(unittest.TestCase):
    def test_prompts(self):
        self.assertIn("demo_band", make_prompt("explain", {"demo_band": "Low"}))
        self.assertIn("Recall", make_prompt("quiz", {"topic": "Recall"}))
        with self.assertRaises(ValueError):
            make_prompt("unknown", {})

    def test_missing_key(self):
        with patch.dict("os.environ", {}, clear=True), patch("streamlit.secrets", {}):
            with self.assertRaises(ValueError):
                generate("explain", {"demo_band": "Low"})

    def test_schema(self):
        self.assertEqual(Explanation(explanation="Example", limitation="Demo").limitation, "Demo")
        quiz = Quiz(question="What is recall?", options=["a", "b", "c", "d"],
                    correct_index=1, rationale="Recall measures sensitivity.")
        self.assertEqual(quiz.correct_index, 1)

if __name__ == "__main__":
    unittest.main()
