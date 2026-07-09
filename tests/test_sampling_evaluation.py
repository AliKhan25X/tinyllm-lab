import unittest

from tinyllm_lab.evaluation import contains_match, exact_match, mean_reciprocal_rank, perplexity, recall_at_k
from tinyllm_lab.sampling import build_bigram_model, generate_text, sample_next


class SamplingEvaluationTest(unittest.TestCase):
    def test_sampling_strategies(self):
        logits = {"a": 4.0, "b": 1.0, "c": 0.5}
        self.assertEqual(sample_next(logits, strategy="greedy"), "a")
        self.assertIn(sample_next(logits, strategy="top-k", top_k=2, seed=1), {"a", "b"})

    def test_bigram_generation(self):
        model = build_bigram_model("language models learn patterns. language models sample tokens.")
        generated = generate_text(model, "language", steps=3, strategy="greedy")
        self.assertTrue(generated.startswith("language models"))

    def test_metrics(self):
        self.assertTrue(exact_match("Answer!", "answer"))
        self.assertTrue(contains_match("retrieval augmented generation", "augmented"))
        self.assertEqual(recall_at_k([3, 2, 1], {1, 4}, 3), 0.5)
        self.assertEqual(mean_reciprocal_rank([3, 2, 1], {1}), 1 / 3)
        self.assertGreater(perplexity([0.5, 0.25]), 1)


if __name__ == "__main__":
    unittest.main()
