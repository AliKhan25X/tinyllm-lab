import unittest

from tinyllm_lab.attention import MultiHeadSelfAttention, causal_mask, scaled_dot_product_attention


class AttentionTest(unittest.TestCase):
    def test_scaled_attention_weights_sum_to_one(self):
        queries = [[1.0, 0.0], [0.0, 1.0]]
        keys = [[1.0, 0.0], [0.0, 1.0]]
        values = [[10.0, 0.0], [0.0, 20.0]]
        output, weights = scaled_dot_product_attention(queries, keys, values, causal_mask(2))

        self.assertEqual(len(output), 2)
        self.assertAlmostEqual(sum(weights[0]), 1.0)
        self.assertEqual(weights[0][1], 0.0)

    def test_multi_head_shape(self):
        block = MultiHeadSelfAttention(embed_dim=4, num_heads=2, seed=3)
        output, weights = block.forward([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])

        self.assertEqual(len(output), 2)
        self.assertEqual(len(output[0]), 4)
        self.assertEqual(len(weights), 2)


if __name__ == "__main__":
    unittest.main()
