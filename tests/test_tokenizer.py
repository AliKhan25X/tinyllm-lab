from pathlib import Path
import tempfile
import unittest

from tinyllm_lab.tokenizer import BPETokenizer


class TokenizerTest(unittest.TestCase):
    def test_round_trip_and_save_load(self):
        texts = [
            "attention attention retrieval",
            "retrieval helps language models",
            "language models use tokens",
        ]
        tokenizer = BPETokenizer().train(texts, vocab_size=80, min_pair_freq=1)
        ids = tokenizer.encode("attention retrieval", add_special_tokens=True)

        self.assertIn("attention", tokenizer.decode(ids))
        self.assertIn("retrieval", tokenizer.decode(ids))

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "tokenizer.json"
            tokenizer.save(path)
            loaded = BPETokenizer.load(path)

        self.assertEqual(ids, loaded.encode("attention retrieval", add_special_tokens=True))


if __name__ == "__main__":
    unittest.main()
