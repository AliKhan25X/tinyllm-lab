import unittest

from tinyllm_lab.retrieval import VectorIndex


class RetrievalTest(unittest.TestCase):
    def test_search_returns_relevant_document(self):
        index = VectorIndex()
        index.add_many(
            [
                "attention mixes token context",
                "retrieval augmented generation searches documents",
                "sampling controls language model outputs",
            ]
        )

        results = index.search("document retrieval for rag", top_k=2)

        self.assertEqual(results[0]["doc_id"], 1)
        self.assertGreater(results[0]["score"], 0)


if __name__ == "__main__":
    unittest.main()
