import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import requests

from dense_retrieval import DenseIndex, normalize_vectors, reciprocal_rank_fusion
from mock_endpoint import _deterministic_embedding
from ta_bot import TABot


def chunk(cid):
    return {"chunk_id": cid, "paper_id": cid, "title": cid, "text": "evidence"}


class DenseRetrievalTests(unittest.TestCase):
    def test_rrf_ranks_deduplication_and_deterministic_ties(self):
        rows = reciprocal_rank_fusion({"bm25": [chunk("a"), chunk("b"), chunk("b")],
                                       "dense": [chunk("c"), chunk("b")]}, 60, 3)
        self.assertEqual([r["chunk_id"] for r in rows], ["b", "a", "c"])
        self.assertAlmostEqual(rows[0]["rrf_score"], 2 / 62)
        self.assertEqual(rows[0]["ranks"], {"bm25": 2, "dense": 2})

    def test_dense_cosine_cache_reuse_and_invalidation(self):
        with tempfile.TemporaryDirectory() as directory:
            encode = Mock(return_value=np.array([[3, 0], [0, 2]], dtype=np.float32))
            index = DenseIndex([chunk("a"), chunk("b")], ["A", "B"], encode, {"model": "one"}, directory)
            self.assertFalse(index.cache_hit)
            cached = DenseIndex([chunk("a"), chunk("b")], ["A", "B"], encode, {"model": "one"}, directory)
            self.assertTrue(cached.cache_hit)
            self.assertEqual(encode.call_count, 1)
            np.testing.assert_array_equal(index.vectors, cached.vectors)
            cached.encode = Mock(return_value=[[0, 1]])
            self.assertEqual(cached.search("query", 1)[0]["chunk_id"], "b")
            changed_text = DenseIndex([chunk("a"), chunk("b")], ["new A", "B"], encode, {"model": "one"}, directory)
            changed_model = DenseIndex([chunk("a"), chunk("b")], ["A", "B"], encode, {"model": "two"}, directory)
            self.assertNotEqual(index.fingerprint, changed_text.fingerprint)
            self.assertNotEqual(index.fingerprint, changed_model.fingerprint)
            index.cache_path.write_bytes(b"incomplete cache")
            rebuilt = DenseIndex([chunk("a"), chunk("b")], ["A", "B"], encode, {"model": "one"}, directory)
            self.assertFalse(rebuilt.cache_hit)

    def test_invalid_embeddings_and_query_dimensions(self):
        for values in ([[0, 0]], [[float("nan"), 1]], [1, 2]):
            with self.assertRaises(ValueError):
                normalize_vectors(values, 1)
        encode = Mock(side_effect=[[[1, 0]], [[1, 0, 0]]])
        index = DenseIndex([chunk("a")], ["A"], encode, {})
        with self.assertRaises(ValueError):
            index.search("query", 1)

    def test_hybrid_same_query_candidate_depth_and_final_budget(self):
        bot = TABot({"corpus_path": str(Path(__file__).resolve().parents[1] / "corpus"),
                     "model": "answer-model",
                     "retriever": "hybrid", "embedding_model": "embed", "top_k": 1, "candidate_k": 3})
        self.addCleanup(bot.index.close)
        bot._bm25_search = Mock(return_value=[chunk("a"), chunk("b")])
        bot._dense_search = Mock(return_value=[chunk("c"), chunk("b")])
        result = bot._search("same resolved question")
        self.assertEqual([r["chunk_id"] for r in result], ["b"])
        bot._bm25_search.assert_called_once_with("same resolved question", 3)
        bot._dense_search.assert_called_once_with("same resolved question", 3)
        self.assertEqual(len(bot.last_search_audit["fused_ranking"]), 3)

    def test_embedding_endpoint_model_and_timeout(self):
        bot = TABot({"corpus_path": str(Path(__file__).resolve().parents[1] / "corpus"),
                     "model": "answer-model",
                     "endpoint": "http://answer/v1", "embedding_endpoint": "http://embedding",
                     "embedding_model": "embed", "embedding_batch_size": 2})
        self.addCleanup(bot.index.close)
        with patch("ta_bot.requests.post") as post:
            post.return_value.json.return_value = {"data": [
                {"index": 1, "embedding": [0, 1]}, {"index": 0, "embedding": [1, 0]}]}
            np.testing.assert_array_equal(bot._embed_texts(["first", "second"]), [[1, 0], [0, 1]])
            self.assertEqual(post.call_args.args[0], "http://embedding/v1/embeddings")
            self.assertEqual(post.call_args.kwargs["json"]["model"], "answer-model")
            post.side_effect = requests.Timeout()
            with self.assertRaises(TimeoutError):
                bot._embed_texts(["query"])

    def test_unnormalized_mock_and_real_dimensions(self):
        for dimension in (128, 768):
            vectors = np.zeros((2, dimension), dtype=np.float32)
            vectors[0, 0] = 10
            vectors[1, 1] = 500
            query = np.zeros((1, dimension), dtype=np.float32)
            query[0, 0] = 3
            encode = Mock(side_effect=[vectors, query])
            index = DenseIndex([chunk("a"), chunk("b")], ["A", "B"], encode, {})
            self.assertEqual(index.vectors.shape, (2, dimension))
            results = index.search("question", 2)
            self.assertEqual(results[0]["chunk_id"], "a")
            self.assertAlmostEqual(results[0]["cosine_score"], 1)
            self.assertAlmostEqual(results[1]["cosine_score"], 0)

    def test_endpoint_dense_needs_no_separate_embedding_model(self):
        bot = TABot({"corpus_path": str(Path(__file__).resolve().parents[1] / "corpus"),
                     "model": "generation-model", "endpoint": "http://course", "retriever": "dense"})
        self.addCleanup(bot.index.close)
        with patch("ta_bot.requests.post") as post:
            post.return_value.json.return_value = {"data": [{"index": 0, "embedding": [2, 3]}]}
            bot._embed_texts(["question"])
            self.assertEqual(post.call_args.args[0], "http://course/v1/embeddings")
            self.assertEqual(post.call_args.kwargs["json"], {"model": "generation-model", "input": ["question"]})

    def test_mock_vectors_finite_nonzero_and_repeatable(self):
        for i in range(100):
            values = np.asarray(_deterministic_embedding(str(i)))
            self.assertTrue(np.isfinite(values).all())
            self.assertAlmostEqual(float(np.linalg.norm(values)), 1)
            self.assertEqual(values.tolist(), _deterministic_embedding(str(i)))


if __name__ == "__main__":
    unittest.main()
