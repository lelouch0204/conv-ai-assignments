"""Small cosine-similarity index with content-addressed, atomic disk caching."""
import hashlib
import json
import os
import tempfile
from pathlib import Path
from zipfile import BadZipFile

import numpy as np


def normalize_vectors(values, count):
    vectors = np.asarray(values, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] != count or vectors.shape[1] == 0:
        raise ValueError("Embedding response has an invalid shape")
    if not np.isfinite(vectors).all():
        raise ValueError("Embedding response contains non-finite values")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError("Embedding response contains invalid or zero vectors")
    return vectors / norms


class DenseIndex:
    def __init__(self, chunks, texts, encode, identity, cache_dir=None):
        self.chunks = chunks
        self.encode = encode
        self.ids = [chunk["chunk_id"] for chunk in chunks]
        metadata = {"format": 1, "identity": identity, "ids": self.ids, "texts": texts}
        self.fingerprint = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
        self.cache_path = Path(cache_dir) / f"{self.fingerprint}.npz" if cache_dir else None
        self.cache_hit = False
        if self.cache_path and self.cache_path.exists():
            try:
                with np.load(self.cache_path, allow_pickle=False) as data:
                    if str(data["fingerprint"].item()) != self.fingerprint or data["ids"].tolist() != self.ids:
                        raise ValueError("Embedding cache identity mismatch")
                    cached = np.asarray(data["vectors"], dtype=np.float32)
                    normalize_vectors(cached, len(chunks))  # Validate without renormalizing saved values.
                    if not np.allclose(np.linalg.norm(cached, axis=1), 1, atol=1e-5):
                        raise ValueError("Embedding cache is not normalized")
                    self.vectors = cached
                self.cache_hit = True
            except (ValueError, KeyError, OSError, EOFError, BadZipFile):
                self.cache_hit = False
        if not self.cache_hit:
            self.vectors = normalize_vectors(encode(texts), len(chunks))
            if self.cache_path:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                # Concurrent runs may build the same cache; readers see only a
                # complete file and each writer owns its temporary file.
                with tempfile.NamedTemporaryFile(dir=self.cache_path.parent, suffix=".npz", delete=False) as tmp:
                    temporary = Path(tmp.name)
                try:
                    np.savez(temporary, vectors=self.vectors, ids=np.asarray(self.ids), fingerprint=self.fingerprint)
                    os.replace(temporary, self.cache_path)
                finally:
                    temporary.unlink(missing_ok=True)

    def search(self, query, limit):
        vector = normalize_vectors(self.encode([query]), 1)
        if vector.shape[1] != self.vectors.shape[1]:
            raise ValueError("Query and corpus embedding dimensions differ; check embedding model/revision")
        scores = self.vectors @ vector[0]
        order = sorted(range(len(self.chunks)), key=lambda i: (-float(scores[i]), self.ids[i]))[:limit]
        return [{**self.chunks[i], "cosine_score": float(scores[i])} for i in order]


def reciprocal_rank_fusion(rankings, constant, limit):
    """Rank unique chunk IDs; a missing result contributes zero for that list."""
    scores, chunks, ranks = {}, {}, {}
    for source, rows in rankings.items():
        seen = set()
        for rank, row in enumerate(rows, 1):
            cid = row["chunk_id"]
            if cid in seen:
                continue
            seen.add(cid)
            chunks[cid] = {**chunks.get(cid, {}), **row}
            scores[cid] = scores.get(cid, 0) + 1 / (constant + rank)
            ranks.setdefault(cid, {})[source] = rank
    ordered = sorted(scores, key=lambda cid: (-scores[cid], cid))
    return [{**chunks[cid], "rrf_score": scores[cid], "ranks": ranks[cid]} for cid in ordered[:limit]]
