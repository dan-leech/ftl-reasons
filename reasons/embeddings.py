"""Embedding vectors for nodes, from an OpenAI-compatible endpoint.

Vectors are requested with ``POST {url}/v1/embeddings`` and the body
``{"model": ..., "input": [...]}`` (OpenAI, llama.cpp's server, and other
compatible servers), using only the standard library. They are stored in
the ``node_embeddings`` table keyed by (node_id, model), with the SHA-256
of the text they were computed from, so a node is embedded again only
when its text changes.

Cosine similarity uses numpy when it is importable and plain Python
otherwise.

A similarity is a hint for a reader. It is no ground to merge, retract
or justify a belief.
"""

import hashlib
import json
import math
import os
import sqlite3
import struct
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import datetime, timezone

from .storage import EMBEDDINGS_SCHEMA

try:
    import numpy as _np
except ImportError:  # numpy is optional
    _np = None

ENV_URL = "REASONS_EMBED_URL"
ENV_MODEL = "REASONS_EMBED_MODEL"
ENV_QUERY_PREFIX = "REASONS_EMBED_QUERY_PREFIX"
ENV_API_KEY = "REASONS_EMBED_API_KEY"

DEFAULT_TIMEOUT = 60.0
DEFAULT_BATCH_SIZE = 32

Embedder = Callable[[list[str]], list[list[float]]]


class EmbeddingError(RuntimeError):
    """The embedding endpoint is not configured, does not answer, or answers wrongly."""


def resolve_url(url: str | None) -> str:
    """Return url, or $REASONS_EMBED_URL; raise EmbeddingError if neither is set."""
    url = url or os.environ.get(ENV_URL, "")
    if not url:
        raise EmbeddingError(
            f"no embedding endpoint configured: pass --url or set {ENV_URL} "
            "(e.g. http://localhost:8080 for a local llama.cpp server)"
        )
    return url


def resolve_model(model: str | None) -> str:
    """Return model, or $REASONS_EMBED_MODEL; raise EmbeddingError if neither is set.

    The model's name keys the stored vectors, so vectors of different
    models are never compared.
    """
    model = model or os.environ.get(ENV_MODEL, "")
    if not model:
        raise EmbeddingError(f"no embedding model configured: pass --model or set {ENV_MODEL}")
    return model


def resolve_query_prefix(prefix: str | None) -> str:
    """Return prefix, or $REASONS_EMBED_QUERY_PREFIX, or ''."""
    if prefix is not None:
        return prefix
    return os.environ.get(ENV_QUERY_PREFIX, "")


def endpoint_url(url: str) -> str:
    """Normalise a base URL to its /v1/embeddings endpoint."""
    url = url.rstrip("/")
    if url.endswith("/v1/embeddings"):
        return url
    if url.endswith("/v1"):
        return url + "/embeddings"
    return url + "/v1/embeddings"


def http_embedder(url: str, model: str, timeout: float = DEFAULT_TIMEOUT,
                  api_key: str | None = None) -> Embedder:
    """Return a function that embeds a list of texts through the endpoint at url.

    An API key, if given (or set in $REASONS_EMBED_API_KEY), is sent as a
    bearer token.
    """
    endpoint = endpoint_url(resolve_url(url))
    api_key = api_key if api_key is not None else os.environ.get(ENV_API_KEY, "")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    def embed(texts: list[str]) -> list[list[float]]:
        body = json.dumps({"model": model, "input": list(texts)}).encode("utf-8")
        request = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw = response.read()
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")[:300]
            raise EmbeddingError(f"embedding endpoint {endpoint} returned HTTP {e.code}: {detail}") from e
        except urllib.error.URLError as e:
            raise EmbeddingError(f"embedding endpoint {endpoint} did not answer: {e.reason}") from e
        except (TimeoutError, OSError) as e:
            raise EmbeddingError(f"embedding endpoint {endpoint} did not answer: {e}") from e
        try:
            payload = json.loads(raw.decode("utf-8"))
        except ValueError as e:
            raise EmbeddingError(f"embedding endpoint {endpoint} returned invalid JSON") from e
        return parse_response(payload, len(texts), endpoint)

    return embed


def parse_response(payload, expected: int, endpoint: str = "endpoint") -> list[list[float]]:
    """Extract the vectors, in input order, from an OpenAI-style response."""
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list) or len(data) != expected:
        got = len(data) if isinstance(data, list) else "no"
        raise EmbeddingError(
            f"embedding endpoint {endpoint} returned {got} vector(s) for {expected} input(s)"
        )
    try:
        items = sorted(data, key=lambda item: item.get("index", 0))
        return [[float(x) for x in item["embedding"]] for item in items]
    except (AttributeError, KeyError, TypeError, ValueError) as e:
        raise EmbeddingError(f"embedding endpoint {endpoint} returned a malformed vector") from e


# --- vectors ---


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def pack(vector: list[float]) -> bytes:
    """Pack a vector as little-endian float32."""
    return struct.pack(f"<{len(vector)}f", *vector)


def unpack(blob: bytes, dim: int) -> list[float]:
    return list(struct.unpack(f"<{dim}f", blob))


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def cosine_scores(query: list[float], blobs: list[bytes], dim: int) -> list[float]:
    """Cosine of query against each packed vector of dimension dim."""
    if not blobs:
        return []
    if _np is not None:
        matrix = _np.frombuffer(b"".join(blobs), dtype="<f4").reshape(len(blobs), dim).astype(_np.float64)
        q = _np.asarray(query, dtype=_np.float64)
        norms = _np.linalg.norm(matrix, axis=1) * _np.linalg.norm(q)
        dots = matrix @ q
        scores = _np.divide(dots, norms, out=_np.zeros_like(dots), where=norms > 0)
        return [float(s) for s in scores]
    return [cosine(query, unpack(blob, dim)) for blob in blobs]


# --- storage ---


def _connect(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.executescript(EMBEDDINGS_SCHEMA)
    return conn


def load_vectors(db_path: str, model: str) -> dict[str, tuple[str, int, bytes]]:
    """node_id -> (text_hash, dim, packed vector) for one model."""
    conn = _connect(db_path)
    try:
        rows = conn.execute(
            "SELECT node_id, text_hash, dim, vector FROM node_embeddings WHERE model = ?",
            (model,),
        ).fetchall()
    finally:
        conn.close()
    return {nid: (h, dim, blob) for nid, h, dim, blob in rows}


def embed_texts(
    db_path: str,
    texts: dict[str, str],
    model: str,
    embedder: Embedder,
    batch_size: int = DEFAULT_BATCH_SIZE,
    force: bool = False,
) -> dict:
    """Embed the texts that have no current vector for model, and store them.

    A vector is current when it was computed from the same text (same
    hash). Each batch is committed as it arrives, so an interrupted run
    keeps what it computed.

    Returns: {"embedded": int, "current": int}
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    stored = load_vectors(db_path, model)
    hashes = {nid: text_hash(text) for nid, text in texts.items()}
    todo = [
        nid for nid in sorted(texts)
        if force or nid not in stored or stored[nid][0] != hashes[nid]
    ]
    conn = _connect(db_path)
    try:
        for start in range(0, len(todo), batch_size):
            batch = todo[start:start + batch_size]
            vectors = embedder([texts[nid] for nid in batch])
            if len(vectors) != len(batch):
                raise EmbeddingError(
                    f"embedder returned {len(vectors)} vector(s) for {len(batch)} input(s)"
                )
            now = datetime.now(timezone.utc).isoformat(timespec="seconds")
            with conn:
                for nid, vector in zip(batch, vectors):
                    if not vector:
                        raise EmbeddingError(f"embedder returned an empty vector for {nid}")
                    conn.execute(
                        "INSERT OR REPLACE INTO node_embeddings "
                        "(node_id, model, dim, vector, text_hash, embedded_at) "
                        "VALUES (?, ?, ?, ?, ?, ?)",
                        (nid, model, len(vector), pack(vector), hashes[nid], now),
                    )
    finally:
        conn.close()
    return {"embedded": len(todo), "current": len(texts) - len(todo)}


def prune_vectors(db_path: str, model: str, keep: set[str]) -> int:
    """Delete the model's vectors of nodes not in keep. Returns how many."""
    conn = _connect(db_path)
    try:
        ids = [r[0] for r in conn.execute(
            "SELECT node_id FROM node_embeddings WHERE model = ?", (model,)
        ).fetchall()]
        gone = [nid for nid in ids if nid not in keep]
        with conn:
            conn.executemany(
                "DELETE FROM node_embeddings WHERE model = ? AND node_id = ?",
                [(model, nid) for nid in gone],
            )
    finally:
        conn.close()
    return len(gone)


def rank(
    db_path: str,
    candidates: dict[str, str],
    query_vector: list[float],
    model: str,
    top: int,
) -> dict:
    """Rank candidate nodes (node_id -> text) by cosine to query_vector.

    Only current vectors are ranked: a node with no vector for model is
    counted as missing, one computed from another text or with another
    dimension as stale.

    Returns: {"ranked": [(node_id, score)], "missing": [ids], "stale": [ids]}
    """
    stored = load_vectors(db_path, model)
    dim = len(query_vector)
    ids, blobs, missing, stale = [], [], [], []
    for nid in sorted(candidates):
        row = stored.get(nid)
        if row is None:
            missing.append(nid)
        elif row[0] != text_hash(candidates[nid]) or row[1] != dim:
            stale.append(nid)
        else:
            ids.append(nid)
            blobs.append(row[2])
    scores = cosine_scores(query_vector, blobs, dim)
    ranked = sorted(zip(ids, scores), key=lambda t: (-t[1], t[0]))
    return {"ranked": ranked[:top], "missing": missing, "stale": stale}


# --- output ---


def format_similar(result: dict, format: str = "markdown") -> str:
    """Format the result of api.similar as markdown, json, or names-only."""
    results = result["results"]
    if format == "json":
        return json.dumps(result, indent=2, ensure_ascii=False)
    if format == "names-only":
        return "\n".join(r["id"] for r in results) if results else "No results found."
    if not results:
        return "No results found."
    parts = []
    for r in results:
        parts.append(f"### {r['id']}")
        parts.append(f"**Score:** {r['score']:.4f}  **Status:** {r['truth_value']}")
        parts.append(r["text"])
        parts.append("")
    return "\n".join(parts)
