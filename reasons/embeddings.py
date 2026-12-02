"""Embedding vectors for nodes, from an OpenAI-compatible endpoint.

Vectors are requested with ``POST {url}/v1/embeddings`` and the body
``{"model": ..., "input": [...]}`` (OpenAI, llama.cpp's server, and other
compatible servers), using only the standard library. They are stored in
the ``node_embeddings`` table keyed by (node_id, model), with the SHA-256
of the text they were computed from, so a node is embedded again only
when its text changes.

Some local servers have returned altered vectors for the items of a
multi-input request (seen with a llama.cpp server run with more than one
slot): the same text came back at a cosine well below 1 against its own
embedding taken alone. So texts are sent one per request by default,
strictly in sequence, and a larger batch is admitted only after a
fidelity check that compares each text embedded alone with the same text
in a batch. Vectors are L2-normalised on receipt, and every vector of a
model must have the dimension of the vectors already stored for it.

Cosine similarity is computed in plain Python: about 0.4 s for 5000
vectors of dimension 1024 on a laptop, which is enough for a belief store.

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

ENV_URL = "REASONS_EMBED_URL"
ENV_MODEL = "REASONS_EMBED_MODEL"
ENV_QUERY_PREFIX = "REASONS_EMBED_QUERY_PREFIX"
ENV_API_KEY = "REASONS_EMBED_API_KEY"

DEFAULT_TIMEOUT = 60.0
DEFAULT_BATCH_SIZE = 1
DEFAULT_FIDELITY_THRESHOLD = 0.999
FIDELITY_SAMPLE_SIZE = 4

# Used by the fidelity check when the store has too few texts of its own.
SAMPLE_TEXTS = [
    "The cache is flushed after every write to the database.",
    "A premise holds until one of its sources is retracted.",
    "The parser rejects input that does not follow the strict grammar.",
    "Rain is expected in the northern region later this week.",
]

Embedder = Callable[[list[str]], list[list[float]]]


class EmbeddingError(RuntimeError):
    """The embedding endpoint is not configured, does not answer, or answers wrongly."""


class FidelityError(EmbeddingError):
    """Texts embedded in one request differ from the same texts embedded alone."""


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
    bearer token. Refuses (ModelCallsRefused) when REASONS_NO_MODEL is set
    or the store in use refuses embedding calls, here and at each request.
    """
    from .model_calls import check_embedding_calls
    check_embedding_calls()
    endpoint = endpoint_url(resolve_url(url))
    api_key = api_key if api_key is not None else os.environ.get(ENV_API_KEY, "")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    def embed(texts: list[str]) -> list[list[float]]:
        check_embedding_calls()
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
    if not all(isinstance(item, dict) for item in data):
        raise EmbeddingError(f"embedding endpoint {endpoint} returned a malformed vector")
    indices = [item.get("index") for item in data]
    if (not all(type(i) is int for i in indices)
            or sorted(indices) != list(range(expected))):
        raise EmbeddingError(
            f"embedding endpoint {endpoint} returned index values {indices} "
            f"for {expected} input(s); each of 0..{expected - 1} must appear once"
        )
    try:
        items = sorted(data, key=lambda item: item["index"])
        return [[float(x) for x in item["embedding"]] for item in items]
    except (KeyError, TypeError, ValueError) as e:
        raise EmbeddingError(f"embedding endpoint {endpoint} returned a malformed vector") from e


# --- vectors ---


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def pack(vector: list[float]) -> bytes:
    """Pack a vector as little-endian float32."""
    return struct.pack(f"<{len(vector)}f", *vector)


def unpack(blob: bytes, dim: int) -> list[float]:
    return list(struct.unpack(f"<{dim}f", blob))


def normalize(vector: list[float]) -> list[float]:
    """Scale a vector to unit L2 norm; a zero vector is an error."""
    norm = math.sqrt(sum(x * x for x in vector))
    if norm == 0 or not math.isfinite(norm):
        raise EmbeddingError("embedder returned a vector of zero (or non-finite) norm")
    return [x / norm for x in vector]


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def cosine_scores(query: list[float], blobs: list[bytes], dim: int) -> list[float]:
    """Cosine of query against each packed vector of dimension dim."""
    return [cosine(query, unpack(blob, dim)) for blob in blobs]


def dimension_error(model: str, got: int, stored: int, what: str = "a vector") -> EmbeddingError:
    return EmbeddingError(
        f"the endpoint returned {what} of dimension {got} for model {model!r}, but the vectors "
        f"stored for it have dimension {stored}: the model behind this name has changed. "
        "Embed under another --model name."
    )


# --- fidelity ---


def fidelity_check(
    embedder: Embedder,
    texts: list[str],
    threshold: float = DEFAULT_FIDELITY_THRESHOLD,
) -> dict:
    """Compare each text embedded alone with the same text in one request.

    Each text is embedded alone (one request per text, in sequence), then
    all of them in a single request; the cosine between the two vectors of
    each text should be 1 up to rounding.

    Returns: {"texts": list[str], "cosines": list[float], "min": float,
              "threshold": float, "passed": bool}
    """
    if len(texts) < 2:
        raise ValueError("the fidelity check needs at least two texts")
    alone = []
    for text in texts:
        vectors = embedder([text])
        if len(vectors) != 1:
            raise EmbeddingError(f"embedder returned {len(vectors)} vector(s) for 1 input")
        alone.append(vectors[0])
    together = embedder(list(texts))
    if len(together) != len(texts):
        raise EmbeddingError(
            f"embedder returned {len(together)} vector(s) for {len(texts)} input(s)"
        )
    cosines = [cosine(a, b) for a, b in zip(alone, together)]
    lowest = min(cosines)
    return {
        "texts": list(texts),
        "cosines": cosines,
        "min": lowest,
        "threshold": threshold,
        "passed": lowest >= threshold,
    }


def fidelity_error_message(check: dict) -> str:
    return (
        f"texts embedded in one request differ from the same texts embedded alone "
        f"(lowest cosine {check['min']:.4f} < {check['threshold']} over {len(check['texts'])} texts). "
        "The server alters the items of multi-input requests (seen with a llama.cpp server "
        "run with more than one slot), so every similarity would be wrong. Use --batch-size 1, "
        "or run the server with a single slot (llama.cpp: --parallel 1)."
    )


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


def stored_dimension(db_path: str, model: str) -> int | None:
    """The dimension of the model's stored vectors, or None if it has none."""
    conn = _connect(db_path)
    try:
        row = conn.execute(
            "SELECT dim FROM node_embeddings WHERE model = ? LIMIT 1", (model,)
        ).fetchone()
    finally:
        conn.close()
    return row[0] if row else None


def embed_texts(
    db_path: str,
    texts: dict[str, str],
    model: str,
    embedder: Embedder,
    batch_size: int = DEFAULT_BATCH_SIZE,
    force: bool = False,
    fidelity: bool = True,
    fidelity_threshold: float = DEFAULT_FIDELITY_THRESHOLD,
) -> dict:
    """Embed the texts that have no current vector for model, and store them.

    A vector is current when it was computed from the same text (same
    hash). Requests are sent strictly in sequence. With batch_size > 1,
    a fidelity check on up to FIDELITY_SAMPLE_SIZE texts of the first
    batch runs before anything is stored, and a failure raises
    FidelityError (fidelity=False skips it). Vectors are L2-normalised;
    a zero vector, or one whose dimension differs from the model's stored
    dimension, raises EmbeddingError and its batch is not stored. When
    nothing needs embedding but the model has stored vectors, one text is
    embedded (not stored) to confirm the endpoint still answers in the
    stored dimension. Each
    batch is committed as it arrives, so an interrupted run keeps what it
    computed.

    Returns: {"embedded": int, "current": int, "fidelity": dict | None}
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    stored = load_vectors(db_path, model)
    hashes = {nid: text_hash(text) for nid, text in texts.items()}
    todo = [
        nid for nid in sorted(texts)
        if force or nid not in stored or stored[nid][0] != hashes[nid]
    ]

    check = None
    first_batch = todo[:batch_size]
    if fidelity and batch_size > 1 and len(first_batch) > 1:
        sample = [texts[nid] for nid in first_batch[:FIDELITY_SAMPLE_SIZE]]
        check = fidelity_check(embedder, sample, fidelity_threshold)
        if not check["passed"]:
            raise FidelityError(fidelity_error_message(check))

    dim = stored_dimension(db_path, model)
    if dim is not None and not todo and texts:
        probe = embedder([texts[min(texts)]])
        if len(probe) != 1:
            raise EmbeddingError(f"embedder returned {len(probe)} vector(s) for 1 input")
        if len(probe[0]) != dim:
            raise dimension_error(model, len(probe[0]), dim)
    conn = _connect(db_path)
    try:
        for start in range(0, len(todo), batch_size):
            batch = todo[start:start + batch_size]
            vectors = embedder([texts[nid] for nid in batch])
            if len(vectors) != len(batch):
                raise EmbeddingError(
                    f"embedder returned {len(vectors)} vector(s) for {len(batch)} input(s)"
                )
            rows = []
            for nid, vector in zip(batch, vectors):
                if dim is None:
                    dim = len(vector)
                if len(vector) != dim:
                    raise dimension_error(model, len(vector), dim, what=f"a vector for {nid}")
                try:
                    unit = normalize(vector)
                except EmbeddingError as e:
                    raise EmbeddingError(f"{e} for {nid}") from None
                rows.append((nid, unit))
            now = datetime.now(timezone.utc).isoformat(timespec="seconds")
            with conn:
                for nid, unit in rows:
                    conn.execute(
                        "INSERT OR REPLACE INTO node_embeddings "
                        "(node_id, model, dim, vector, text_hash, embedded_at) "
                        "VALUES (?, ?, ?, ?, ?, ?)",
                        (nid, model, dim, pack(unit), hashes[nid], now),
                    )
    finally:
        conn.close()
    return {"embedded": len(todo), "current": len(texts) - len(todo), "fidelity": check}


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
