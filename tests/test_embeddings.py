"""Tests for embed / similar: semantic search over stored embedding vectors.

No network: a deterministic fake embedder is injected through the
``embedder`` argument of the API, or in place of ``http_embedder``.
"""

import io
import json
import sqlite3
import sys
import urllib.error
from io import StringIO
from unittest.mock import patch

import pytest

from reasons import api
from reasons import embeddings as emb
from reasons.cli import main
from reasons.storage import Storage

VOCAB = ["cache", "parser", "network", "disk", "memory", "query"]


class FakeEmbedder:
    """Counts of vocabulary words plus a constant; records every call."""

    def __init__(self):
        self.calls: list[list[str]] = []

    def __call__(self, texts):
        self.calls.append(list(texts))
        return [self.vector(t) for t in texts]

    @staticmethod
    def vector(text):
        words = text.lower().replace(".", " ").split()
        return [float(words.count(w)) for w in VOCAB] + [0.1]

    @property
    def embedded(self):
        return [t for call in self.calls for t in call]


class AlteringEmbedder(FakeEmbedder):
    """Alters every item of a multi-input request, as some servers do."""

    def __call__(self, texts):
        self.calls.append(list(texts))
        vectors = [self.vector(t) for t in texts]
        if len(texts) > 1:
            vectors = [[x + 0.5 for x in v] for v in vectors]
        return vectors


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for var in (emb.ENV_URL, emb.ENV_MODEL, emb.ENV_QUERY_PREFIX, emb.ENV_API_KEY):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def db_path(tmp_path):
    path = str(tmp_path / "reasons.db")
    api.init_db(db_path=path)
    api.add_node("cache-flush", "The cache is flushed on write; cache entries expire.", db_path=path)
    api.add_node("parser-strict", "The parser accepts only strict input.", db_path=path)
    api.add_node("disk-io", "Disk writes are batched by the network layer.", db_path=path)
    return path


@pytest.fixture
def fake():
    return FakeEmbedder()


def _set_text(db_path, node_id, text):
    store = Storage(db_path)
    net = store.load()
    net.nodes[node_id].text = text
    store.save(net)
    store.close()
    api.clear_network_cache()


def _remove_node(db_path, node_id):
    store = Storage(db_path)
    net = store.load()
    del net.nodes[node_id]
    store.save(net)
    store.close()
    api.clear_network_cache()


def run_cli(*args, db_path=None):
    argv = ["reasons"]
    if db_path:
        argv += ["--db", db_path]
    argv += list(args)
    stdout, stderr = StringIO(), StringIO()
    with patch.object(sys, "argv", argv), \
         patch.object(sys, "stdout", stdout), \
         patch.object(sys, "stderr", stderr):
        try:
            main()
        except SystemExit as e:
            return stdout.getvalue(), stderr.getvalue(), e.code
    return stdout.getvalue(), stderr.getvalue(), 0


class TestVectors:

    def test_pack_round_trip(self):
        vector = [0.5, -1.25, 3.0, 0.0]
        blob = emb.pack(vector)
        assert len(blob) == 16
        assert emb.unpack(blob, 4) == vector

    def test_cosine(self):
        assert emb.cosine([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
        assert emb.cosine([1.0, 0.0], [0.0, 2.0]) == pytest.approx(0.0)
        assert emb.cosine([1.0, 1.0], [-1.0, -1.0]) == pytest.approx(-1.0)
        assert emb.cosine([0.0, 0.0], [1.0, 0.0]) == 0.0

    def test_cosine_scores(self):
        query = [1.0, 2.0, 0.0]
        blobs = [emb.pack([1.0, 2.0, 0.0]), emb.pack([0.0, 0.0, 1.0]),
                 emb.pack([0.0, 0.0, 0.0]), emb.pack([2.0, -1.0, 2.0]), emb.pack([-1.0, -2.0, 0.0])]
        # hand values: same direction, orthogonal, zero vector, orthogonal again, opposite
        assert emb.cosine_scores(query, blobs, 3) == pytest.approx([1.0, 0.0, 0.0, 0.0, -1.0])
        blobs = [emb.pack([3.0, 4.0, 0.0])]
        assert emb.cosine_scores([1.0, 0.0, 0.0], blobs, 3) == pytest.approx([0.6])

    def test_endpoint_url(self):
        assert emb.endpoint_url("http://h:8080") == "http://h:8080/v1/embeddings"
        assert emb.endpoint_url("http://h:8080/") == "http://h:8080/v1/embeddings"
        assert emb.endpoint_url("http://h:8080/v1") == "http://h:8080/v1/embeddings"
        assert emb.endpoint_url("http://h:8080/v1/embeddings") == "http://h:8080/v1/embeddings"


class TestHttpEmbedder:

    def _response(self, payload):
        return io.BytesIO(json.dumps(payload).encode())

    def test_request_and_response(self):
        sent = {}

        def fake_urlopen(request, timeout):
            sent["url"] = request.full_url
            sent["body"] = json.loads(request.data)
            sent["timeout"] = timeout
            sent["auth"] = request.get_header("Authorization")
            return self._response({"data": [
                {"index": 1, "embedding": [0.0, 1.0]},
                {"index": 0, "embedding": [1.0, 0.0]},
            ]})

        with patch("urllib.request.urlopen", fake_urlopen):
            embed = emb.http_embedder("http://localhost:9", "m1", timeout=5)
            vectors = embed(["first", "second"])
        assert sent["url"] == "http://localhost:9/v1/embeddings"
        assert sent["body"] == {"model": "m1", "input": ["first", "second"]}
        assert sent["timeout"] == 5
        assert sent["auth"] is None
        assert vectors == [[1.0, 0.0], [0.0, 1.0]]

    def test_api_key_sent_as_bearer(self, monkeypatch):
        monkeypatch.setenv(emb.ENV_API_KEY, "k123")
        seen = {}

        def fake_urlopen(request, timeout):
            seen["auth"] = request.get_header("Authorization")
            return self._response({"data": [{"index": 0, "embedding": [1.0]}]})

        with patch("urllib.request.urlopen", fake_urlopen):
            emb.http_embedder("http://localhost:9", "m")(["x"])
        assert seen["auth"] == "Bearer k123"

    def test_no_endpoint_configured(self):
        with pytest.raises(emb.EmbeddingError, match="no embedding endpoint configured"):
            emb.http_embedder(None, "m")

    def test_url_from_environment(self, monkeypatch):
        monkeypatch.setenv(emb.ENV_URL, "http://localhost:9")
        seen = {}

        def fake_urlopen(request, timeout):
            seen["url"] = request.full_url
            return self._response({"data": [{"index": 0, "embedding": [1.0]}]})

        with patch("urllib.request.urlopen", fake_urlopen):
            emb.http_embedder(None, "m")(["x"])
        assert seen["url"] == "http://localhost:9/v1/embeddings"

    def test_endpoint_not_answering(self):
        def refuse(request, timeout):
            raise urllib.error.URLError("connection refused")

        with patch("urllib.request.urlopen", refuse):
            embed = emb.http_embedder("http://localhost:9", "m")
            with pytest.raises(emb.EmbeddingError, match="did not answer"):
                embed(["x"])

    def test_timeout(self):
        def slow(request, timeout):
            raise TimeoutError("timed out")

        with patch("urllib.request.urlopen", slow):
            with pytest.raises(emb.EmbeddingError, match="did not answer"):
                emb.http_embedder("http://localhost:9", "m", timeout=0.1)(["x"])

    def test_http_error(self):
        def fail(request, timeout):
            raise urllib.error.HTTPError(request.full_url, 404, "Not Found", {}, io.BytesIO(b"no such route"))

        with patch("urllib.request.urlopen", fail):
            with pytest.raises(emb.EmbeddingError, match="HTTP 404"):
                emb.http_embedder("http://localhost:9", "m")(["x"])

    def test_wrong_vector_count(self):
        with patch("urllib.request.urlopen", lambda r, timeout: self._response({"data": []})):
            with pytest.raises(emb.EmbeddingError, match="0 vector"):
                emb.http_embedder("http://localhost:9", "m")(["x"])

    @pytest.mark.parametrize("indices", [[0, 0], [1, 1], [5, 9], [0, 2], [-1, 0], [0, None], [0, "1"], [0, True]])
    def test_bad_indices_refused(self, indices):
        data = [{"embedding": [1.0, float(k)]} for k in range(2)]
        for item, index in zip(data, indices):
            if index is not None:
                item["index"] = index
        with pytest.raises(emb.EmbeddingError, match="index"):
            emb.parse_response({"data": data}, 2)

    def test_good_indices_reordered(self):
        data = [{"index": 1, "embedding": [0.0, 1.0]}, {"index": 0, "embedding": [1.0, 0.0]}]
        assert emb.parse_response({"data": data}, 2) == [[1.0, 0.0], [0.0, 1.0]]

    def test_invalid_json(self):
        with patch("urllib.request.urlopen", lambda r, timeout: io.BytesIO(b"<html>")):
            with pytest.raises(emb.EmbeddingError, match="invalid JSON"):
                emb.http_embedder("http://localhost:9", "m")(["x"])


class TestEmbedNodes:

    def test_storage_round_trip(self, db_path, fake):
        result = api.embed_nodes(model="m1", embedder=fake, db_path=db_path)
        assert result == {"embedded": 3, "current": 0, "fidelity": None,
                          "removed": 0, "model": "m1", "total": 3}
        conn = sqlite3.connect(db_path)
        rows = conn.execute(
            "SELECT node_id, model, dim, vector, text_hash FROM node_embeddings ORDER BY node_id"
        ).fetchall()
        conn.close()
        assert [r[0] for r in rows] == ["cache-flush", "disk-io", "parser-strict"]
        node_id, model, dim, blob, h = rows[0]
        text = "The cache is flushed on write; cache entries expire."
        assert (model, dim) == ("m1", len(VOCAB) + 1)
        assert emb.unpack(blob, dim) == pytest.approx(emb.normalize(FakeEmbedder.vector(text)))
        assert sum(x * x for x in emb.unpack(blob, dim)) == pytest.approx(1.0)
        assert h == emb.text_hash(text)

    def test_second_run_embeds_nothing(self, db_path, fake):
        api.embed_nodes(model="m1", embedder=fake, db_path=db_path)
        fake.calls.clear()
        before = emb.load_vectors(db_path, "m1")
        result = api.embed_nodes(model="m1", embedder=fake, db_path=db_path)
        assert (result["embedded"], result["current"]) == (0, 3)
        # one probe of the endpoint's dimension, nothing stored
        assert fake.calls == [["The cache is flushed on write; cache entries expire."]]
        assert emb.load_vectors(db_path, "m1") == before

    def test_changed_text_alone_is_embedded_again(self, db_path, fake):
        api.embed_nodes(model="m1", embedder=fake, db_path=db_path)
        _set_text(db_path, "parser-strict", "The parser accepts strict and loose input.")
        fake.calls.clear()
        result = api.embed_nodes(model="m1", embedder=fake, db_path=db_path)
        assert (result["embedded"], result["current"]) == (1, 2)
        assert fake.embedded == ["The parser accepts strict and loose input."]

    def test_force_embeds_all(self, db_path, fake):
        api.embed_nodes(model="m1", embedder=fake, db_path=db_path)
        result = api.embed_nodes(model="m1", force=True, embedder=fake, db_path=db_path)
        assert result["embedded"] == 3

    def test_models_kept_apart(self, db_path, fake):
        api.embed_nodes(model="m1", embedder=fake, db_path=db_path)
        result = api.embed_nodes(model="m2", embedder=fake, db_path=db_path)
        assert result["embedded"] == 3
        conn = sqlite3.connect(db_path)
        assert conn.execute("SELECT COUNT(*) FROM node_embeddings").fetchone()[0] == 6
        conn.close()

    def test_default_one_text_per_request(self, db_path, fake):
        api.embed_nodes(model="m1", embedder=fake, db_path=db_path)
        assert len(fake.calls) == 3
        assert [len(c) for c in fake.calls] == [1, 1, 1]

    def test_batches_after_fidelity_check(self, db_path, fake):
        result = api.embed_nodes(model="m1", batch_size=2, embedder=fake, db_path=db_path)
        # check: two texts alone, then both in one request; then batches of 2 and 1
        assert [len(c) for c in fake.calls] == [1, 1, 2, 2, 1]
        assert result["fidelity"]["passed"]
        assert result["fidelity"]["min"] == pytest.approx(1.0)
        assert result["embedded"] == 3

    def test_altered_batches_stop_before_storing(self, db_path):
        altering = AlteringEmbedder()
        with pytest.raises(emb.FidelityError, match="--batch-size 1") as info:
            api.embed_nodes(model="m1", batch_size=3, embedder=altering, db_path=db_path)
        assert "single slot" in str(info.value)
        assert emb.load_vectors(db_path, "m1") == {}

    def test_fidelity_check_samples_at_most_four(self, db_path, fake):
        for i in range(5):
            api.add_node(f"extra-{i}", f"Extra memory note {i}.", db_path=db_path)
        api.embed_nodes(model="m1", batch_size=8, embedder=fake, db_path=db_path)
        assert [len(c) for c in fake.calls] == [1, 1, 1, 1, 4, 8]

    def test_no_fidelity_check(self, db_path):
        altering = AlteringEmbedder()
        result = api.embed_nodes(model="m1", batch_size=3, fidelity=False,
                                 embedder=altering, db_path=db_path)
        assert result["embedded"] == 3
        assert result["fidelity"] is None
        assert [len(c) for c in altering.calls] == [3]

    def test_zero_vector_is_an_error(self, db_path):
        def zero(texts):
            return [[0.0, 0.0, 0.0] for _ in texts]

        with pytest.raises(emb.EmbeddingError, match="zero"):
            api.embed_nodes(model="m1", embedder=zero, db_path=db_path)
        assert emb.load_vectors(db_path, "m1") == {}

    def test_dimension_change_is_an_error(self, db_path, fake):
        api.embed_nodes(model="m1", embedder=fake, db_path=db_path)
        api.add_node("memory-node", "Memory is limited.", db_path=db_path)

        def shorter(texts):
            return [[1.0, 0.5] for _ in texts]

        with pytest.raises(emb.EmbeddingError, match="dimension 2"):
            api.embed_nodes(model="m1", embedder=shorter, db_path=db_path)
        assert "memory-node" not in emb.load_vectors(db_path, "m1")

    def test_dimension_change_without_new_text_is_an_error(self, db_path, fake):
        api.embed_nodes(model="m1", embedder=fake, db_path=db_path)

        def longer(texts):
            return [FakeEmbedder.vector(t) + [0.3] for t in texts]

        with pytest.raises(emb.EmbeddingError, match="dimension 8") as info:
            api.embed_nodes(model="m1", embedder=longer, db_path=db_path)
        assert "dimension 7" in str(info.value)
        assert all(dim == 7 for _, dim, _ in emb.load_vectors(db_path, "m1").values())

    def test_status_and_visible_to_select_nodes(self, db_path, fake):
        api.add_node("secret", "cache secret", access_tags=["restricted"], db_path=db_path)
        api.retract_node("disk-io", db_path=db_path)
        result = api.embed_nodes(model="m1", status="IN", visible_to=[], embedder=fake, db_path=db_path)
        assert sorted(emb.load_vectors(db_path, "m1")) == ["cache-flush", "parser-strict"]
        assert result["total"] == 2
        assert "cache secret" not in fake.embedded
        assert "Disk writes are batched by the network layer." not in fake.embedded
        result = api.embed_nodes(model="m1", status="OUT", embedder=fake, db_path=db_path)
        assert result["embedded"] == 1
        # nodes left out of a run keep their vectors
        assert sorted(emb.load_vectors(db_path, "m1")) == ["cache-flush", "disk-io", "parser-strict"]

    def test_status_refuses_other_values(self, db_path, fake):
        with pytest.raises(ValueError):
            api.embed_nodes(model="m1", status="STALE", embedder=fake, db_path=db_path)

    def test_vectors_survive_network_save(self, db_path, fake):
        api.embed_nodes(model="m1", embedder=fake, db_path=db_path)
        api.add_node("new-node", "A memory node.", db_path=db_path)
        result = api.embed_nodes(model="m1", embedder=fake, db_path=db_path)
        assert (result["embedded"], result["current"]) == (1, 3)

    def test_removed_node_vector_pruned(self, db_path, fake):
        api.embed_nodes(model="m1", embedder=fake, db_path=db_path)
        _remove_node(db_path, "disk-io")
        result = api.embed_nodes(model="m1", embedder=fake, db_path=db_path)
        assert result["removed"] == 1
        assert "disk-io" not in emb.load_vectors(db_path, "m1")

    def test_model_required(self, db_path, fake):
        with pytest.raises(emb.EmbeddingError, match="no embedding model configured"):
            api.embed_nodes(embedder=fake, db_path=db_path)

    def test_no_endpoint(self, db_path):
        with pytest.raises(emb.EmbeddingError, match="no embedding endpoint configured"):
            api.embed_nodes(model="m1", db_path=db_path)

    def test_pg_not_supported(self):
        with pytest.raises(NotImplementedError):
            api.embed_nodes(model="m", pg_conninfo="postgresql://x", domain_id="d")


class TestSimilar:

    def test_ranking(self, db_path, fake):
        api.embed_nodes(model="m1", embedder=fake, db_path=db_path)
        result = api.similar("cache", model="m1", embedder=fake, db_path=db_path)
        ids = [r["id"] for r in result["results"]]
        scores = [r["score"] for r in result["results"]]
        assert ids[0] == "cache-flush"
        assert scores == sorted(scores, reverse=True)
        assert scores[0] > 0.9
        assert result["missing"] == 0 and result["stale"] == 0

    def test_top(self, db_path, fake):
        api.embed_nodes(model="m1", embedder=fake, db_path=db_path)
        result = api.similar("network disk", top=1, model="m1", embedder=fake, db_path=db_path)
        assert [r["id"] for r in result["results"]] == ["disk-io"]

    def test_query_prefix(self, db_path, fake, monkeypatch):
        api.embed_nodes(model="m1", embedder=fake, db_path=db_path)
        fake.calls.clear()
        api.similar("cache", query_prefix="query: ", model="m1", embedder=fake, db_path=db_path)
        assert fake.calls == [["query: cache"]]

        monkeypatch.setenv(emb.ENV_QUERY_PREFIX, "Instruct: find\nQuery: ")
        fake.calls.clear()
        api.similar("cache", model="m1", embedder=fake, db_path=db_path)
        assert fake.calls == [["Instruct: find\nQuery: cache"]]

        fake.calls.clear()
        api.similar("cache", query_prefix="", model="m1", embedder=fake, db_path=db_path)
        assert fake.calls == [["cache"]]

    def test_out_nodes_excluded_by_default(self, db_path, fake):
        api.embed_nodes(model="m1", embedder=fake, db_path=db_path)
        api.retract_node("cache-flush", db_path=db_path)
        result = api.similar("cache", model="m1", embedder=fake, db_path=db_path)
        assert "cache-flush" not in [r["id"] for r in result["results"]]
        result = api.similar("cache", include_out=True, model="m1", embedder=fake, db_path=db_path)
        assert result["results"][0]["id"] == "cache-flush"
        assert result["results"][0]["truth_value"] == "OUT"

    def test_visible_to(self, db_path, fake):
        api.add_node("secret-cache", "cache cache cache", access_tags=["restricted"], db_path=db_path)
        api.embed_nodes(model="m1", embedder=fake, db_path=db_path)
        result = api.similar("cache", visible_to=[], model="m1", embedder=fake, db_path=db_path)
        assert "secret-cache" not in [r["id"] for r in result["results"]]

    def test_missing_and_stale_reported_not_embedded(self, db_path, fake):
        api.embed_nodes(model="m1", embedder=fake, db_path=db_path)
        api.add_node("memory-node", "Memory is limited.", db_path=db_path)
        _set_text(db_path, "parser-strict", "The parser is lenient.")
        fake.calls.clear()
        result = api.similar("cache", model="m1", embedder=fake, db_path=db_path)
        assert (result["missing"], result["stale"]) == (1, 1)
        assert fake.calls == [["cache"]]
        ids = [r["id"] for r in result["results"]]
        assert "memory-node" not in ids and "parser-strict" not in ids

    def test_dimension_change_is_reported_as_such(self, db_path, fake):
        api.embed_nodes(model="m1", embedder=fake, db_path=db_path)

        def longer(texts):
            return [FakeEmbedder.vector(t) + [0.3] for t in texts]

        with pytest.raises(emb.EmbeddingError, match="dimension 8"):
            api.similar("cache", model="m1", embedder=longer, db_path=db_path)
        with pytest.raises(emb.EmbeddingError, match="dimension 8"):
            api.similar("cache", model="m1", embed_missing=True, embedder=longer, db_path=db_path)

    def test_embed_missing(self, db_path, fake):
        api.add_node("memory-node", "Memory is limited.", db_path=db_path)
        result = api.similar("memory", embed_missing=True, model="m1", embedder=fake, db_path=db_path)
        assert result["embedded"] == 4
        assert (result["missing"], result["stale"]) == (0, 0)
        assert result["results"][0]["id"] == "memory-node"

    def test_no_endpoint(self, db_path):
        with pytest.raises(emb.EmbeddingError, match="no embedding endpoint configured"):
            api.similar("cache", model="m1", db_path=db_path)

    def test_pg_not_supported(self):
        with pytest.raises(NotImplementedError):
            api.similar("q", model="m", pg_conninfo="postgresql://x", domain_id="d")


class TestFidelity:

    def test_faithful_embedder_passes(self, fake):
        check = emb.fidelity_check(fake, ["cache one", "parser two", "disk three"])
        assert check["passed"]
        assert check["cosines"] == pytest.approx([1.0, 1.0, 1.0])
        assert [len(c) for c in fake.calls] == [1, 1, 1, 3]

    def test_altering_embedder_fails(self):
        check = emb.fidelity_check(AlteringEmbedder(), ["cache one", "parser two"])
        assert not check["passed"]
        assert check["min"] < 0.999

    def test_threshold(self):
        check = emb.fidelity_check(AlteringEmbedder(), ["cache one", "parser two"], threshold=0.1)
        assert check["passed"]

    def test_needs_two_texts(self, fake):
        with pytest.raises(ValueError):
            emb.fidelity_check(fake, ["only one"])

    def test_embed_check_writes_nothing(self, db_path, fake):
        before = open(db_path, "rb").read()
        check = api.embed_check(model="m1", embedder=fake, db_path=db_path)
        assert check["passed"] and check["source"] == "store"
        assert len(check["texts"]) == 3
        assert emb.load_vectors(db_path, "m1") == {}
        assert open(db_path, "rb").read() == before

    def test_embed_check_uses_samples_on_empty_store(self, tmp_path, fake):
        path = str(tmp_path / "empty.db")
        api.init_db(db_path=path)
        check = api.embed_check(model="m1", embedder=fake, db_path=path)
        assert check["source"] == "samples"
        assert check["texts"] == emb.SAMPLE_TEXTS[:4]


class TestFormats:

    @pytest.fixture
    def result(self, db_path, fake):
        api.embed_nodes(model="m1", embedder=fake, db_path=db_path)
        return api.similar("cache", top=2, model="m1", embedder=fake, db_path=db_path)

    def test_markdown(self, result):
        out = emb.format_similar(result, "markdown")
        assert out.startswith("### cache-flush\n**Score:** ")
        assert "**Status:** IN" in out
        assert "The cache is flushed on write" in out

    def test_json(self, result):
        data = json.loads(emb.format_similar(result, "json"))
        assert data["model"] == "m1"
        assert [r["id"] for r in data["results"]] == [r["id"] for r in result["results"]]
        assert all("score" in r for r in data["results"])

    def test_names_only(self, result):
        out = emb.format_similar(result, "names-only")
        assert out.splitlines() == [r["id"] for r in result["results"]]

    def test_empty(self):
        empty = {"results": [], "missing": 0, "stale": 0}
        assert emb.format_similar(empty, "markdown") == "No results found."
        assert emb.format_similar(empty, "names-only") == "No results found."


class TestCli:

    @pytest.fixture
    def patched(self, fake, monkeypatch):
        seen = {}

        def make(url, model, timeout=60.0, api_key=None):
            seen.update(url=url, model=model, timeout=timeout)
            return fake

        monkeypatch.setattr(emb, "http_embedder", make)
        return seen

    def test_embed(self, db_path, patched):
        out, err, code = run_cli("embed", "--url", "http://localhost:9", "--model", "m1",
                                 "--timeout", "5", db_path=db_path)
        assert code == 0
        assert "Embedded 3 node(s), 0 already current (model: m1)" in out
        assert patched == {"url": "http://localhost:9", "model": "m1", "timeout": 5.0}
        out, err, code = run_cli("embed", "--url", "http://localhost:9", "--model", "m1", db_path=db_path)
        assert "Embedded 0 node(s), 3 already current" in out

    def test_embed_model_from_environment(self, db_path, patched, monkeypatch):
        monkeypatch.setenv(emb.ENV_MODEL, "env-model")
        out, err, code = run_cli("embed", "--url", "http://localhost:9", db_path=db_path)
        assert code == 0
        assert "(model: env-model)" in out

    def test_similar_formats(self, db_path, patched):
        run_cli("embed", "--url", "http://localhost:9", "--model", "m1", db_path=db_path)
        out, err, code = run_cli("similar", "cache", "--url", "http://localhost:9", "--model", "m1",
                                 "--format", "names-only", "--top", "2", db_path=db_path)
        assert code == 0
        assert out.splitlines()[0] == "cache-flush"
        assert len(out.splitlines()) == 2
        out, _, _ = run_cli("similar", "cache", "--url", "http://localhost:9", "--model", "m1",
                            "--format", "json", db_path=db_path)
        assert json.loads(out)["results"][0]["id"] == "cache-flush"
        out, _, _ = run_cli("similar", "cache", "--url", "http://localhost:9", "--model", "m1",
                            db_path=db_path)
        assert "### cache-flush" in out

    def test_similar_notes_missing_vectors(self, db_path, patched):
        out, err, code = run_cli("similar", "cache", "--url", "http://localhost:9", "--model", "m1",
                                 db_path=db_path)
        assert code == 0
        assert "3 node(s) have no vector" in err
        assert "reasons embed --model m1" in err
        assert "--embed-missing" in err
        assert "No results found." in out
        out, err, code = run_cli("similar", "cache", "--url", "http://localhost:9", "--model", "m1",
                                 "--embed-missing", db_path=db_path)
        assert err == ""
        assert "### cache-flush" in out

    def test_similar_show_out(self, db_path, patched):
        run_cli("embed", "--url", "http://localhost:9", "--model", "m1", db_path=db_path)
        api.retract_node("cache-flush", db_path=db_path)
        out, _, _ = run_cli("similar", "cache", "--model", "m1", "--url", "http://localhost:9",
                            "--format", "names-only", db_path=db_path)
        assert "cache-flush" not in out.splitlines()
        out, _, _ = run_cli("similar", "cache", "--model", "m1", "--url", "http://localhost:9",
                            "--format", "names-only", "--show-out", db_path=db_path)
        assert out.splitlines()[0] == "cache-flush"

    def test_embed_status_and_visible_to_flags(self, db_path, patched, fake):
        api.add_node("secret", "cache secret", access_tags=["restricted"], db_path=db_path)
        api.retract_node("disk-io", db_path=db_path)
        out, err, code = run_cli("embed", "--url", "http://localhost:9", "--model", "m1",
                                 "--status", "IN", "--visible-to", "public", db_path=db_path)
        assert code == 0
        assert "Embedded 2 node(s)" in out
        assert sorted(emb.load_vectors(db_path, "m1")) == ["cache-flush", "parser-strict"]
        out, err, code = run_cli("embed", "--url", "http://localhost:9", "--model", "m1",
                                 "--status", "all", db_path=db_path)
        assert "Embedded 2 node(s), 2 already current" in out

    def test_dimension_change_cli(self, db_path, monkeypatch):
        faithful = FakeEmbedder()
        monkeypatch.setattr(emb, "http_embedder", lambda url, model, timeout=60.0, api_key=None: faithful)
        run_cli("embed", "--url", "http://localhost:9", "--model", "m1", db_path=db_path)

        def longer(texts):
            return [FakeEmbedder.vector(t) + [0.3] for t in texts]

        monkeypatch.setattr(emb, "http_embedder", lambda url, model, timeout=60.0, api_key=None: longer)
        out, err, code = run_cli("embed", "--url", "http://localhost:9", "--model", "m1", db_path=db_path)
        assert code == 1
        assert "dimension 8" in err and "already current" not in out
        out, err, code = run_cli("similar", "cache", "--url", "http://localhost:9", "--model", "m1",
                                 db_path=db_path)
        assert code == 1
        assert "dimension 8" in err
        assert "reasons embed --model" not in err

    def test_default_batch_size_is_one(self, db_path, patched, fake):
        out, err, code = run_cli("embed", "--url", "http://localhost:9", "--model", "m1", db_path=db_path)
        assert code == 0
        assert [len(c) for c in fake.calls] == [1, 1, 1]

    def test_altered_batches_stop_the_command(self, db_path, monkeypatch):
        altering = AlteringEmbedder()
        monkeypatch.setattr(emb, "http_embedder", lambda url, model, timeout=60.0, api_key=None: altering)
        out, err, code = run_cli("embed", "--url", "http://localhost:9", "--model", "m1",
                                 "--batch-size", "3", db_path=db_path)
        assert code == 1
        assert "differ from the same texts embedded alone" in err
        assert "--batch-size 1" in err
        assert emb.load_vectors(db_path, "m1") == {}
        out, err, code = run_cli("embed", "--url", "http://localhost:9", "--model", "m1",
                                 "--batch-size", "3", "--no-fidelity-check", db_path=db_path)
        assert code == 0
        assert "Embedded 3 node(s)" in out

    def test_check_exit_codes(self, db_path, monkeypatch):
        faithful = FakeEmbedder()
        monkeypatch.setattr(emb, "http_embedder", lambda url, model, timeout=60.0, api_key=None: faithful)
        out, err, code = run_cli("embed", "--check", "--url", "http://localhost:9", "--model", "m1",
                                 db_path=db_path)
        assert code == 0
        assert "PASS: lowest 1.000000" in out
        assert len([line for line in out.splitlines() if line.startswith("  1.0000")]) == 3

        altering = AlteringEmbedder()
        monkeypatch.setattr(emb, "http_embedder", lambda url, model, timeout=60.0, api_key=None: altering)
        out, err, code = run_cli("embed", "--check", "--url", "http://localhost:9", "--model", "m1",
                                 db_path=db_path)
        assert code == 1
        assert "FAIL" in out
        assert "single slot" in err
        assert emb.load_vectors(db_path, "m1") == {}

    def test_no_endpoint_error(self, db_path):
        out, err, code = run_cli("similar", "cache", "--model", "m1", db_path=db_path)
        assert code == 1
        assert "Error: no embedding endpoint configured" in err
        out, err, code = run_cli("embed", "--model", "m1", db_path=db_path)
        assert code == 1
        assert "REASONS_EMBED_URL" in err

    def test_endpoint_not_answering_error(self, db_path):
        def refuse(request, timeout):
            raise urllib.error.URLError("connection refused")

        with patch("urllib.request.urlopen", refuse):
            out, err, code = run_cli("embed", "--url", "http://localhost:9", "--model", "m1",
                                     db_path=db_path)
        assert code == 1
        assert "did not answer" in err

    def test_pg_refused(self, db_path):
        for command in (["embed"], ["similar", "q"]):
            out, err, code = run_cli("--pg", "postgresql://x", "--domain-id", "d", *command,
                                     db_path=db_path)
            assert code == 1
            assert "not supported with --pg" in err
