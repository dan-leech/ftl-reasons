"""Tests for refusing embedding calls (embed, embed --check, similar).

The embedding endpoint is reached only through urllib.request.urlopen in
reasons/embeddings.py; it is replaced by a trap, so no test here sends
anything anywhere.
"""

import json
import os
import sqlite3
import subprocess
import sys
from io import StringIO
from unittest.mock import patch

import pytest

from reasons import api
from reasons.cli import main


ENV = "REASONS_NO_MODEL"
KEY = "model_calls"
REFUSED_EXIT = 3
URL = "http://127.0.0.1:9"


class EndpointReached(AssertionError):
    """Raised by the trapped endpoint; a refusal test must never see it."""


def run_cli(*args, db_path):
    argv = ["reasons", "--db", db_path, *args]
    stdout, stderr = StringIO(), StringIO()
    code = 0
    with patch.object(sys, "argv", argv), \
         patch.object(sys, "stdout", stdout), \
         patch.object(sys, "stderr", stderr):
        try:
            main()
        except SystemExit as e:
            code = e.code
        except EndpointReached:
            code = "endpoint"
    return stdout.getvalue(), stderr.getvalue(), code


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in (ENV, "REASONS_EMBED_URL", "REASONS_EMBED_MODEL",
                 "REASONS_EMBED_API_KEY", "REASONS_PG_CONNINFO",
                 "REASONS_DOMAIN_ID"):
        monkeypatch.delenv(name, raising=False)


class Touches(list):
    """The endpoint touches; ``answer(request)``, when set, runs in the trap
    and its return value stands for the endpoint's response."""
    answer = None


@pytest.fixture
def endpoint(monkeypatch):
    """Trap the embedding endpoint; return the list of touches."""
    touched = Touches()

    def trap(request, *args, **kwargs):
        touched.append("urlopen")
        if touched.answer is not None:
            return touched.answer(request)
        raise EndpointReached("urlopen")

    monkeypatch.setattr("reasons.embeddings.urllib.request.urlopen", trap)
    return touched


class FakeResponse:
    def __init__(self, count):
        self.body = json.dumps({"data": [
            {"index": i, "embedding": [1.0, 0.0]} for i in range(count)]})

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return self.body.encode("utf-8")


def refuse_in_another_process(db):
    code = ("import sys; from reasons.cli import main; "
            "sys.argv = ['reasons', '--db', sys.argv[1], 'model-calls', "
            "'refuse']; main()")
    result = subprocess.run([sys.executable, "-c", code, db],
                            capture_output=True, text=True, timeout=60,
                            env={k: v for k, v in os.environ.items()
                                 if k != ENV})
    assert result.returncode in (0, 4), result.stderr


@pytest.fixture
def store(tmp_path):
    db = str(tmp_path / "beliefs.db")
    api.init_db(db_path=db)
    api.add_node("alpha", "Alpha holds", db_path=db)
    api.add_node("beta", "Beta follows", sl="alpha", db_path=db)
    return db


def set_key(db, value):
    """Write the level as a raw statement, as another program might."""
    conn = sqlite3.connect(db)
    with conn:
        conn.execute("CREATE TABLE IF NOT EXISTS model_call_refusal ("
                     "id INTEGER PRIMARY KEY CHECK (id = 1), "
                     "level TEXT NOT NULL)")
        conn.execute("INSERT OR REPLACE INTO model_call_refusal (id, level) "
                     "VALUES (1, ?)", (value,))
    conn.close()


COMMANDS = {
    "embed": ["embed", "--url", URL, "--model", "m"],
    "embed --check": ["embed", "--check", "--url", URL, "--model", "m"],
    "similar": ["similar", "a private query", "--url", URL, "--model", "m"],
}


class TestEmbeddingCommands:

    @pytest.mark.parametrize("name", sorted(COMMANDS))
    def test_reach_endpoint_by_default(self, name, store, endpoint):
        run_cli(*COMMANDS[name], db_path=store)
        assert endpoint

    @pytest.mark.parametrize("switch", ["env", "refuse", "unknown"])
    @pytest.mark.parametrize("name", sorted(COMMANDS))
    def test_refused(self, name, switch, store, endpoint, monkeypatch):
        if switch == "env":
            monkeypatch.setenv(ENV, "1")
        else:
            set_key(store, "refuse" if switch == "refuse" else "Refuse")
        out, err, code = run_cli(*COMMANDS[name], db_path=store)
        assert code == REFUSED_EXIT, err
        assert endpoint == []
        assert out == ""
        assert err.strip().startswith("Error: model calls are refused")
        assert "private query" not in err

    @pytest.mark.parametrize("name", sorted(COMMANDS))
    def test_language_model_level_leaves_embeddings(self, name, store,
                                                     endpoint):
        set_key(store, "refuse-language-models")
        run_cli(*COMMANDS[name], db_path=store)
        assert endpoint

    @pytest.mark.parametrize("name", sorted(COMMANDS))
    def test_refused_early_before_handler_and_api(self, name, store,
                                                  endpoint, monkeypatch):
        set_key(store, "refuse")
        entered = []
        handler = "cmd_" + name.split()[0]
        monkeypatch.setattr(f"reasons.cli.{handler}",
                            lambda args: entered.append(handler))
        for fn in ("embed_nodes", "embed_check", "similar"):
            monkeypatch.setattr(f"reasons.api.{fn}",
                                lambda *a, _fn=fn, **k: entered.append(_fn))
        out, err, code = run_cli(*COMMANDS[name], db_path=store)
        assert code == REFUSED_EXIT, err
        assert entered == []
        assert endpoint == []

    def test_level_set_by_another_process_stops_the_rest(self, store,
                                                         endpoint):
        done = []

        def answer(request):
            if not done:
                done.append(True)
                refuse_in_another_process(store)
            return FakeResponse(len(json.loads(request.data)["input"]))

        endpoint.answer = answer
        out, err, code = run_cli(*COMMANDS["embed"], db_path=store)
        assert code == REFUSED_EXIT, err
        assert len(endpoint) == 1


class TestEmbeddingApi:

    CALLS = {
        "embed_nodes": lambda db: api.embed_nodes(url=URL, model="m",
                                                  db_path=db),
        "embed_check": lambda db: api.embed_check(url=URL, model="m",
                                                  db_path=db),
        "similar": lambda db: api.similar("a private query", url=URL,
                                          model="m", db_path=db),
    }

    @pytest.mark.parametrize("name", sorted(CALLS))
    @pytest.mark.parametrize("switch", ["env", "refuse"])
    def test_refused_at_entry(self, name, switch, store, endpoint,
                              monkeypatch):
        if switch == "env":
            monkeypatch.setenv(ENV, "1")
        else:
            set_key(store, "refuse")
        with pytest.raises(BaseException) as exc_info:
            self.CALLS[name](store)
        assert type(exc_info.value).__name__ == "ModelCallsRefused"
        assert endpoint == []

    def test_a_local_embedder_is_not_refused(self, store, endpoint):
        set_key(store, "refuse")
        result = api.embed_nodes(model="m", db_path=store,
                                 embedder=lambda texts: [[1.0, 0.0]
                                                         for _ in texts])
        assert result["embedded"] == 2
        assert endpoint == []

    def test_http_embedder_refuses_for_the_store_in_use(self, store,
                                                        endpoint):
        from reasons.embeddings import http_embedder
        from reasons.model_calls import using_store
        set_key(store, "refuse")
        with using_store(store), pytest.raises(BaseException) as exc_info:
            http_embedder(URL, "m")
        assert type(exc_info.value).__name__ == "ModelCallsRefused"
        assert endpoint == []

    def test_embedder_made_before_a_refusal_refuses_after_it(self, store,
                                                             endpoint):
        from reasons.embeddings import http_embedder
        from reasons.model_calls import using_store
        with using_store(store):
            embed = http_embedder(URL, "m")
            api.refuse_model_calls(db_path=store)
            with pytest.raises(BaseException) as exc_info:
                embed(["a private text"])
        assert type(exc_info.value).__name__ == "ModelCallsRefused"
        assert endpoint == []
