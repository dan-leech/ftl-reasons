"""Tests for refusing model calls by an environment variable or a store key.

Every model transport is replaced by a trap that records the touch and
raises, so no test here can reach a real model; a test of a refusal also
asserts that the trap was never touched.
"""

import shutil
import sqlite3
import sys
import types
from io import StringIO
from typing import ClassVar
from unittest.mock import patch

import pytest

from reasons import api
from reasons.cli import main


ENV = "REASONS_NO_MODEL"
KEY = "model_calls"
REFUSED_EXIT = 3


class TransportReached(AssertionError):
    """Raised by a trapped transport; a refusal test must never see it."""


def run_cli(*args, db_path=None, pg=None):
    argv = ["reasons"]
    if db_path:
        argv += ["--db", db_path]
    if pg:
        argv += ["--pg", pg[0], "--domain-id", pg[1]]
    argv += list(args)
    stdout, stderr = StringIO(), StringIO()
    code = 0
    with patch.object(sys, "argv", argv), \
         patch.object(sys, "stdout", stdout), \
         patch.object(sys, "stderr", stderr):
        try:
            main()
        except SystemExit as e:
            code = e.code
        except TransportReached:
            code = "transport"
    return stdout.getvalue(), stderr.getvalue(), code


def refused_type_name(exc_info):
    return type(exc_info.value).__name__


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in (ENV, "REASONS_PG_CONNINFO", "REASONS_DOMAIN_ID",
                 "REASONS_PROJECT_ID", "LANGFUSE_PUBLIC_KEY"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def transport(monkeypatch):
    """Trap every way llm.py reaches a model; return the list of touches."""
    from reasons import llm

    touched = []

    def trap(name):
        def _trap(*args, **kwargs):
            touched.append(name)
            raise TransportReached(name)
        return _trap

    def which(binary):
        touched.append(f"which:{binary}")
        return f"/usr/bin/{binary}"

    monkeypatch.setattr("reasons.llm.shutil.which", which)
    monkeypatch.setattr("reasons.llm.subprocess.run", trap("subprocess.run"))
    monkeypatch.setattr("reasons.llm.subprocess.Popen", trap("subprocess.Popen"))
    monkeypatch.setattr(llm, "ChatAnthropic", trap("ChatAnthropic"))
    monkeypatch.setattr(llm, "_HAS_LANGCHAIN_ANTHROPIC", True)
    monkeypatch.setattr(llm, "ChatAnthropicVertex", trap("ChatAnthropicVertex"))
    monkeypatch.setattr(llm, "_HAS_LANGCHAIN_VERTEX", True)
    monkeypatch.setattr(llm, "_openai_mod",
                        types.SimpleNamespace(OpenAI=trap("OpenAI")))
    monkeypatch.setattr(llm, "_HAS_OPENAI", True)
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "example-project")
    return touched


@pytest.fixture
def cwd(tmp_path, monkeypatch):
    """An empty working directory, so files a command writes can be seen."""
    work = tmp_path / "cwd"
    work.mkdir()
    monkeypatch.chdir(work)
    return work


def build_store(db):
    """A small store in which every model-calling command has work to do."""
    source = db.parent / "alpha-source.md"
    source.write_text("Alpha holds in every observed case.\n")
    api.init_db(db_path=str(db))
    api.add_node("alpha", "Alpha holds", source=str(source), db_path=str(db))
    api.add_node("beta", "Beta has a known bug", db_path=str(db))
    api.add_node("gamma", "Gamma follows from alpha and beta",
                 sl="alpha,beta", db_path=str(db))
    api.add_node("delta", "Delta defeats gamma", db_path=str(db))
    api.set_metadata("delta", "defeats_node", "gamma", db_path=str(db))
    return str(db)


def set_store_key(db, value="refuse"):
    conn = sqlite3.connect(db)
    with conn:
        conn.execute(
            "INSERT OR REPLACE INTO network_meta (key, value) VALUES (?, ?)",
            (KEY, value),
        )
    conn.close()


def store_key(db):
    conn = sqlite3.connect(db)
    try:
        row = conn.execute(
            "SELECT value FROM network_meta WHERE key = ?", (KEY,)
        ).fetchone()
    finally:
        conn.close()
    return row[0] if row else None


@pytest.fixture
def store(tmp_path):
    folder = tmp_path / "store"
    folder.mkdir()
    return build_store(folder / "beliefs.db")


@pytest.fixture(params=["env", "store"])
def switch(request, monkeypatch, store):
    """Turn on one switch; return its name and what the message must name."""
    if request.param == "env":
        monkeypatch.setenv(ENV, "1")
        return ("env", ENV)
    set_store_key(store)
    return ("store", store)


# Every CLI command that sends store text to a model, in a mode that does.
MODEL_COMMANDS = {
    "ask": ["ask", "alpha"],
    "build-wiki": ["build-wiki", "--model", "claude", "-o", "wiki"],
    "classify-defeaters": ["classify-defeaters", "--model", "claude"],
    "contradictions": ["contradictions"],
    "derive": ["derive"],
    "list-negative": ["list-negative"],
    "propose-update": ["propose-update"],
    "repair": ["repair", "gamma"],
    "repair-premises": ["repair-premises", "alpha"],
    "repair-smuggled": ["repair-smuggled", "gamma"],
    "report": ["report", "gamma", "--model", "claude"],
    "report-gated": ["report-gated", "--model", "claude"],
    "research": ["research", "gamma"],
    "review-beliefs": ["review-beliefs"],
    "review-justifications": ["review-justifications"],
    "review-premises": ["review-premises"],
    "verify": ["verify", "alpha"],
}

# Modes of those commands that call no model and must keep working.
NO_MODEL_MODES = {
    "ask --no-synth": ["ask", "alpha", "--no-synth"],
    "build-wiki": ["build-wiki", "-o", "wiki"],
    "contradictions --accept": ["contradictions", "--accept", "plan.md"],
    "derive --dry-run": ["derive", "--dry-run"],
    "list-negative --no-llm": ["list-negative", "--no-llm"],
    "report": ["report", "gamma"],
    "report-gated": ["report-gated"],
    "verify --dry-run": ["verify", "alpha", "--dry-run"],
}


class TestTrapIsLive:
    """Without either switch, each listed command reaches the transport.

    This is what makes "the transport was never reached" meaningful in the
    refusal tests below.
    """

    @pytest.mark.parametrize("name", sorted(MODEL_COMMANDS))
    def test_command_reaches_transport_by_default(self, name, store,
                                                  transport, cwd):
        run_cli(*MODEL_COMMANDS[name], db_path=store)
        assert any(t.startswith("subprocess") for t in transport), name


class TestCliRefuses:

    @pytest.mark.parametrize("name", sorted(MODEL_COMMANDS))
    def test_command_refuses_before_anything(self, name, switch, store,
                                             transport, cwd):
        kind, named = switch
        out, err, code = run_cli(*MODEL_COMMANDS[name], db_path=store)
        assert code == REFUSED_EXIT, (name, code, err)
        assert transport == []
        assert out == ""
        lines = err.strip().splitlines()
        assert len(lines) == 1, err
        assert lines[0].startswith("Error: model calls are refused")
        assert named in lines[0]
        if kind == "store":
            assert KEY in lines[0]
            assert "model-calls allow" in lines[0]
        else:
            assert "unset" in lines[0]
        assert list(cwd.iterdir()) == []

    @pytest.mark.parametrize("name", sorted(NO_MODEL_MODES))
    def test_mode_without_model_keeps_working(self, name, switch, store,
                                              transport, cwd):
        (cwd / "plan.md").write_text("# Contradictions\n")
        out, err, code = run_cli(*NO_MODEL_MODES[name], db_path=store)
        assert code == 0, (name, err)
        assert transport == []
        assert "refused" not in err

    def test_copy_of_store_refuses(self, store, tmp_path, transport, cwd):
        set_store_key(store)
        copy = tmp_path / "elsewhere" / "copy.db"
        copy.parent.mkdir()
        shutil.copyfile(store, copy)
        out, err, code = run_cli("review-beliefs", db_path=str(copy))
        assert code == REFUSED_EXIT
        assert str(copy) in err
        assert transport == []

    @pytest.mark.parametrize("value", ["1", "yes", "true", "false", "no"])
    def test_any_env_value_but_empty_or_zero_refuses(self, value, store,
                                                     transport, cwd,
                                                     monkeypatch):
        monkeypatch.setenv(ENV, value)
        out, err, code = run_cli("derive", db_path=store)
        assert code == REFUSED_EXIT
        assert transport == []

    @pytest.mark.parametrize("value", ["", "0"])
    def test_empty_or_zero_env_allows(self, value, store, transport, cwd,
                                      monkeypatch):
        monkeypatch.setenv(ENV, value)
        run_cli("derive", db_path=store)
        assert "subprocess.run" in transport

    def test_env_refuses_with_no_store_file(self, tmp_path, transport, cwd,
                                            monkeypatch):
        monkeypatch.setenv(ENV, "1")
        missing = str(tmp_path / "missing.db")
        out, err, code = run_cli("derive", db_path=missing)
        assert code == REFUSED_EXIT
        assert transport == []


class TestModelCallsCommand:

    def test_status_of_new_store_is_allowed(self, store, cwd):
        out, err, code = run_cli("model-calls", "status", db_path=store)
        assert code == 0
        assert "Model calls: allowed" in out

    def test_refuse_sets_the_key_and_status_shows_it(self, store, cwd):
        out, err, code = run_cli("model-calls", "refuse", db_path=store)
        assert code == 0
        assert store_key(store) == "refuse"
        out, err, code = run_cli("model-calls", "status", db_path=store)
        assert code == 0
        assert "Model calls: refused" in out
        assert store in out

    def test_allow_after_refuse_restores_default(self, store, transport, cwd):
        run_cli("model-calls", "refuse", db_path=store)
        out, err, code = run_cli("model-calls", "allow", db_path=store)
        assert code == 0
        assert store_key(store) is None
        out, err, code = run_cli("model-calls", "status", db_path=store)
        assert "Model calls: allowed" in out
        run_cli("derive", db_path=store)
        assert "subprocess.run" in transport

    def test_key_survives_an_ordinary_write(self, store, transport, cwd):
        run_cli("model-calls", "refuse", db_path=store)
        out, err, code = run_cli("add", "epsilon", "Epsilon holds",
                                 db_path=store)
        assert code == 0
        run_cli("retract", "beta", db_path=store)
        assert store_key(store) == "refuse"
        out, err, code = run_cli("contradictions", db_path=store)
        assert code == REFUSED_EXIT
        assert transport == []

    def test_refused_store_still_serves_commands_without_model(self, store,
                                                               cwd):
        run_cli("model-calls", "refuse", db_path=store)
        out, err, code = run_cli("show", "alpha", db_path=store)
        assert code == 0
        assert "Alpha holds" in out

    def test_status_names_the_environment(self, store, cwd, monkeypatch):
        monkeypatch.setenv(ENV, "1")
        out, err, code = run_cli("model-calls", "status", db_path=store)
        assert code == 0
        assert "Model calls: refused" in out
        assert ENV in out

    def test_allow_while_env_refuses_says_so(self, store, cwd, monkeypatch):
        run_cli("model-calls", "refuse", db_path=store)
        monkeypatch.setenv(ENV, "1")
        out, err, code = run_cli("model-calls", "allow", db_path=store)
        assert code == 0
        assert store_key(store) is None
        assert "Model calls: refused" in out
        assert ENV in out

    def test_refuse_on_missing_store_fails_without_creating_it(self, tmp_path,
                                                               cwd):
        missing = tmp_path / "missing.db"
        out, err, code = run_cli("model-calls", "refuse",
                                 db_path=str(missing))
        assert code == 1
        assert "not found" in err
        assert not missing.exists()


class TestInvokeModel:
    """The one place that refuses: invoke_model and its API siblings."""

    @pytest.mark.parametrize("model", ["claude", "gemini:example",
                                       "ollama:example", "api:example",
                                       "vertex:example", "openai:example"])
    def test_env_refuses_before_any_transport(self, model, transport,
                                              monkeypatch):
        from reasons.llm import invoke_model
        monkeypatch.setenv(ENV, "1")
        with pytest.raises(Exception) as exc_info:
            invoke_model("a prompt", model=model)
        assert refused_type_name(exc_info) == "ModelCallsRefused"
        assert ENV in str(exc_info.value)
        assert transport == []

    @pytest.mark.parametrize("model", ["claude", "api:example",
                                       "vertex:example", "openai:example"])
    def test_without_switch_transport_is_reached(self, model, transport):
        from reasons.llm import invoke_model
        with pytest.raises(TransportReached):
            invoke_model("a prompt", model=model)
        assert transport

    def test_api_siblings_refuse_before_client(self, transport, monkeypatch):
        from reasons.llm import _invoke_api, _invoke_openai
        monkeypatch.setenv(ENV, "1")
        for call in (lambda: _invoke_api("p", "api:example"),
                     lambda: _invoke_api("p", "vertex:example"),
                     lambda: _invoke_openai("p", "openai:example")):
            with pytest.raises(Exception) as exc_info:
                call()
            assert refused_type_name(exc_info) == "ModelCallsRefused"
        assert transport == []

    def test_store_in_use_refuses(self, store, transport):
        from reasons.llm import invoke_model
        from reasons.model_calls import using_store
        set_store_key(store)
        with using_store(store), pytest.raises(Exception) as exc_info:
            invoke_model("a prompt", model="claude")
        assert refused_type_name(exc_info) == "ModelCallsRefused"
        assert store in str(exc_info.value)
        assert transport == []

    def test_call_with_no_store_consults_env_alone(self, store, transport):
        from reasons.llm import invoke_model
        set_store_key(store)
        with pytest.raises(TransportReached):
            invoke_model("a prompt", model="claude")


def api_calls():
    from reasons import ask as ask_mod
    return {
        "ask.ask": lambda db: ask_mod.ask("alpha", db_path=db),
        "build_wiki": lambda db: api.build_wiki(output_dir="wiki",
                                                model="claude", db_path=db),
        "classify_defeat_reason_types":
            lambda db: api.classify_defeat_reason_types(model="claude",
                                                        db_path=db),
        "detect_contradictions":
            lambda db: api.detect_contradictions(db_path=db),
        "list_negative": lambda db: api.list_negative(db_path=db),
        "propose_update": lambda db: api.propose_update(db_path=db),
        "repair": lambda db: api.repair(belief_ids=["gamma"], db_path=db),
        "repair_premises":
            lambda db: api.repair_premises(belief_ids=["alpha"], db_path=db),
        "repair_smuggled":
            lambda db: api.repair_smuggled(belief_ids=["gamma"], db_path=db),
        "report_belief": lambda db: api.report_belief("gamma", model="claude",
                                                      db_path=db),
        "report_gated": lambda db: api.report_gated(model="claude",
                                                    db_path=db),
        "review_beliefs": lambda db: api.review_beliefs(db_path=db),
        "review_justifications":
            lambda db: api.review_justifications(db_path=db),
        "review_premises": lambda db: api.review_premises(db_path=db),
        "verify_belief": lambda db: api.verify_belief("alpha", db_path=db),
    }


API_NAMES = sorted(api_calls())


class TestApiRefuses:

    @pytest.mark.parametrize("name", API_NAMES)
    def test_function_reaches_transport_by_default(self, name, store,
                                                   transport, cwd):
        try:
            api_calls()[name](store)
        except TransportReached:
            pass
        assert any(t.startswith("subprocess") for t in transport), name

    @pytest.mark.parametrize("name", API_NAMES)
    def test_function_refuses_at_entry(self, name, switch, store, transport,
                                       cwd, capsys):
        kind, named = switch
        with pytest.raises(Exception) as exc_info:
            api_calls()[name](store)
        assert refused_type_name(exc_info) == "ModelCallsRefused"
        assert named in str(exc_info.value)
        assert transport == []
        captured = capsys.readouterr()
        assert captured.out == "" and captured.err == ""
        assert list(cwd.iterdir()) == []

    def test_modes_without_model_keep_working(self, switch, store, transport,
                                              cwd):
        from reasons import ask as ask_mod
        api.report_gated(db_path=store)
        api.report_belief("gamma", db_path=store)
        api.verify_belief("alpha", dry_run=True, db_path=store)
        api.list_negative(skip_llm=True, db_path=store)
        api.build_wiki(output_dir="wiki", db_path=store)
        ask_mod.ask("alpha", no_synth=True, db_path=store)
        assert transport == []


class FakePg:
    """Stands in for PgApi: keeps network metadata, refuses everything else."""

    meta: ClassVar[dict] = {}
    opened: ClassVar[list] = []
    reached: ClassVar[list] = []

    def __init__(self, conninfo, domain_id):
        FakePg.opened.append(domain_id)
        self.domain_id = domain_id

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def close(self):
        pass

    def get_network_meta(self, key):
        return FakePg.meta.get((self.domain_id, key))

    def set_network_meta(self, key, value):
        FakePg.meta[(self.domain_id, key)] = value

    def delete_network_meta(self, key):
        FakePg.meta.pop((self.domain_id, key), None)

    def list_negative(self, visible_to=None, model="claude", skip_llm=False):
        FakePg.reached.append(("list_negative", skip_llm))
        return {"negative": [], "count": 0, "candidates": 0, "total": 0}

    def __getattr__(self, name):
        FakePg.reached.append(name)
        raise TransportReached(f"PgApi.{name}")


PG = ("postgresql://example.invalid/beliefs", "domain-one")

PG_MODEL_COMMANDS = {
    "list-negative": ["list-negative"],
    "report": ["report", "gamma", "--model", "claude"],
    "report-gated": ["report-gated", "--model", "claude"],
    "verify": ["verify", "alpha"],
}


@pytest.fixture
def fake_pg(monkeypatch):
    FakePg.meta = {}
    FakePg.opened = []
    FakePg.reached = []
    monkeypatch.setattr("reasons.pg.PgApi", FakePg)
    return FakePg


class TestPostgres:

    def test_refuse_allow_status(self, fake_pg, cwd):
        out, err, code = run_cli("model-calls", "refuse", pg=PG)
        assert code == 0, err
        assert fake_pg.meta[(PG[1], KEY)] == "refuse"
        out, err, code = run_cli("model-calls", "status", pg=PG)
        assert "Model calls: refused" in out
        assert PG[1] in out
        assert PG[0] not in out
        out, err, code = run_cli("model-calls", "allow", pg=PG)
        assert code == 0
        assert (PG[1], KEY) not in fake_pg.meta

    @pytest.mark.parametrize("name", sorted(PG_MODEL_COMMANDS))
    def test_store_key_refuses(self, name, fake_pg, transport, cwd):
        fake_pg.meta[(PG[1], KEY)] = "refuse"
        out, err, code = run_cli(*PG_MODEL_COMMANDS[name], pg=PG)
        assert code == REFUSED_EXIT, err
        assert PG[1] in err
        assert PG[0] not in err
        assert fake_pg.reached == []
        assert transport == []

    @pytest.mark.parametrize("name", sorted(PG_MODEL_COMMANDS))
    def test_env_refuses_without_opening_store(self, name, fake_pg,
                                               transport, cwd, monkeypatch):
        monkeypatch.setenv(ENV, "1")
        out, err, code = run_cli(*PG_MODEL_COMMANDS[name], pg=PG)
        assert code == REFUSED_EXIT
        assert fake_pg.opened == []
        assert transport == []

    def test_mode_without_model_keeps_working(self, fake_pg, transport, cwd):
        fake_pg.meta[(PG[1], KEY)] = "refuse"
        out, err, code = run_cli("list-negative", "--no-llm", pg=PG)
        assert code == 0, err
        assert fake_pg.reached == [("list_negative", True)]

    def test_api_refuses_at_entry(self, fake_pg, transport):
        fake_pg.meta[(PG[1], KEY)] = "refuse"
        with pytest.raises(Exception) as exc_info:
            api.list_negative(pg_conninfo=PG[0], domain_id=PG[1])
        assert refused_type_name(exc_info) == "ModelCallsRefused"
        assert fake_pg.reached == []


@pytest.mark.pg
class TestPostgresMeta:

    def test_network_meta_round_trip(self, pg_api):
        assert pg_api.get_network_meta(KEY) is None
        pg_api.set_network_meta(KEY, "refuse")
        assert pg_api.get_network_meta(KEY) == "refuse"
        pg_api.delete_network_meta(KEY)
        assert pg_api.get_network_meta(KEY) is None
