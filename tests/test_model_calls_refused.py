"""Tests for refusing model calls by an environment variable or a store key.

Every model transport is replaced by a trap that records the touch and
raises, so no test here can reach a real model; a test of a refusal also
asserts that the trap was never touched.
"""

import os
import shutil
import sqlite3
import sys
import types
from io import StringIO
from typing import ClassVar
from unittest.mock import patch

import pytest

from reasons import Justification, api
from reasons.cli import main
from tests.conftest import skip_no_pg


ENV = "REASONS_NO_MODEL"
KEY = "model_calls"
REFUSED_EXIT = 3


class TransportReached(AssertionError):
    """Raised by a trapped transport; a refusal test must never see it."""


class Touches(list):
    """The transport touches; ``hook(name)`` runs inside a trap first."""
    hook = None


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

    touched = Touches()

    def trap(name):
        def _trap(*args, **kwargs):
            touched.append(name)
            if touched.hook is not None:
                touched.hook(name)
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


REFUSAL_TABLE = "model_call_refusal"


def set_store_key(db, value="refuse"):
    """Write the level as a raw statement, as another program might."""
    conn = sqlite3.connect(db)
    with conn:
        conn.execute(f"CREATE TABLE IF NOT EXISTS {REFUSAL_TABLE} ("
                     "id INTEGER PRIMARY KEY CHECK (id = 1), "
                     "level TEXT NOT NULL)")
        conn.execute(
            f"INSERT OR REPLACE INTO {REFUSAL_TABLE} (id, level) VALUES (1, ?)",
            (value,),
        )
    conn.close()


def store_key(db):
    """The level as the table holds it, read with a raw statement."""
    conn = sqlite3.connect(db)
    try:
        has_table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
            (REFUSAL_TABLE,)).fetchone()
        row = conn.execute(
            f"SELECT level FROM {REFUSAL_TABLE} WHERE id = 1").fetchone() \
            if has_table else None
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


def trap_command(monkeypatch, name):
    """Replace the CLI handler of a command; return the list of its runs."""
    ran = []
    handler = "cmd_" + ("repair" if name == "research" else name).replace("-", "_")
    monkeypatch.setattr(f"reasons.cli.{handler}", lambda args: ran.append(name))
    return ran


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
        with pytest.raises(BaseException) as exc_info:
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
            with pytest.raises(BaseException) as exc_info:
                call()
            assert refused_type_name(exc_info) == "ModelCallsRefused"
        assert transport == []

    def test_store_in_use_refuses(self, store, transport):
        from reasons.llm import invoke_model
        from reasons.model_calls import using_store
        set_store_key(store)
        with using_store(store), pytest.raises(BaseException) as exc_info:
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
        with pytest.raises(BaseException) as exc_info:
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
        self.conninfo = conninfo
        self.domain_id = domain_id

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def close(self):
        pass

    def get_network_meta(self, key):
        if self.domain_id == "domain-broken":
            # A driver error that quotes its connection string.
            raise RuntimeError(f"could not connect with {self.conninfo}")
        return FakePg.meta.get((self.domain_id, key))

    def holds_data(self):
        return any(d == self.domain_id for d, _ in FakePg.meta)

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
    FakePg.meta = {(PG[1], "schema_version"): "1.0"}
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
        with pytest.raises(BaseException) as exc_info:
            api.list_negative(pg_conninfo=PG[0], domain_id=PG[1])
        assert refused_type_name(exc_info) == "ModelCallsRefused"
        assert fake_pg.reached == []


    def test_refuse_on_domain_without_data_fails(self, fake_pg, cwd):
        out, err, code = run_cli("model-calls", "refuse",
                                 pg=(PG[0], "domain-empty"))
        assert code == 1
        assert "domain-empty" in err
        assert "no data" in err
        assert (("domain-empty", KEY)) not in fake_pg.meta

    def test_env_connection_string_is_used(self, fake_pg, transport, cwd,
                                           monkeypatch):
        fake_pg.meta[(PG[1], KEY)] = "refuse"
        monkeypatch.setenv("REASONS_PG_CONNINFO", PG[0])
        monkeypatch.setenv("REASONS_DOMAIN_ID", PG[1])
        ran = trap_command(monkeypatch, "verify")
        out, err, code = run_cli("verify", "alpha")
        assert code == REFUSED_EXIT, err
        assert ran == []
        assert fake_pg.reached == []

    @pytest.mark.parametrize("name", sorted(PG_MODEL_COMMANDS))
    def test_refused_handler_never_runs(self, name, fake_pg, transport, cwd,
                                        monkeypatch):
        fake_pg.meta[(PG[1], KEY)] = "refuse"
        ran = trap_command(monkeypatch, name)
        out, err, code = run_cli(*PG_MODEL_COMMANDS[name], pg=PG)
        assert code == REFUSED_EXIT
        assert ran == []


SECRET = "s3cret-pass-word"
SECRET_PG = (f"postgresql://reader:{SECRET}@db.example.invalid/beliefs",
             "domain-one")


class TestConnectionStringNeverShown:

    def test_cli_output_never_carries_the_password(self, fake_pg, transport,
                                                   cwd):
        seen = []
        for argv in (["model-calls", "refuse"], ["model-calls", "status"],
                     ["verify", "alpha"], ["list-negative"],
                     ["model-calls", "allow"]):
            seen.append(run_cli(*argv, pg=SECRET_PG))
        broken = (SECRET_PG[0], "domain-broken")
        seen.append(run_cli("verify", "alpha", pg=broken))
        seen.append(run_cli("model-calls", "status", pg=broken))
        for out, err, code in seen:
            assert SECRET not in out and SECRET not in err
        assert seen[2][2] == REFUSED_EXIT
        assert seen[5][2] == 1 and "Traceback" not in seen[5][1]
        assert seen[6][2] == 1

    def test_refusal_exception_never_carries_the_password(self, fake_pg,
                                                          transport):
        fake_pg.meta[(PG[1], KEY)] = "refuse"
        with pytest.raises(BaseException) as exc_info:
            api.list_negative(pg_conninfo=SECRET_PG[0], domain_id=PG[1])
        exc = exc_info.value
        assert type(exc).__name__ == "ModelCallsRefused"
        for text in (str(exc), repr(exc), repr(vars(exc)), repr(exc.args)):
            assert SECRET not in text

    def test_store_description_never_carries_the_password(self):
        from reasons.model_calls import PgStore, describe_store
        store = PgStore(SECRET_PG[0], PG[1])
        assert SECRET not in repr(store)
        assert SECRET not in str(store)
        assert SECRET not in describe_store(store)


# Second round: the key under concurrent writers and copies, refusals in
# the middle of a run, the record of the store in use, levels, fail-closed
# values, export and import, damaged stores.

LANG_ONLY = "refuse-language-models"
NOT_IN_MAIN_FILE_EXIT = 4


class TestHandlerNeverRuns:
    """A refused command is stopped before its handler runs at all."""

    @pytest.mark.parametrize("name", sorted(MODEL_COMMANDS))
    def test_refused_handler_never_runs(self, name, switch, store, transport,
                                        cwd, monkeypatch):
        ran = trap_command(monkeypatch, name)
        out, err, code = run_cli(*MODEL_COMMANDS[name], db_path=store)
        assert code == REFUSED_EXIT
        assert ran == []

    @pytest.mark.parametrize("argv", [
        ["ask", "alpha", "--dual", "--full-sources", "chunks.db"],
        ["ask", "alpha", "--no-synth", "--dual", "--full-sources", "chunks.db"],
    ])
    def test_ask_dual_refused_early(self, argv, switch, store, transport, cwd,
                                    monkeypatch):
        ran = trap_command(monkeypatch, "ask")
        out, err, code = run_cli(*argv, db_path=store)
        assert code == REFUSED_EXIT, err
        assert ran == []
        assert transport == []

    def test_ask_dual_refuses_at_api_entry(self, switch, store, transport,
                                           capsys):
        from reasons import ask as ask_mod
        with pytest.raises(BaseException) as exc_info:
            ask_mod.ask("alpha", no_synth=True, dual=True,
                        sources_db="chunks.db", db_path=store)
        assert refused_type_name(exc_info) == "ModelCallsRefused"
        assert transport == []
        captured = capsys.readouterr()
        assert captured.out == "" and captured.err == ""

    def test_cli_puts_the_store_in_use(self, store, cwd, monkeypatch):
        from reasons.model_calls import store_in_use
        seen = []

        def fake_invoke(prompt, model="claude", timeout=300):
            seen.append(store_in_use())
            return ""

        monkeypatch.setattr("reasons.llm.invoke_model", fake_invoke)
        out, err, code = run_cli("derive", "--no-report", db_path=store)
        assert code == 0, err
        assert seen == [store]


def repair_inputs(store):
    nodes = api.export_network(db_path=store)["nodes"]
    results = [{"id": "gamma", "valid": False, "sufficient": False,
                "comment": "a premise is missing"}]
    return results, nodes


class TestRepairOrchestrators:

    @pytest.mark.parametrize("name", ["repair_beliefs",
                                      "repair_smuggled_beliefs"])
    def test_reach_transport_by_default(self, name, store, transport):
        from reasons import repair
        results, nodes = repair_inputs(store)
        try:
            getattr(repair, name)(results, nodes, db_path=store)
        except TransportReached:
            pass
        assert any(t.startswith("subprocess") for t in transport)

    @pytest.mark.parametrize("name", ["repair_beliefs",
                                      "repair_smuggled_beliefs"])
    def test_refuse_for_their_store(self, name, switch, store, transport):
        from reasons import repair
        results, nodes = repair_inputs(store)
        with pytest.raises(BaseException) as exc_info:
            getattr(repair, name)(results, nodes, db_path=store)
        assert refused_type_name(exc_info) == "ModelCallsRefused"
        assert transport == []


class TestConcurrentWriter:
    """B1: a writer that loaded before the key changed saves after it."""

    def test_writer_loaded_before_refuse_leaves_store_refusing(self, store,
                                                               cwd):
        with api._with_network(store, write=True) as net:
            out, err, code = run_cli("model-calls", "refuse", db_path=store)
            assert code == 0, err
            net.add_node(id="late", text="A late ordinary write")
        assert store_key(store) == "refuse"
        assert "late" in api.export_network(db_path=store)["nodes"]

    def test_writer_loaded_before_allow_leaves_store_allowing(self, store,
                                                              cwd):
        set_store_key(store)
        with api._with_network(store, write=True) as net:
            out, err, code = run_cli("model-calls", "allow", db_path=store)
            assert code == 0, err
            net.add_node(id="late", text="A late ordinary write")
        assert store_key(store) is None
        assert "late" in api.export_network(db_path=store)["nodes"]

    def test_refuse_keeps_rows_written_meanwhile(self, store, cwd):
        api.add_node("epsilon", "Epsilon holds", db_path=store)
        out, err, code = run_cli("model-calls", "refuse", db_path=store)
        assert "epsilon" in api.export_network(db_path=store)["nodes"]

    def test_refuse_does_not_turn_another_file_into_a_store(self, tmp_path,
                                                            cwd):
        other = tmp_path / "chunks.db"
        conn = sqlite3.connect(other)
        with conn:
            conn.execute("CREATE TABLE chunks (text TEXT)")
        conn.close()
        out, err, code = run_cli("model-calls", "refuse", db_path=str(other))
        assert code == 1
        conn = sqlite3.connect(other)
        tables = {r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'")}
        conn.close()
        assert tables == {"chunks"}


class TestCopyOfMainFile:
    """B2: a copy of the main file once the command reported the key."""

    def copy_of(self, store, tmp_path):
        copy = tmp_path / "copy.db"
        shutil.copyfile(store, copy)
        return store_key(str(copy))

    def test_idle_second_connection_copy_carries_key(self, store, tmp_path,
                                                     cwd):
        keep = sqlite3.connect(store)
        keep.execute("SELECT count(*) FROM nodes").fetchone()
        try:
            out, err, code = run_cli("model-calls", "refuse", db_path=store)
            assert code == 0, err
            assert self.copy_of(store, tmp_path) == "refuse"
        finally:
            keep.close()

    @pytest.mark.parametrize("action", ["refuse", "allow"])
    def test_reader_holding_store_gets_warning_or_carried_key(
            self, action, store, tmp_path, cwd):
        if action == "allow":
            set_store_key(store)
        keep = sqlite3.connect(store, isolation_level=None)
        keep.execute("BEGIN")
        keep.execute("SELECT count(*) FROM nodes").fetchone()
        try:
            out, err, code = run_cli("model-calls", action, db_path=store)
            in_copy = self.copy_of(store, tmp_path)
        finally:
            keep.execute("COMMIT")
            keep.close()
        carried = (in_copy == "refuse") == (action == "refuse")
        if code == 0:
            assert carried
        else:
            assert code == NOT_IN_MAIN_FILE_EXIT, err
            lines = err.strip().splitlines()
            assert len(lines) == 1, err
            assert "copy" in lines[0]
        expected = "refuse" if action == "refuse" else None
        assert store_key(store) == expected


@pytest.fixture(scope="module")
def big_store_file(tmp_path_factory):
    """A store with enough beliefs for several batches of every command."""
    folder = tmp_path_factory.mktemp("big")
    db = str(folder / "big.db")
    api.init_db(db_path=db)
    with api._with_network(db, write=True) as net:
        net.add_node(id="p0", text="Premise zero holds")
        for i in range(120):
            net.add_node(id=f"t{i % 25:02d}x-d{i}", text=f"Derived claim {i} follows",
                         justifications=[Justification(type="SL",
                                                       antecedents=["p0"])])
    return db


@pytest.fixture
def big_store(big_store_file, tmp_path):
    db = tmp_path / "big.db"
    shutil.copyfile(big_store_file, db)
    return str(db)


MIDRUN = {
    "review-beliefs": ["review-beliefs"],
    "build-wiki --parallel 2": ["build-wiki", "--model", "claude", "-o",
                                "wiki", "--parallel", "2"],
    "propose-update": ["propose-update"],
    "contradictions": ["contradictions"],
}


class TestRefusalInTheMiddleOfARun:
    """F1: the key set after the first batch stops the run with exit 3.

    The key is set in this process, through the record of the store in use
    (api.refuse_model_calls updates it); a key set by another process is
    seen by the next command.
    """

    @pytest.mark.parametrize("name", sorted(MIDRUN))
    def test_refusal_after_first_batch_exits_3(self, name, big_store,
                                               transport, cwd, capsys):
        import threading
        done = []
        refused = threading.Event()

        def hook(_name):
            # The first call sets the key; a call already past its check in
            # another worker waits for that, as a slower model call would.
            if not done:
                done.append(True)
                api.refuse_model_calls(db_path=big_store)
                refused.set()
            else:
                refused.wait(10)

        transport.hook = hook
        out, err, code = run_cli(*MIDRUN[name], db_path=big_store)
        calls = [t for t in transport if t.startswith("subprocess")]
        assert code == REFUSED_EXIT, (code, err[-400:])
        assert err.strip().splitlines()[-1].startswith(
            "Error: model calls are refused")
        width = 2 if "--parallel" in MIDRUN[name] else 1
        assert 1 <= len(calls) <= width
        written = sorted(str(p.relative_to(cwd)) for p in cwd.rglob("*"))
        with capsys.disabled():
            print(f"\n[{name}] files written before the refusal: {written}")


class TestStoreRecord:
    """F2: the record of the store in use is per thread of execution."""

    def test_two_threads_exiting_out_of_order(self, tmp_path):
        import threading
        from reasons.model_calls import store_in_use, using_store
        a, r = str(tmp_path / "a.db"), str(tmp_path / "r.db")
        a_in, r_in, a_out = (threading.Event() for _ in range(3))
        seen = {}

        def run_a():
            with using_store(a):
                a_in.set()
                r_in.wait(5)
            a_out.set()

        def run_r():
            a_in.wait(5)
            with using_store(r):
                r_in.set()
                a_out.wait(5)
                seen["r"] = store_in_use()
            seen["r_after"] = store_in_use()

        threads = [threading.Thread(target=run_a), threading.Thread(target=run_r)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert seen == {"r": r, "r_after": None}
        assert store_in_use() is None

    @pytest.mark.parametrize("order", [("allow", "refuse", "allow"),
                                       ("refuse", "allow", "refuse")])
    def test_refusing_and_allowing_stores_alternate(self, order, tmp_path,
                                                    transport):
        from reasons import review
        from reasons.model_calls import store_in_use
        stores = {}
        for which in ("allow", "refuse"):
            folder = tmp_path / which
            folder.mkdir()
            stores[which] = build_store(folder / "beliefs.db")
        set_store_key(stores["refuse"])
        for which in order:
            del transport[:]
            if which == "refuse":
                with pytest.raises(BaseException) as exc_info:
                    api.review_beliefs(db_path=stores["refuse"])
                assert refused_type_name(exc_info) == "ModelCallsRefused"
                assert transport == []
            else:
                api.review_beliefs(db_path=stores["allow"])
                assert "subprocess.run" in transport
        assert store_in_use() is None
        del transport[:]
        review.review_beliefs(api.export_network(
            db_path=stores["allow"])["nodes"])
        assert "subprocess.run" in transport

    def test_record_restored_after_exception(self, tmp_path):
        from reasons.model_calls import (
            refuses_model_calls, store_in_use, using_store)
        outer, inner = str(tmp_path / "outer.db"), str(tmp_path / "inner.db")

        @refuses_model_calls()
        def failing(db_path):
            assert store_in_use() == inner
            raise ValueError("boom")

        with using_store(outer):
            with pytest.raises(ValueError):
                failing(db_path=inner)
            assert store_in_use() == outer
        assert store_in_use() is None

    def test_worker_threads_see_the_record(self, store, transport):
        from reasons import review_premises
        from reasons.model_calls import store_in_use, using_store
        seen = []
        transport.hook = lambda _name: seen.append(store_in_use())
        nodes = api.export_network(db_path=store)["nodes"]
        with using_store(store):
            review_premises.review_premises(
                nodes, ["alpha", "beta"],
                {"alpha": "Alpha holds.", "beta": "Beta has a bug."},
                batch_size=1, parallel=2)
        assert seen and all(s == store for s in seen)


class TestEmbeddingCommandTable:
    """A command listed as calling an embedding endpoint is refused early
    by the environment and by the level refuse, not by
    refuse-language-models."""

    @pytest.fixture
    def listed(self, monkeypatch):
        monkeypatch.setattr("reasons.cli._EMBEDDING_CALLING_COMMANDS",
                            {"show": lambda a: True})
        return trap_command(monkeypatch, "show")

    @pytest.mark.parametrize("value", ["refuse", "Refuse"])
    def test_refused_by_level_refuse(self, value, listed, store, cwd):
        set_store_key(store, value)
        out, err, code = run_cli("show", "alpha", db_path=store)
        assert code == REFUSED_EXIT
        assert listed == []

    def test_refused_by_env(self, listed, store, cwd, monkeypatch):
        monkeypatch.setenv(ENV, "1")
        out, err, code = run_cli("show", "alpha", db_path=store)
        assert code == REFUSED_EXIT
        assert listed == []

    def test_left_by_language_model_level(self, listed, store, cwd):
        set_store_key(store, LANG_ONLY)
        out, err, code = run_cli("show", "alpha", db_path=store)
        assert code == 0
        assert listed == ["show"]


class TestKeyValues:
    """F3: only a missing key allows; unknown values refuse everything."""

    @pytest.mark.parametrize("value", ["Refuse", "REFUSE", "refuse ",
                                       " refuse", "", "yes", "true", "1",
                                       "allow"])
    def test_unknown_value_refuses(self, value, store, transport, cwd):
        set_store_key(store, value)
        out, err, code = run_cli("derive", db_path=store)
        assert code == REFUSED_EXIT, err
        assert transport == []
        out, err, code = run_cli("model-calls", "status", db_path=store)
        assert code == 0
        assert "Model calls: refused" in out
        assert repr(value) in out
        assert "not a known level" in out

    @pytest.mark.parametrize("value", ["Refuse", "", "allow",
                                       "refuse-language-models ",
                                       " refuse-language-models"])
    def test_unknown_value_refuses_embeddings(self, value, store):
        from reasons.model_calls import check_embedding_calls, using_store
        set_store_key(store, value)
        with using_store(store), pytest.raises(BaseException) as exc_info:
            check_embedding_calls()
        assert refused_type_name(exc_info) == "ModelCallsRefused"


class TestLevels:
    """B3: `refuse` refuses every model call, `refuse-language-models`
    leaves embedding calls to their endpoint; the environment refuses all."""

    def test_except_embeddings_sets_the_language_model_level(self, store,
                                                             transport, cwd):
        out, err, code = run_cli("model-calls", "refuse",
                                 "--except-embeddings", db_path=store)
        assert code == 0, err
        assert store_key(store) == LANG_ONLY
        out, err, code = run_cli("model-calls", "status", db_path=store)
        assert LANG_ONLY in out
        out, err, code = run_cli("derive", db_path=store)
        assert code == REFUSED_EXIT
        assert transport == []

    def test_status_prints_the_level(self, store, cwd):
        run_cli("model-calls", "refuse", db_path=store)
        out, err, code = run_cli("model-calls", "status", db_path=store)
        assert "refuse (every model call, embeddings included)" in out

    @pytest.mark.parametrize("value,refused", [
        (None, False), ("refuse", True), (LANG_ONLY, False)])
    def test_embedding_calls_by_level(self, value, refused, store):
        from reasons.model_calls import check_embedding_calls, using_store
        if value is not None:
            set_store_key(store, value)
        with using_store(store):
            if refused:
                with pytest.raises(BaseException) as exc_info:
                    check_embedding_calls()
                assert refused_type_name(exc_info) == "ModelCallsRefused"
            else:
                check_embedding_calls()

    def test_env_refuses_embeddings(self, store, monkeypatch):
        from reasons.model_calls import check_embedding_calls, using_store
        set_store_key(store, LANG_ONLY)
        monkeypatch.setenv(ENV, "1")
        for context in (using_store(store), using_store(None)):
            with context, pytest.raises(BaseException) as exc_info:
                check_embedding_calls()
            assert refused_type_name(exc_info) == "ModelCallsRefused"

    def test_no_store_and_no_env_allows_embeddings(self):
        from reasons.model_calls import check_embedding_calls
        check_embedding_calls()

    def test_language_model_level_refuses_language_models_at_api(
            self, store, transport):
        set_store_key(store, LANG_ONLY)
        with pytest.raises(BaseException) as exc_info:
            api.review_beliefs(db_path=store)
        assert refused_type_name(exc_info) == "ModelCallsRefused"
        assert transport == []


class TestExportImport:
    """F5: the level travels through export and import-json."""

    def test_export_writes_the_level(self, store, tmp_path, cwd):
        run_cli("model-calls", "refuse", db_path=store)
        target = tmp_path / "out.json"
        run_cli("export", "-o", str(target), db_path=store)
        import json
        assert json.loads(target.read_text())["meta"][KEY] == "refuse"

    def test_import_into_fresh_store_sets_the_key(self, store, tmp_path,
                                                  transport, cwd):
        run_cli("model-calls", "refuse", db_path=store)
        target = tmp_path / "out.json"
        run_cli("export", "-o", str(target), db_path=store)
        fresh = str(tmp_path / "fresh.db")
        run_cli("init", db_path=fresh)
        out, err, code = run_cli("import-json", str(target), db_path=fresh)
        assert code == 0, err
        assert store_key(fresh) == "refuse"
        out, err, code = run_cli("derive", db_path=fresh)
        assert code == REFUSED_EXIT
        assert transport == []

    def test_import_keeps_the_store_s_own_stricter_key(self, store, tmp_path,
                                                       cwd):
        run_cli("model-calls", "refuse", "--except-embeddings", db_path=store)
        target = tmp_path / "out.json"
        run_cli("export", "-o", str(target), db_path=store)
        own = str(tmp_path / "own.db")
        run_cli("init", db_path=own)
        set_store_key(own, "Refuse")
        run_cli("import-json", str(target), db_path=own)
        assert store_key(own) == "Refuse"

    def test_store_of_an_earlier_build_is_read_and_moved(self, store, cwd,
                                                         transport):
        # Unreleased earlier builds kept the level in network_meta.
        conn = sqlite3.connect(store)
        with conn:
            conn.execute("INSERT OR REPLACE INTO network_meta (key, value) "
                         "VALUES (?, 'refuse')", (KEY,))
        conn.close()
        assert level_of(store) == "refuse"
        out, err, code = run_cli("derive", db_path=store)
        assert code == REFUSED_EXIT and transport == []
        run_cli("model-calls", "refuse", "--except-embeddings", db_path=store)
        conn = sqlite3.connect(store)
        legacy = conn.execute("SELECT value FROM network_meta WHERE key = ?",
                              (KEY,)).fetchone()
        conn.close()
        assert legacy is None
        assert store_key(store) == LANG_ONLY

    def test_save_of_the_network_leaves_the_table_alone(self, store, cwd):
        run_cli("model-calls", "refuse", db_path=store)
        with api._with_network(store, write=True) as net:
            net.meta.pop(KEY, None)
            net.add_node(id="later", text="A later write")
        assert store_key(store) == "refuse"

    def test_export_without_key_has_no_level(self, store, tmp_path, cwd):
        target = tmp_path / "out.json"
        run_cli("export", "-o", str(target), db_path=store)
        import json
        assert KEY not in json.loads(target.read_text())["meta"]

    def test_init_force_makes_a_new_store(self, store, cwd):
        run_cli("model-calls", "refuse", db_path=store)
        out, err, code = run_cli("init", "--force", db_path=store)
        assert code == 0
        assert store_key(store) is None


def damaged_store(kind, tmp_path):
    path = tmp_path / f"{kind}.db"
    if kind == "wrong-columns":
        build_store(path)
        conn = sqlite3.connect(path)
        with conn:
            conn.execute("DROP TABLE network_meta")
            conn.execute("CREATE TABLE network_meta (k TEXT, v TEXT)")
        conn.close()
    elif kind == "not-sqlite":
        path.write_bytes(b"not a sqlite file" * 100)
    elif kind == "unreadable":
        build_store(path)
        path.chmod(0)
    return str(path)


DAMAGED = ["wrong-columns", "not-sqlite", "unreadable"]


class TestDamagedStore:
    """F6: one line on stderr and exit 1, no traceback, nothing sent."""

    @pytest.mark.parametrize("kind", DAMAGED)
    @pytest.mark.parametrize("action", ["status", "refuse", "allow"])
    def test_model_calls_command(self, kind, action, tmp_path, cwd):
        path = damaged_store(kind, tmp_path)
        try:
            out, err, code = run_cli("model-calls", action, db_path=path)
        finally:
            os.chmod(path, 0o600)
        assert code == 1
        assert len(err.strip().splitlines()) == 1, err
        assert "Traceback" not in err

    @pytest.mark.parametrize("kind", DAMAGED)
    def test_model_command_does_not_run(self, kind, tmp_path, transport, cwd,
                                        monkeypatch):
        path = damaged_store(kind, tmp_path)
        ran = trap_command(monkeypatch, "derive")
        try:
            out, err, code = run_cli("derive", db_path=path)
        finally:
            os.chmod(path, 0o600)
        assert code == 1
        assert ran == []
        assert transport == []


def pg_conninfo():
    return os.environ["DATABASE_URL"]


@pytest.fixture
def other_pg_domain():
    """A second, empty PostgreSQL domain, removed after the test."""
    import uuid
    from reasons.pg import PgApi
    domain_id = str(uuid.uuid4())
    yield domain_id
    pg = PgApi(pg_conninfo(), domain_id)
    pg.conn.rollback()
    with pg.conn.cursor() as cur:
        for table in ("rms_propagation_log", "rms_justifications",
                      "rms_nogoods", "rms_network_meta", "rms_nodes"):
            cur.execute(f"DELETE FROM {table} WHERE domain_id = %s",
                        (domain_id,))
    pg.conn.commit()
    pg.close()


@pytest.mark.pg
@skip_no_pg
class TestPostgresServer:
    """Against a real server: the key's read, write and commit."""

    def test_network_meta_round_trip(self, pg_api):
        from reasons.pg import PgApi
        assert pg_api.get_network_meta(KEY) is None
        pg_api.set_network_meta(KEY, "refuse")
        with PgApi(pg_conninfo(), pg_api.domain_id) as other:
            assert other.get_network_meta(KEY) == "refuse"
        pg_api.delete_network_meta(KEY)
        with PgApi(pg_conninfo(), pg_api.domain_id) as other:
            assert other.get_network_meta(KEY) is None
        assert pg_api.holds_data()

    def test_cli_refuse_status_allow(self, pg_api, cwd):
        pg = (pg_conninfo(), pg_api.domain_id)
        out, err, code = run_cli("model-calls", "refuse", pg=pg)
        assert code == 0, err
        out, err, code = run_cli("model-calls", "status", pg=pg)
        assert "Model calls: refused" in out
        out, err, code = run_cli("model-calls", "allow", pg=pg)
        assert code == 0
        assert pg_api.get_network_meta(KEY) is None

    @pytest.mark.parametrize("name", sorted(PG_MODEL_COMMANDS))
    def test_commands_refuse(self, name, pg_api, transport, cwd):
        pg = (pg_conninfo(), pg_api.domain_id)
        run_cli("model-calls", "refuse", pg=pg)
        out, err, code = run_cli(*PG_MODEL_COMMANDS[name], pg=pg)
        assert code == REFUSED_EXIT, err
        assert transport == []

    def test_api_refuses(self, pg_api, transport):
        pg_api.set_network_meta(KEY, "refuse")
        with pytest.raises(BaseException) as exc_info:
            api.list_negative(pg_conninfo=pg_conninfo(),
                              domain_id=pg_api.domain_id)
        assert refused_type_name(exc_info) == "ModelCallsRefused"
        assert transport == []

    def test_refuse_on_domain_without_data_fails(self, other_pg_domain, cwd):
        out, err, code = run_cli("model-calls", "refuse",
                                 pg=(pg_conninfo(), other_pg_domain))
        assert code == 1
        assert "no data" in err

    def test_export_and_import_carry_the_level(self, pg_api, other_pg_domain):
        from reasons.pg import PgApi
        pg_api.add_node("a", "Alpha premise")
        pg_api.set_network_meta(KEY, "refuse")
        data = api.export_network(pg_conninfo=pg_conninfo(),
                                  domain_id=pg_api.domain_id)
        assert data["meta"][KEY] == "refuse"
        with PgApi(pg_conninfo(), other_pg_domain) as fresh:
            fresh.init_db()
            fresh.import_json(data)
            assert fresh.get_network_meta(KEY) == "refuse"
            # The stricter level wins in both directions.
            fresh.set_network_meta(KEY, LANG_ONLY)
            fresh.import_json(data)
            assert fresh.get_network_meta(KEY) == "refuse"
            weaker = dict(data, meta=dict(data["meta"], **{KEY: LANG_ONLY}))
            fresh.import_json(weaker)
            assert fresh.get_network_meta(KEY) == "refuse"

    def test_key_read_leaves_no_transaction_open(self, pg_api):
        import psycopg
        from reasons.pg import PgApi
        conn = psycopg.connect(pg_conninfo(), autocommit=False)
        try:
            PgApi(conn, pg_api.domain_id).get_network_meta(KEY)
            assert (conn.info.transaction_status
                    == psycopg.pq.TransactionStatus.IDLE)
        finally:
            conn.close()

    def test_level_set_during_a_run_stops_it(self, pg_api, transport):
        from reasons.llm import invoke_model
        from reasons.model_calls import PgStore, using_store
        with using_store(PgStore(pg_conninfo(), pg_api.domain_id)):
            with pytest.raises(TransportReached):
                invoke_model("a prompt", model="claude")
            from reasons.pg import PgApi
            with PgApi(pg_conninfo(), pg_api.domain_id) as other:
                other.set_network_meta(KEY, "refuse")
            del transport[:]
            with pytest.raises(BaseException) as exc_info:
                invoke_model("a prompt", model="claude")
        assert refused_type_name(exc_info) == "ModelCallsRefused"
        assert transport == []

    def test_key_survives_import_into_the_domain(self, pg_api):
        pg_api.set_network_meta(KEY, "refuse")
        pg_api.import_json({"meta": {"project_name": "x"}, "nodes": {
            "b": {"text": "Beta", "justifications": [],
                  "truth_value": "IN"}}})
        assert pg_api.get_network_meta(KEY) == "refuse"


# Third round: the key is read at each model call, so a key set during a
# run by another process or thread stops the rest of the run; the stricter
# level wins where two meet; the key lives where no save of the network,
# by this version or an older one, touches it.

import subprocess as _subprocess  # noqa: E402
import threading as _threading  # noqa: E402

# Captured before any test traps subprocess.run and subprocess.Popen; the
# other process is started through the class itself, not the module name.
_REAL_POPEN = _subprocess.Popen


def level_of(db):
    """The store's model_calls value as this version reports it."""
    return api.model_calls_status(db_path=db)["value"]


def refuse_in_another_process(db, *extra):
    """`reasons model-calls refuse` run by a separate Python process."""
    code = ("import sys; from reasons.cli import main; "
            "sys.argv = ['reasons', '--db', sys.argv[1], 'model-calls', "
            "'refuse'] + sys.argv[2:]; main()")
    proc = _REAL_POPEN([sys.executable, "-c", code, db, *extra],
                       stdout=_subprocess.PIPE, stderr=_subprocess.PIPE,
                       text=True,
                       env={k: v for k, v in os.environ.items() if k != ENV})
    out, err = proc.communicate(timeout=60)
    assert proc.returncode in (0, NOT_IN_MAIN_FILE_EXIT), err


@pytest.fixture(scope="module")
def run_store_file(tmp_path_factory):
    """Several batches for every command: premises with sources, derived
    beliefs on two antecedents across many topics, and defeaters."""
    folder = tmp_path_factory.mktemp("run")
    db = str(folder / "run.db")
    api.init_db(db_path=db)
    with api._with_network(db, write=True) as net:
        for i in range(8):
            src = folder / f"source-{i}.md"
            src.write_text(f"Source {i}: the cache has a known bug.\n")
            net.add_node(id=f"p{i}", text=f"Premise {i} has a known bug",
                         source=str(src))
        for i in range(60):
            net.add_node(id=f"t{i % 25:02d}x-d{i}",
                         text=f"Derived claim {i} about a risk follows",
                         justifications=[Justification(
                             type="SL", antecedents=["p0", "p1"])])
        for i in range(4):
            net.add_node(id=f"x{i}", text=f"Defeater {i}",
                         metadata={"defeats_node": f"t{i:02d}x-d{i}"})
    review = folder / "premise-review.json"
    import json
    review.write_text(json.dumps({"results": [
        {"id": f"p{i}", "accurate": False, "well_scoped": True,
         "error_type": "overstated", "comment": "overstates the source"}
        for i in range(6)]}))
    return db


@pytest.fixture
def run_store(run_store_file, tmp_path):
    db = tmp_path / "run.db"
    shutil.copyfile(run_store_file, db)
    shutil.copyfile(os.path.join(os.path.dirname(run_store_file),
                                 "premise-review.json"),
                    tmp_path / "premise-review.json")
    for name in os.listdir(os.path.dirname(run_store_file)):
        if name.startswith("source-"):
            shutil.copyfile(os.path.join(os.path.dirname(run_store_file), name),
                            tmp_path / name)
    return str(db)


DURING_RUN = {
    "build-wiki": (["build-wiki", "--model", "claude", "-o", "wiki"], 1),
    "build-wiki --parallel 2": (["build-wiki", "--model", "claude", "-o",
                                 "wiki", "--parallel", "2"], 2),
    "propose-update": (["propose-update"], 1),
    "review-justifications": (["review-justifications"], 1),
    "review-justifications --parallel 2": (["review-justifications",
                                            "--parallel", "2"], 2),
    "classify-defeaters": (["classify-defeaters", "--model", "claude"], 1),
    "review-beliefs": (["review-beliefs"], 1),
    "contradictions": (["contradictions"], 1),
    "review-premises": (["review-premises"], 1),
    "repair-premises --parallel 2": (["repair-premises", "--review-file",
                                      "REVIEW", "--parallel", "2"], 2),
}


class TestKeySetDuringARun:
    """S1: after the key is set by another process or thread, no later
    model call of the run reaches the transport, and the run exits 3."""

    def flip_on_first_call(self, transport, flip):
        done = []
        flipped = _threading.Event()

        def hook(_name):
            if not done:
                done.append(True)
                try:
                    flip()
                finally:
                    flipped.set()
            else:
                flipped.wait(10)

        transport.hook = hook

    @pytest.mark.parametrize("route", ["process", "thread"])
    @pytest.mark.parametrize("name", sorted(DURING_RUN))
    def test_rest_of_run_refused(self, name, route, run_store, transport,
                                 cwd):
        argv, width = DURING_RUN[name]
        review = os.path.join(os.path.dirname(run_store),
                              "premise-review.json")
        argv = [review if a == "REVIEW" else a for a in argv]
        if route == "process":
            flip = lambda: refuse_in_another_process(run_store)  # noqa: E731
        else:
            def flip():
                t = _threading.Thread(
                    target=lambda: api.refuse_model_calls(db_path=run_store))
                t.start()
                t.join()
        self.flip_on_first_call(transport, flip)
        out, err, code = run_cli(*argv, db_path=run_store)
        calls = [t for t in transport if t.startswith("subprocess")]
        assert code == REFUSED_EXIT, (code, err[-300:])
        # Only calls that had passed their check before the key was set
        # (one per worker) reach the transport.
        assert 1 <= len(calls) <= width, len(calls)

    def test_embedding_check_sees_a_key_set_by_another_process(self, store):
        from reasons.model_calls import check_embedding_calls, using_store
        with using_store(store):
            check_embedding_calls()
            refuse_in_another_process(store)
            with pytest.raises(BaseException) as exc_info:
                check_embedding_calls()
        assert refused_type_name(exc_info) == "ModelCallsRefused"

    def test_long_lived_caller_sees_the_key_at_its_next_call(self, store,
                                                             transport):
        from reasons.llm import invoke_model
        from reasons.model_calls import using_store
        with using_store(store):
            with pytest.raises(TransportReached):
                invoke_model("a prompt", model="claude")
            refuse_in_another_process(store)
            del transport[:]
            with pytest.raises(BaseException) as exc_info:
                invoke_model("a prompt", model="claude")
        assert refused_type_name(exc_info) == "ModelCallsRefused"
        assert transport == []


def simulate_old_save_spanning(db, action):
    """A writer whose save rewrites network_meta from what it loaded before
    `action` ran, as Storage.save did before this feature."""
    conn = sqlite3.connect(db)
    loaded = conn.execute("SELECT key, value FROM network_meta").fetchall()
    conn.close()
    action()
    conn = sqlite3.connect(db)
    with conn:
        conn.execute("DELETE FROM network_meta")
        conn.executemany(
            "INSERT OR REPLACE INTO network_meta (key, value) VALUES (?, ?)",
            loaded)
    conn.close()


class TestOlderWriter:
    """S5: no save of the network, by this version or an older one, touches
    the key."""

    def test_old_style_save_spanning_refuse_keeps_refusal(self, store, cwd):
        simulate_old_save_spanning(
            store, lambda: run_cli("model-calls", "refuse", db_path=store))
        assert level_of(store) == "refuse"

    def test_old_style_save_spanning_allow_keeps_allowing(self, store, cwd):
        run_cli("model-calls", "refuse", db_path=store)
        simulate_old_save_spanning(
            store, lambda: run_cli("model-calls", "allow", db_path=store))
        assert level_of(store) is None

    @pytest.mark.skipif(not os.environ.get("REASONS_TEST_OLD_CODE"),
                        reason="REASONS_TEST_OLD_CODE names no older tree")
    def test_writer_running_older_code_spanning_refuse(self, store, cwd):
        """REASONS_TEST_OLD_CODE: a source tree of a release without this
        feature (its `reasons` package is imported by the writer)."""
        writer = ("import sys, time\n"
                  "from reasons import api\n"
                  "with api._with_network(sys.argv[1], write=True) as net:\n"
                  "    print('loaded', flush=True)\n"
                  "    sys.stdin.readline()\n"
                  "    net.add_node(id='late', text='A late write')\n")
        env = {k: v for k, v in os.environ.items() if k != ENV}
        env["PYTHONPATH"] = os.environ["REASONS_TEST_OLD_CODE"]
        proc = _REAL_POPEN([sys.executable, "-c", writer, store],
                                 stdin=_subprocess.PIPE,
                                 stdout=_subprocess.PIPE, text=True, env=env)
        try:
            assert proc.stdout.readline().strip() == "loaded"
            out, err, code = run_cli("model-calls", "refuse", db_path=store)
            proc.stdin.write("\n")
            proc.stdin.flush()
            assert proc.wait(30) == 0
        finally:
            if proc.poll() is None:
                proc.kill()
        assert level_of(store) == "refuse"
        assert "late" in api.export_network(db_path=store)["nodes"]


class TestStricterLevel:
    """S4: where two levels meet, the stricter stays."""

    @pytest.mark.parametrize("current,incoming,expected", [
        (None, None, None),
        (None, LANG_ONLY, LANG_ONLY),
        (None, "refuse", "refuse"),
        (None, "Refuse", "refuse"),
        (LANG_ONLY, None, LANG_ONLY),
        (LANG_ONLY, LANG_ONLY, LANG_ONLY),
        (LANG_ONLY, "refuse", "refuse"),
        (LANG_ONLY, "Refuse", "refuse"),
        ("refuse", None, "refuse"),
        ("refuse", LANG_ONLY, "refuse"),
        ("refuse", "refuse", "refuse"),
        ("refuse", "Refuse", "refuse"),
        ("Refuse", None, "Refuse"),
        ("Refuse", LANG_ONLY, "Refuse"),
        ("Refuse", "refuse", "Refuse"),
    ])
    def test_table_of_pairs(self, current, incoming, expected):
        from reasons.model_calls import stricter_level
        assert stricter_level(current, incoming) == expected

    def test_import_json_raises_a_weaker_store(self, store, tmp_path, cwd):
        run_cli("model-calls", "refuse", db_path=store)
        target = tmp_path / "out.json"
        run_cli("export", "-o", str(target), db_path=store)
        weaker = str(tmp_path / "weaker.db")
        run_cli("init", db_path=weaker)
        run_cli("model-calls", "refuse", "--except-embeddings",
                db_path=weaker)
        run_cli("import-json", str(target), db_path=weaker)
        assert level_of(weaker) == "refuse"

    def test_import_json_keeps_a_stricter_store(self, store, tmp_path, cwd):
        run_cli("model-calls", "refuse", "--except-embeddings",
                db_path=store)
        target = tmp_path / "out.json"
        run_cli("export", "-o", str(target), db_path=store)
        stricter = str(tmp_path / "stricter.db")
        run_cli("init", db_path=stricter)
        run_cli("model-calls", "refuse", db_path=stricter)
        run_cli("import-json", str(target), db_path=stricter)
        assert level_of(stricter) == "refuse"


def exported_at(store, tmp_path, *refuse_args):
    run_cli("model-calls", "refuse", *refuse_args, db_path=store)
    target = tmp_path / "export.json"
    run_cli("export", "-o", str(target), db_path=store)
    return str(target)


class TestOtherImportRoutes:
    """S2: merge, import-agent and sync-agent of an export carry its level."""

    ROUTES = {
        "merge": lambda f: ["merge", f, "--strategy", "theirs"],
        "import-agent": lambda f: ["import-agent", "peer", f],
        "sync-agent": lambda f: ["sync-agent", "peer", f],
    }

    @pytest.mark.parametrize("route", sorted(ROUTES))
    def test_sets_level_on_store_without_one(self, route, store, tmp_path,
                                             cwd):
        source = exported_at(store, tmp_path)
        target = str(tmp_path / "target.db")
        run_cli("init", db_path=target)
        out, err, code = run_cli(*self.ROUTES[route](source),
                                 db_path=target)
        assert code == 0, err
        assert level_of(target) == "refuse"

    @pytest.mark.parametrize("route", sorted(ROUTES))
    def test_stricter_level_stays(self, route, store, tmp_path, cwd):
        source = exported_at(store, tmp_path)
        target = str(tmp_path / "target.db")
        run_cli("init", db_path=target)
        run_cli("model-calls", "refuse", "--except-embeddings",
                db_path=target)
        run_cli(*self.ROUTES[route](source), db_path=target)
        assert level_of(target) == "refuse"

    def test_merge_dry_run_writes_nothing(self, store, tmp_path, cwd):
        source = exported_at(store, tmp_path)
        target = str(tmp_path / "target.db")
        run_cli("init", db_path=target)
        run_cli("merge", source, "--dry-run", db_path=target)
        assert level_of(target) is None


class TestImportOrder:
    """S3 and S6: the level is written before any node; a warning exits 4."""

    def test_file_failing_after_the_level_leaves_store_refusing(
            self, store, tmp_path, cwd):
        import json
        source = exported_at(store, tmp_path)
        data = json.loads(open(source).read())
        first = sorted(data["nodes"])[0]
        data["nodes"][first]["sources"] = ["not a source entry"]
        broken = tmp_path / "broken.json"
        broken.write_text(json.dumps(data))
        target = str(tmp_path / "target.db")
        run_cli("init", db_path=target)
        with pytest.raises(Exception):
            api.import_json(str(broken), db_path=target)
        assert level_of(target) == "refuse"

    def test_import_json_warning_exits_4(self, store, tmp_path, cwd):
        source = exported_at(store, tmp_path)
        target = str(tmp_path / "target.db")
        run_cli("init", db_path=target)
        keep = sqlite3.connect(target, isolation_level=None)
        keep.execute("BEGIN")
        keep.execute("SELECT count(*) FROM network_meta").fetchone()
        try:
            out, err, code = run_cli("import-json", source, db_path=target)
        finally:
            keep.execute("COMMIT")
            keep.close()
        assert code == NOT_IN_MAIN_FILE_EXIT, err
        assert "copy" in err


class TestCheckpointWait:
    """S7: the checkpoint waits a little for a reader that is finishing."""

    def test_reader_ending_within_the_wait_needs_no_warning(self, store,
                                                             tmp_path, cwd):
        keep = sqlite3.connect(store, isolation_level=None,
                               check_same_thread=False)
        keep.execute("BEGIN")
        keep.execute("SELECT count(*) FROM nodes").fetchone()
        timer = _threading.Timer(0.3, lambda: keep.execute("COMMIT"))
        timer.start()
        try:
            out, err, code = run_cli("model-calls", "refuse", db_path=store)
        finally:
            timer.join()
            keep.close()
        assert code == 0, err
        copy = tmp_path / "copy.db"
        shutil.copyfile(store, copy)
        assert level_of(str(copy)) == "refuse"


class TestNestedStores:
    """S7: a call on one store inside the record of another reads its own."""

    @pytest.mark.parametrize("outer_refuses", [False, True])
    def test_inner_store_decides(self, outer_refuses, tmp_path, transport):
        from reasons.model_calls import using_store
        stores = {}
        for which in ("allow", "refuse"):
            folder = tmp_path / which
            folder.mkdir()
            stores[which] = build_store(folder / "beliefs.db")
        run_cli("model-calls", "refuse", db_path=stores["refuse"])
        outer = stores["refuse"] if outer_refuses else stores["allow"]
        inner = stores["allow"] if outer_refuses else stores["refuse"]
        with using_store(outer):
            if outer_refuses:
                api.review_beliefs(db_path=inner)
                assert "subprocess.run" in transport
            else:
                with pytest.raises(BaseException) as exc_info:
                    api.review_beliefs(db_path=inner)
                assert refused_type_name(exc_info) == "ModelCallsRefused"
                assert transport == []


class TestMcpTool:
    """S7: the MCP propose_update tool answers a refusal instead of raising.

    The mcp package is not a test dependency: a minimal stand-in for
    mcp.server.fastmcp is put in sys.modules, so the server module imports.
    """

    @pytest.fixture
    def mcp_server(self, monkeypatch):
        class FastMCP:
            def __init__(self, name):
                self.name = name

            def tool(self):
                return lambda fn: fn

            def run(self):
                raise AssertionError("the server is not run in tests")

        fastmcp = types.ModuleType("mcp.server.fastmcp")
        fastmcp.FastMCP = FastMCP
        for name, module in (("mcp", types.ModuleType("mcp")),
                             ("mcp.server", types.ModuleType("mcp.server")),
                             ("mcp.server.fastmcp", fastmcp)):
            monkeypatch.setitem(sys.modules, name, module)
        monkeypatch.delitem(sys.modules, "reasons.mcp_server", raising=False)
        import importlib
        return importlib.import_module("reasons.mcp_server")

    def test_refused_tool_call_answers_with_the_refusal(self, mcp_server,
                                                        store, transport,
                                                        monkeypatch):
        import json
        run_cli("model-calls", "refuse", db_path=store)
        monkeypatch.setattr(mcp_server, "_db", store)
        answer = json.loads(mcp_server.propose_update())
        assert answer.get("model_calls_refused") is True
        assert "refused" in answer["error"]
        assert transport == []


# Fourth round: a store file gone or replaced during a run, and two level
# writes at once.

class TestStoreGoneDuringARun:
    """T1: a store that was a file when its record was made refuses, at a
    later model call, when it is gone or replaced by another file."""

    def run_with(self, argv, run_store, transport, change):
        done = []

        def hook(_name):
            if not done:
                done.append(True)
                change()

        transport.hook = hook
        out, err, code = run_cli(*argv, db_path=run_store)
        return code, [t for t in transport if t.startswith("subprocess")], err

    @pytest.mark.parametrize("argv,width", [
        (["review-beliefs"], 1),
        (["review-justifications", "--parallel", "2"], 2),
    ])
    def test_store_moved_between_batches(self, argv, width, run_store,
                                         transport, cwd, monkeypatch):
        # The first call moves the store. A call whose level read began
        # before the move was complete may still be sent (with two workers,
        # any number of them); one whose read began after it must not be.
        # Each call is therefore marked by where its level read began: the
        # move is complete once the new name exists. A call that no level
        # read preceded counts as begun after the move.
        from reasons.model_calls import _Record
        moved_to = run_store + ".moved"
        first = _threading.Lock()
        mine = _threading.local()
        reads, calls = [], []  # for each: did its read begin after the move?
        real_read = _Record.read

        def read(record):
            mine.read_after_move = os.path.exists(moved_to)
            reads.append(mine.read_after_move)
            return real_read(record)

        def hook(_name):
            calls.append(getattr(mine, "read_after_move", True))
            mine.read_after_move = True  # the next call needs a read of its own
            if first.acquire(blocking=False):
                os.rename(run_store, moved_to)

        monkeypatch.setattr(_Record, "read", read)
        transport.hook = hook
        out, err, code = run_cli(*argv, db_path=run_store)
        assert calls and not any(calls), calls
        if width == 1:
            assert calls == [False]
            assert any(reads)
        if any(reads):  # a read begun after the move refuses the run
            assert code == REFUSED_EXIT, err[-300:]
            assert "no longer" in err

    def test_store_replaced_by_another_file(self, run_store, tmp_path,
                                            transport, cwd):
        other = tmp_path / "other.db"
        shutil.copyfile(run_store, other)  # the same store, without a level

        code, calls, err = self.run_with(
            ["review-beliefs"], run_store, transport,
            lambda: os.replace(other, run_store))
        assert code == REFUSED_EXIT, err[-300:]
        assert len(calls) == 1

    def test_store_replaced_between_the_check_and_the_read(
            self, run_store, tmp_path, transport, cwd, monkeypatch):
        # The first call sets the store's level to refuse. The next call's
        # read finds the store's own file at the path, and the path is then
        # replaced by a copy without a level just before the read opens it.
        # The level the read finds is not the store's: no call is sent.
        from reasons import model_calls
        other = tmp_path / "other.db"
        shutil.copyfile(run_store, other)  # the same store, without a level
        written, armed, swapped = [], [], []

        class Sqlite3:
            """sqlite3 as model_calls sees it; once armed, the next connect
            to the store replaces the file at its path first."""

            def __getattr__(self, name):
                return getattr(sqlite3, name)

            def connect(self, path, *args, **kwargs):
                if armed and path == run_store:
                    armed.clear()
                    os.replace(other, run_store)
                    swapped.append(True)
                return sqlite3.connect(path, *args, **kwargs)

        def refuse_then_arm():
            written.append(model_calls.write_sqlite_key(run_store, "refuse"))
            armed.append(True)

        monkeypatch.setattr(model_calls, "sqlite3", Sqlite3())
        code, calls, err = self.run_with(
            ["review-beliefs"], run_store, transport, refuse_then_arm)
        assert written == [True]  # the level is in the store's main file
        assert swapped == [True]
        assert code == REFUSED_EXIT, err[-300:]
        assert len(calls) == 1
        assert "no longer" in err

    def test_overwritten_in_place_the_file_at_the_path_is_obeyed(
            self, run_store, tmp_path, transport, cwd):
        # A copy written over the store file, in place, cannot be told from
        # the store: its level is the one obeyed.
        refusing = tmp_path / "refusing.db"
        shutil.copyfile(run_store, refusing)
        set_store_key(str(refusing), "refuse")
        code, calls, err = self.run_with(
            ["review-beliefs"], run_store, transport,
            lambda: shutil.copyfile(refusing, run_store))
        assert code == REFUSED_EXIT, err[-300:]
        assert len(calls) == 1

    def test_store_file_no_longer_a_store(self, run_store, transport, cwd):
        def empty_in_place():
            with open(run_store, "wb"):
                pass

        code, calls, err = self.run_with(
            ["review-beliefs"], run_store, transport, empty_in_place)
        assert code == REFUSED_EXIT, err[-300:]
        assert len(calls) == 1

    def test_embedding_check_after_the_store_is_moved(self, store):
        from reasons.model_calls import check_embedding_calls, using_store
        with using_store(store):
            check_embedding_calls()
            os.rename(store, store + ".moved")
            with pytest.raises(BaseException) as exc_info:
                check_embedding_calls()
        assert refused_type_name(exc_info) == "ModelCallsRefused"

    def test_store_not_there_when_the_record_was_made(self, tmp_path,
                                                      transport):
        from reasons.llm import invoke_model
        from reasons.model_calls import using_store
        with using_store(str(tmp_path / "not-yet.db")):
            with pytest.raises(TransportReached):
                invoke_model("a prompt", model="claude")


PAUSED_WRITER = """
import sys
from reasons import model_calls

def update(current):
    print("inside", flush=True)
    sys.stdin.readline()
    return sys.argv[2] or None

in_main_file, new = model_calls.update_sqlite_level(sys.argv[1], update)
print("written", new, flush=True)
"""


class TestTwoLevelWrites:
    """T2: two writes of the level at once, from two processes. One pauses
    inside its transaction, after reading the level; the other is the CLI.
    Both succeed, and the level is the one written last."""

    @pytest.mark.parametrize("first,second", [
        ("refuse", ["allow"]),
        ("", ["refuse"]),
        ("refuse", ["refuse", "--except-embeddings"]),
        (LANG_ONLY, ["refuse"]),
    ])
    def test_second_write_waits_and_lands_last(self, first, second, store,
                                               cwd):
        run_cli("model-calls", "allow", db_path=store)  # the table exists
        env = {k: v for k, v in os.environ.items() if k != ENV}
        writer = _REAL_POPEN(
            [sys.executable, "-c", PAUSED_WRITER, store, first],
            stdin=_subprocess.PIPE, stdout=_subprocess.PIPE,
            stderr=_subprocess.PIPE, text=True, env=env)
        try:
            assert writer.stdout.readline().strip() == "inside"
            code = ("import sys; from reasons.cli import main; "
                    "sys.argv = ['reasons', '--db'] + sys.argv[1:]; main()")
            cli = _REAL_POPEN(
                [sys.executable, "-c", code, store, "model-calls", *second],
                stdout=_subprocess.PIPE, stderr=_subprocess.PIPE, text=True,
                env=env)
            import time
            time.sleep(0.5)  # the CLI is now waiting for the writer, or not
            writer.stdin.write("\n")
            writer.stdin.flush()
            w_out, w_err = writer.communicate(timeout=30)
            c_out, c_err = cli.communicate(timeout=30)
        finally:
            for proc in (writer,):
                if proc.poll() is None:
                    proc.kill()
        assert writer.returncode == 0, w_err[-400:]
        assert cli.returncode == 0, c_err[-400:]
        assert "Traceback" not in c_err
        expected = {"allow": None, "refuse": "refuse"}[second[0]]
        if "--except-embeddings" in second:
            expected = LANG_ONLY
        assert level_of(store) == expected
