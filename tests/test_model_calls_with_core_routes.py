"""The model-calls level on the routes the core fixes rewrote.

The level travels in an export's metadata and is raised by import-json,
merge, import-agent and sync-agent before any node is written. The core
fixes rewrote how merge settles the nodes it takes from theirs and how an
import reads a retraction (the export's "retracted" field). These tests
hold the two together: the level is in the store before the network is
opened on each route, a failure in the rewritten steps leaves the level
set, the level and the retraction field both survive export then import or
merge, and the commands the core fixes changed call no model, so neither
switch refuses them; check-links keeps its own exit 3 for unstamped links.
"""

import json
import os
import sqlite3
import sys
import uuid
from io import StringIO
from unittest.mock import patch

import pytest

from reasons import api, model_calls
from reasons.cli import main

REFUSAL_MESSAGE = "model calls are refused"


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
    return stdout.getvalue(), stderr.getvalue(), code


@pytest.fixture(autouse=True)
def no_switch_in_env(monkeypatch):
    monkeypatch.delenv(model_calls.NO_MODEL_ENV, raising=False)
    monkeypatch.delenv("REASONS_PG_CONNINFO", raising=False)


def level(db):
    return model_calls.read_store_key(db)


def retraction(db):
    """(value, mark, time present) of every node, read from an export."""
    data = api.export_network(db_path=db)
    return {nid: (nd["truth_value"], nd["retracted"], bool(nd.get("retracted_at")))
            for nid, nd in sorted(data["nodes"].items())}


def source_store(tmp_path, level_value="refuse"):
    """A store with a level, a retracted premise, a retracted derived node
    and a derived node OUT only because what it rests on is OUT."""
    db = str(tmp_path / "source.db")
    api.init_db(db_path=db)
    api.add_node("p", "p as written", db_path=db)
    api.add_node("q", "q as written", db_path=db)
    api.add_node("d", "d rests on q", sl="q", db_path=db)
    api.add_node("e", "e rests on p", sl="p", db_path=db)
    api.retract_node("p", db_path=db)
    api.retract_node("d", db_path=db)
    api.refuse_model_calls(db_path=db,
                           except_embeddings=level_value != "refuse")
    assert level(db) == level_value
    return db


def export_of(db, path):
    data = api.export_network(db_path=db)
    path.write_text(json.dumps(data))
    return str(path), data


def fresh(tmp_path, name="target.db"):
    db = str(tmp_path / name)
    api.init_db(db_path=db)
    return db


ROUTES = {
    "import-json": lambda f, db: api.import_json(f, db_path=db),
    "merge": lambda f, db: api.merge_networks(f, strategy="theirs", db_path=db),
    "import-agent": lambda f, db: api.import_agent("peer", f, db_path=db),
    "sync-agent": lambda f, db: api.sync_agent("peer", f, db_path=db),
}


class TestLevelBeforeTheNetwork:

    @pytest.mark.parametrize("route", sorted(ROUTES))
    def test_level_is_in_the_store_when_the_network_opens(self, route, tmp_path):
        source, _ = export_of(source_store(tmp_path), tmp_path / "export.json")
        target = fresh(tmp_path)
        seen = []
        real = api._with_network

        def recording(db_path, *args, **kwargs):
            seen.append(level(db_path))
            return real(db_path, *args, **kwargs)

        with patch.object(api, "_with_network", recording):
            ROUTES[route](source, target)
        assert seen and seen[0] == "refuse"
        assert level(target) == "refuse"

    def test_merge_failing_while_settling_leaves_the_level(self, tmp_path):
        source, _ = export_of(source_store(tmp_path), tmp_path / "export.json")
        target = fresh(tmp_path)

        def fail(net, taken):
            raise RuntimeError("settling failed")

        with patch.object(api, "_settle_taken", fail):
            with pytest.raises(RuntimeError, match="settling failed"):
                api.merge_networks(source, strategy="theirs", db_path=target)
        assert level(target) == "refuse"
        assert api.export_network(db_path=target)["nodes"] == {}

    def test_import_failing_while_restoring_a_retraction_leaves_the_level(
            self, tmp_path):
        source, _ = export_of(source_store(tmp_path), tmp_path / "export.json")
        target = fresh(tmp_path)

        def fail(net, nid, ndata):
            raise RuntimeError("restore failed")

        with patch.object(api, "_restore_retraction", fail):
            with pytest.raises(RuntimeError, match="restore failed"):
                api.import_json(source, db_path=target)
        assert level(target) == "refuse"
        assert api.export_network(db_path=target)["nodes"] == {}


class TestLevelAndRetractionTravelTogether:

    @pytest.mark.parametrize("level_value", ["refuse", "refuse-language-models"])
    def test_export_then_import_keeps_both(self, level_value, tmp_path):
        db = source_store(tmp_path, level_value)
        source, data = export_of(db, tmp_path / "export.json")
        assert data["meta"][model_calls.STORE_KEY] == level_value
        assert {nid for nid, nd in data["nodes"].items() if nd["retracted"]} == {"d", "p"}

        target = fresh(tmp_path)
        api.import_json(source, db_path=target)
        assert level(target) == level_value
        assert retraction(target) == retraction(db)

        _, again = export_of(target, tmp_path / "again.json")
        assert again["meta"][model_calls.STORE_KEY] == level_value
        assert {nid: nd["retracted"] for nid, nd in again["nodes"].items()} == \
            {nid: nd["retracted"] for nid, nd in data["nodes"].items()}

    def test_merge_from_theirs_keeps_both(self, tmp_path):
        db = source_store(tmp_path)
        source, _ = export_of(db, tmp_path / "export.json")
        # Ours holds the same nodes, none retracted, and no level.
        target = fresh(tmp_path)
        api.add_node("p", "p as written", db_path=target)
        api.add_node("q", "q as written", db_path=target)
        api.add_node("d", "d rests on q", sl="q", db_path=target)
        api.add_node("e", "e rests on p", sl="p", db_path=target)

        api.merge_networks(source, strategy="theirs", db_path=target)
        assert level(target) == "refuse"
        assert retraction(target) == retraction(db)
        assert api.propagate(db_path=target)["changed"] == []

    def test_a_stricter_own_level_stays_through_a_merge(self, tmp_path):
        db = source_store(tmp_path, "refuse-language-models")
        source, _ = export_of(db, tmp_path / "export.json")
        target = fresh(tmp_path)
        api.refuse_model_calls(db_path=target)
        api.merge_networks(source, strategy="theirs", db_path=target)
        assert level(target) == "refuse"
        assert retraction(target) == retraction(db)


def erase_fingerprints(db):
    conn = sqlite3.connect(db)
    with conn:
        conn.execute("UPDATE justifications SET link_hashes_json = '{}'")
    conn.close()
    api.clear_network_cache(db)


class TestCoreCommandsCallNoModel:
    """Under both switches the commands the core fixes changed still run."""

    @pytest.fixture
    def refusing(self, tmp_path, monkeypatch):
        db = source_store(tmp_path)
        monkeypatch.setenv(model_calls.NO_MODEL_ENV, "1")
        return db

    def test_check_links_exit_3_is_its_own(self, refusing):
        erase_fingerprints(refusing)
        out, err, code = run_cli("check-links", db_path=refusing)
        assert code == 3
        assert "UNSTAMPED" in out
        assert REFUSAL_MESSAGE not in err

    def test_check_links_exit_1_and_0(self, refusing):
        out, err, code = run_cli("check-links", db_path=refusing)
        assert code == 0, err
        conn = sqlite3.connect(refusing)
        with conn:
            conn.execute("UPDATE nodes SET text = 'q rewritten' WHERE id = 'q'")
        conn.close()
        api.clear_network_cache(refusing)
        out, err, code = run_cli("check-links", db_path=refusing)
        assert code == 1
        assert REFUSAL_MESSAGE not in err

    def test_challenge_export_and_imports_run(self, refusing, tmp_path):
        out, err, code = run_cli("challenge", "q", "q is doubted", db_path=refusing)
        assert code == 0, err
        target = str(tmp_path / "out.json")
        out, err, code = run_cli("export", "-o", target, db_path=refusing)
        assert code == 0, err
        for args, name in ((["import-json", target], "a.db"),
                           (["merge", target, "--strategy", "theirs"], "b.db"),
                           (["import-agent", "peer", target], "c.db"),
                           (["sync-agent", "peer", target], "d.db")):
            db = fresh(tmp_path, name)
            out, err, code = run_cli(*args, db_path=db)
            assert code == 0, (args, err)
            assert REFUSAL_MESSAGE not in err
            assert level(db) == "refuse"


@pytest.mark.pg
class TestPostgresCarriesBoth:

    def test_export_then_import_keeps_level_and_retraction(self, pg_api):
        from reasons.pg import PgApi

        pg_api.add_node("p", "p as written")
        pg_api.add_node("q", "q as written")
        pg_api.add_node("d", "d rests on q", sl="q")
        pg_api.retract_node("p")
        pg_api.retract_node("d")
        api.refuse_model_calls(pg_conninfo=os.environ["DATABASE_URL"],
                               domain_id=pg_api.domain_id)
        data = pg_api.export_network()
        assert data["meta"][model_calls.STORE_KEY] == "refuse"
        assert {nid for nid, nd in data["nodes"].items() if nd["retracted"]} == {"d", "p"}

        back = PgApi(pg_api.conn, str(uuid.uuid4()))
        back.init_db()
        try:
            back.import_json(data)
            again = back.export_network()
            assert again["meta"][model_calls.STORE_KEY] == "refuse"
            assert {nid: (nd["truth_value"], nd["retracted"])
                    for nid, nd in again["nodes"].items()} == \
                {nid: (nd["truth_value"], nd["retracted"])
                 for nid, nd in data["nodes"].items()}
        finally:
            pg_api.conn.rollback()
            with pg_api.conn.cursor() as cur:
                for table in ("rms_propagation_log", "rms_justifications",
                              "rms_nogoods", "rms_network_meta", "rms_nodes"):
                    cur.execute(f"DELETE FROM {table} WHERE domain_id = %s",
                                (back.domain_id,))
            pg_api.conn.commit()
