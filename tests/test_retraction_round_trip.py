"""A retraction survives export and import.

Every command that sets the retraction mark sets the retraction time
with it, and clears both together; the export records the mark, and the
import reads a retraction from it (from the time in an export that has
no mark), so a node marked retracted comes back retracted and OUT.
"""

import json

import pytest

from reasons import api
from reasons.storage import Storage


@pytest.fixture
def db(tmp_path):
    path = str(tmp_path / "reasons.db")
    api.init_db(db_path=path)
    return path


def load(db):
    api.clear_network_cache(db)
    store = Storage(db)
    net = store.load()
    store.close()
    return net


def state(db, nid):
    node = load(db).nodes[nid]
    return node.truth_value, bool(node.metadata.get("_retracted")), bool(node.retracted_at)


def reimport(db, tmp_path, name="rt"):
    exported = tmp_path / f"{name}.json"
    exported.write_text(json.dumps(api.export_network(db_path=db)))
    new_db = str(tmp_path / f"{name}.db")
    api.init_db(db_path=new_db)
    api.import_json(str(exported), db_path=new_db)
    return new_db


def agent_file(tmp_path, name, nodes):
    p = tmp_path / name
    p.write_text(json.dumps({"nodes": nodes}))
    return str(p)


C1 = {"text": "C1", "truth_value": "IN", "justifications": []}
C6_OUT = {"text": "C6", "truth_value": "OUT",
          "justifications": [{"type": "SL", "antecedents": ["c1"], "outlist": []}]}


class TestSyncAgentRoundTrip:

    def test_claim_exported_out_with_a_justification_stays_out(self, db, tmp_path):
        api.sync_agent("ag", agent_file(tmp_path, "a.json", {"c1": C1, "c6": C6_OUT}),
                       db_path=db)
        assert state(db, "ag:c6")[0] == "OUT"
        imported = reimport(db, tmp_path)
        assert state(imported, "ag:c6")[0] == "OUT"
        assert state(imported, "ag:c6") == state(db, "ag:c6") == ("OUT", True, True)

    def test_claim_removed_while_out_stays_out_after_its_kill_switch_ends(
            self, db, tmp_path):
        c0 = {"text": "C0", "truth_value": "IN", "justifications": []}
        api.sync_agent("ag", agent_file(tmp_path, "a.json", {"c0": c0, "c1": C1}), db_path=db)
        api.retract_node("ag:active", db_path=db)
        api.sync_agent("ag", agent_file(tmp_path, "b.json", {"c1": C1}), db_path=db)
        api.retract_node("ag:inactive", db_path=db)
        assert state(db, "ag:c0")[0] == "OUT"
        imported = reimport(db, tmp_path)
        assert state(imported, "ag:c0")[0] == "OUT"
        assert state(imported, "ag:c0") == state(db, "ag:c0") == ("OUT", True, True)


class TestWritersSetTheTime:

    def test_import_agent_of_a_claim_out_with_a_justification(self, db, tmp_path):
        api.import_agent("ag", agent_file(tmp_path, "a.json", {"c1": C1, "c6": C6_OUT}),
                         db_path=db)
        assert state(db, "ag:c6") == ("OUT", True, True)

    def test_sync_of_an_existing_claim_going_out(self, db, tmp_path):
        c6_in = dict(C6_OUT, truth_value="IN")
        api.sync_agent("ag", agent_file(tmp_path, "a.json", {"c1": C1, "c6": c6_in}), db_path=db)
        assert state(db, "ag:c6") == ("IN", False, False)
        api.sync_agent("ag", agent_file(tmp_path, "b.json", {"c1": C1, "c6": C6_OUT}),
                       db_path=db)
        assert state(db, "ag:c6") == ("OUT", True, True)

    def test_sync_of_a_claim_coming_back_clears_mark_and_time(self, db, tmp_path):
        api.sync_agent("ag", agent_file(tmp_path, "a.json", {"c1": C1, "c6": C6_OUT}),
                       db_path=db)
        c6_in = dict(C6_OUT, truth_value="IN")
        api.sync_agent("ag", agent_file(tmp_path, "b.json", {"c1": C1, "c6": c6_in}), db_path=db)
        assert state(db, "ag:c6") == ("IN", False, False)

    def test_sync_of_an_out_premise_already_out(self, db, tmp_path):
        api.sync_agent("ag", agent_file(tmp_path, "a.json", {"c1": C1}), db_path=db)
        api.retract_node("ag:active", db_path=db)
        assert state(db, "ag:c1")[0] == "OUT"
        out = dict(C1, truth_value="OUT")
        api.sync_agent("ag", agent_file(tmp_path, "b.json", {"c1": out}), db_path=db)
        assert state(db, "ag:c1") == ("OUT", True, True)

    def test_migrate_retract_to_defeaters_clears_mark_and_time(self, db):
        api.add_node("a", "A", db_path=db)
        api.add_node("d", "D", sl="a", db_path=db)
        api.retract_node("d", reason="no longer holds", db_path=db)
        result = api.migrate_retract_to_defeaters(dry_run=False, db_path=db)
        assert result["migrated"]
        _, mark, time = state(db, "d")
        assert mark == time


class TestImportReadsTheMark:

    def test_mark_without_time_written_by_an_earlier_version(self, db, tmp_path):
        api.add_node("a", "A", db_path=db)
        api.add_node("d", "D", sl="a", db_path=db)
        store = Storage(db)
        net = store.load()
        net.nodes["d"].metadata["_retracted"] = True
        net.nodes["d"].truth_value = "OUT"
        store.save(net)
        store.close()
        imported = reimport(db, tmp_path)
        assert state(imported, "d") == ("OUT", True, True)

    def test_export_records_the_mark(self, db):
        api.add_node("a", "A", db_path=db)
        api.add_node("d", "D", sl="a", db_path=db)
        api.retract_node("d", db_path=db)
        nodes = api.export_network(db_path=db)["nodes"]
        assert nodes["d"]["retracted"] is True
        assert nodes["a"]["retracted"] is False

    def test_export_without_the_mark_reads_the_time(self, db, tmp_path):
        api.add_node("a", "A", db_path=db)
        api.add_node("d", "D", sl="a", db_path=db)
        api.retract_node("d", db_path=db)
        data = api.export_network(db_path=db)
        for nd in data["nodes"].values():
            nd.pop("retracted", None)
        p = tmp_path / "old.json"
        p.write_text(json.dumps(data))
        new_db = str(tmp_path / "old.db")
        api.init_db(db_path=new_db)
        api.import_json(str(p), db_path=new_db)
        assert state(new_db, "d") == ("OUT", True, True)

    def test_sync_status_of_a_file_without_the_mark_is_in_sync(self, db, tmp_path):
        api.add_node("a", "A", db_path=db)
        api.retract_node("a", db_path=db)
        data = api.export_network(db_path=db)
        for nd in data["nodes"].values():
            nd.pop("retracted", None)
        p = tmp_path / "network.json"
        p.write_text(json.dumps(data))
        assert api.sync_status(str(p), db_path=db)["in_sync"] is True
