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


class TestTheMarkInsideMetadata:
    """An export written before 2026-04-18 carries the retraction mark
    inside the metadata ("_retracted") and no top-level "retracted". It is
    read as a retraction, with the exported time, or the time of the
    import where the export has none."""

    WHEN = "2026-03-01T00:00:00+00:00"

    def legacy(self, tmp_path, name, retracted_at):
        d = {"text": "D", "truth_value": "OUT",
             "justifications": [{"type": "SL", "antecedents": ["p"], "outlist": []}],
             "metadata": {"_retracted": True}}
        if retracted_at:
            d["retracted_at"] = retracted_at
        p = tmp_path / name
        p.write_text(json.dumps({"nodes": {
            "p": {"text": "P", "truth_value": "IN", "justifications": [], "metadata": {}},
            "d": d,
            "e": {"text": "E", "truth_value": "OUT",
                  "justifications": [{"type": "SL", "antecedents": ["d"], "outlist": []}],
                  "metadata": {}}}}))
        return str(p)

    @pytest.mark.parametrize("retracted_at", [WHEN, ""])
    def test_import_reads_the_mark(self, db, tmp_path, retracted_at):
        api.import_json(self.legacy(tmp_path, "old.json", retracted_at), db_path=db)
        assert state(db, "d") == ("OUT", True, True)
        assert state(db, "e") == ("OUT", False, False)
        if retracted_at:
            assert load(db).nodes["d"].retracted_at == retracted_at

    @pytest.mark.parametrize("retracted_at", [WHEN, ""])
    def test_merge_reads_the_mark_of_a_node_only_in_theirs(self, db, tmp_path, retracted_at):
        api.add_node("p", "P", db_path=db)
        api.merge_networks(self.legacy(tmp_path, "old.json", retracted_at),
                           strategy="theirs", db_path=db)
        assert state(db, "d") == ("OUT", True, True)
        assert state(db, "e") == ("OUT", False, False)
        if retracted_at:
            assert load(db).nodes["d"].retracted_at == retracted_at

    def test_merge_reads_the_mark_of_a_conflict_taken_from_theirs(self, db, tmp_path):
        api.add_node("p", "P", db_path=db)
        api.add_node("d", "D before", sl="p", db_path=db)
        api.add_node("e", "E", sl="d", db_path=db)
        api.merge_networks(self.legacy(tmp_path, "old.json", ""), strategy="theirs", db_path=db)
        assert state(db, "d") == ("OUT", True, True)
        assert state(db, "e") == ("OUT", False, False)

    def held_in(self, tmp_path, name):
        """d exported IN on (p) with the mark inside its metadata, e on (d):
        a version before April kept the mark on a node it held IN (as
        convert_to_premise did)."""
        p = tmp_path / name
        p.write_text(json.dumps({"nodes": {
            "p": {"text": "P", "truth_value": "IN", "justifications": [], "metadata": {}},
            "d": {"text": "D", "truth_value": "IN",
                  "justifications": [{"type": "SL", "antecedents": ["p"], "outlist": []}],
                  "metadata": {"_retracted": True}, "retracted_at": ""},
            "e": {"text": "E", "truth_value": "IN",
                  "justifications": [{"type": "SL", "antecedents": ["d"], "outlist": []}],
                  "metadata": {}}}}))
        return str(p)

    def test_import_reads_a_mark_on_a_node_exported_in_as_storage_does(self, db, tmp_path):
        api.import_json(self.held_in(tmp_path, "old.json"), db_path=db)
        assert [state(db, n) for n in "de"] == [("IN", False, False)] * 2

    def test_merge_reads_a_mark_on_a_node_exported_in_as_storage_does(self, db, tmp_path):
        api.add_node("p", "P", db_path=db)
        api.merge_networks(self.held_in(tmp_path, "old.json"), strategy="theirs", db_path=db)
        assert [state(db, n) for n in "de"] == [("IN", False, False)] * 2

    def test_sync_agent_reads_a_mark_on_a_claim_exported_in_as_storage_does(self, db, tmp_path):
        nodes = json.loads(open(self.held_in(tmp_path, "old.json")).read())["nodes"]
        api.sync_agent("ag", agent_file(tmp_path, "a.json", nodes), db_path=db)
        assert [state(db, f"ag:{n}") for n in "de"] == [("IN", False, False)] * 2

    def test_network_add_node_honours_a_supplied_mark(self):
        from reasons import Justification
        from reasons.network import Network
        net = Network()
        net.add_node("p", "P")
        node = net.add_node("d", "D", [Justification("SL", ["p"])],
                            metadata={"_retracted": True})
        assert (node.truth_value, bool(node.retracted_at)) == ("OUT", True)
        premise = net.add_node("q", "Q", metadata={"_retracted": True},
                               retracted_at=self.WHEN)
        assert (premise.truth_value, premise.retracted_at) == ("OUT", self.WHEN)


def export_file(db, tmp_path, name, edit=None):
    data = api.export_network(db_path=db)
    if edit:
        edit(data["nodes"])
    p = tmp_path / name
    p.write_text(json.dumps(data))
    return str(p)


class TestMergeReadsTheMark:
    """merge reads a retraction from their export as import does: the mark
    and the time together, and only where the export records one."""

    def test_node_only_in_theirs_keeps_its_retraction_and_time(self, db, tmp_path):
        theirs = str(tmp_path / "theirs.db")
        api.init_db(db_path=theirs)
        api.add_node("a", "A", db_path=theirs)
        api.add_node("d", "D", sl="a", db_path=theirs)
        api.retract_node("d", db_path=theirs)
        when = load(theirs).nodes["d"].retracted_at
        api.add_node("a", "A", db_path=db)
        api.merge_networks(export_file(theirs, tmp_path, "t.json"), strategy="theirs", db_path=db)
        assert state(db, "d") == ("OUT", True, True)
        assert load(db).nodes["d"].retracted_at == when

    def test_node_only_in_theirs_out_by_its_justifications_is_not_retracted(self, db, tmp_path):
        """Theirs holds d: (a) OUT because their a is retracted; ours keeps
        a IN (strategy ours), so d is IN here, not retracted to match."""
        theirs = str(tmp_path / "theirs.db")
        api.init_db(db_path=theirs)
        api.add_node("a", "A", db_path=theirs)
        api.add_node("d", "D", sl="a", db_path=theirs)
        api.retract_node("a", db_path=theirs)
        api.add_node("a", "A", db_path=db)
        api.merge_networks(export_file(theirs, tmp_path, "t.json"), strategy="ours", db_path=db)
        assert state(db, "a") == ("IN", False, False)
        assert state(db, "d") == ("IN", False, False)

    def test_conflict_taken_from_theirs_takes_their_retraction(self, db, tmp_path):
        """d differs in text; theirs has d retracted. With strategy theirs
        d is retracted with their time, and e: (d) follows."""
        api.add_node("a", "A", db_path=db)
        api.add_node("d", "D", sl="a", db_path=db)
        api.add_node("e", "E", sl="d", db_path=db)

        def edit(nodes):
            nodes["d"].update(text="D edited", truth_value="OUT", retracted=True,
                              retracted_at="2030-01-01T00:00:00+00:00")
            nodes["e"]["truth_value"] = "OUT"
        api.merge_networks(export_file(db, tmp_path, "t.json", edit), strategy="theirs",
                           db_path=db)
        assert state(db, "d") == ("OUT", True, True)
        assert load(db).nodes["d"].retracted_at == "2030-01-01T00:00:00+00:00"
        assert state(db, "e") == ("OUT", False, False)
        imported = reimport(db, tmp_path)
        assert [state(imported, n) for n in "ade"] == [state(db, n) for n in "ade"]

    def test_conflict_taken_from_theirs_ends_our_retraction(self, db, tmp_path):
        api.add_node("a", "A", db_path=db)
        api.add_node("d", "D", sl="a", db_path=db)
        exported = export_file(db, tmp_path, "t.json",
                               lambda nodes: nodes["d"].update(text="D edited"))
        api.retract_node("d", db_path=db)
        assert state(db, "d") == ("OUT", True, True)
        api.merge_networks(exported, strategy="theirs", db_path=db)
        assert state(db, "d") == ("IN", False, False)

    def test_conflict_kept_from_ours_keeps_our_retraction(self, db, tmp_path):
        api.add_node("a", "A", db_path=db)
        api.add_node("d", "D", sl="a", db_path=db)
        exported = export_file(db, tmp_path, "t.json",
                               lambda nodes: nodes["d"].update(text="D edited"))
        api.retract_node("d", db_path=db)
        api.merge_networks(exported, strategy="ours", db_path=db)
        assert state(db, "d") == ("OUT", True, True)
