"""Tests for JSON round-trip: export → import-json preserves full state."""

import json
from pathlib import Path

import pytest

from reasons import Justification
from reasons.network import Network
from reasons import api


class TestImportJson:

    def test_round_trip_premises(self, tmp_path):
        db1 = str(tmp_path / "src.db")
        db2 = str(tmp_path / "dst.db")
        json_file = str(tmp_path / "export.json")

        api.init_db(db_path=db1)
        api.add_node("a", "Premise A", source="repo/a.md", db_path=db1)
        api.add_node("b", "Premise B", db_path=db1)

        # Export
        data = api.export_network(db_path=db1)
        Path(json_file).write_text(json.dumps(data))

        # Import into fresh DB
        api.init_db(db_path=db2)
        result = api.import_json(json_file, db_path=db2)
        assert result["nodes_imported"] == 2

        # Verify
        status = api.get_status(db_path=db2)
        assert status["total"] == 2
        assert status["in_count"] == 2
        node_a = api.show_node("a", db_path=db2)
        assert node_a["source"] == "repo/a.md"

    def test_round_trip_justifications(self, tmp_path):
        db1 = str(tmp_path / "src.db")
        db2 = str(tmp_path / "dst.db")
        json_file = str(tmp_path / "export.json")

        api.init_db(db_path=db1)
        api.add_node("a", "Premise A", db_path=db1)
        api.add_node("b", "Derived B", sl="a", label="test", db_path=db1)

        data = api.export_network(db_path=db1)
        Path(json_file).write_text(json.dumps(data))

        api.init_db(db_path=db2)
        api.import_json(json_file, db_path=db2)

        node_b = api.show_node("b", db_path=db2)
        assert node_b["truth_value"] == "IN"
        assert len(node_b["justifications"]) == 1
        assert node_b["justifications"][0]["antecedents"] == ["a"]
        assert node_b["justifications"][0]["label"] == "test"

    def test_round_trip_outlist(self, tmp_path):
        db1 = str(tmp_path / "src.db")
        db2 = str(tmp_path / "dst.db")
        json_file = str(tmp_path / "export.json")

        api.init_db(db_path=db1)
        api.add_node("y", "Counter Y", db_path=db1)
        api.retract_node("y", db_path=db1)
        api.add_node("x", "Default X", unless="y", db_path=db1)

        data = api.export_network(db_path=db1)
        Path(json_file).write_text(json.dumps(data))

        api.init_db(db_path=db2)
        api.import_json(json_file, db_path=db2)

        node_x = api.show_node("x", db_path=db2)
        assert node_x["truth_value"] == "IN"
        assert node_x["justifications"][0]["outlist"] == ["y"]

        # Outlist propagation works after import
        api.assert_node("y", db_path=db2)
        node_x = api.show_node("x", db_path=db2)
        assert node_x["truth_value"] == "OUT"

    def test_round_trip_retracted_state(self, tmp_path):
        db1 = str(tmp_path / "src.db")
        db2 = str(tmp_path / "dst.db")
        json_file = str(tmp_path / "export.json")

        api.init_db(db_path=db1)
        api.add_node("a", "Premise A", db_path=db1)
        api.add_node("b", "Derived B", sl="a", db_path=db1)
        api.retract_node("a", db_path=db1)

        data = api.export_network(db_path=db1)
        Path(json_file).write_text(json.dumps(data))

        api.init_db(db_path=db2)
        api.import_json(json_file, db_path=db2)

        assert api.show_node("a", db_path=db2)["truth_value"] == "OUT"
        assert api.show_node("b", db_path=db2)["truth_value"] == "OUT"

        # Restoration works
        api.assert_node("a", db_path=db2)
        assert api.show_node("b", db_path=db2)["truth_value"] == "IN"

    def test_round_trip_nogoods(self, tmp_path):
        db1 = str(tmp_path / "src.db")
        db2 = str(tmp_path / "dst.db")
        json_file = str(tmp_path / "export.json")

        api.init_db(db_path=db1)
        api.add_node("a", "Premise A", db_path=db1)
        api.add_node("b", "Premise B", db_path=db1)
        api.add_nogood(["a", "b"], db_path=db1)

        data = api.export_network(db_path=db1)
        Path(json_file).write_text(json.dumps(data))

        api.init_db(db_path=db2)
        result = api.import_json(json_file, db_path=db2)
        assert result["nogoods_imported"] == 1

    def test_round_trip_metadata(self, tmp_path):
        db1 = str(tmp_path / "src.db")
        db2 = str(tmp_path / "dst.db")
        json_file = str(tmp_path / "export.json")

        api.init_db(db_path=db1)
        api.add_node("a", "Premise A", source="repo/a.md", db_path=db1)
        api.challenge("a", "reason", db_path=db1)
        api.defend("a", "challenge-a", "defense", db_path=db1)

        data = api.export_network(db_path=db1)
        Path(json_file).write_text(json.dumps(data))

        api.init_db(db_path=db2)
        api.import_json(json_file, db_path=db2)

        node_a = api.show_node("a", db_path=db2)
        assert "challenges" in node_a["metadata"]
        assert node_a["truth_value"] == "IN"

    def test_round_trip_full_network(self, tmp_path):
        """Export the real physics-pi-meta registry and reimport."""
        beliefs_path = Path.home() / "git" / "physics-pi-meta" / "beliefs.md"
        if not beliefs_path.exists():
            pytest.skip("physics-pi-meta not found")

        db1 = str(tmp_path / "src.db")
        db2 = str(tmp_path / "dst.db")
        json_file = str(tmp_path / "export.json")

        # Build from beliefs.md
        api.init_db(db_path=db1)
        api.import_beliefs(str(beliefs_path), db_path=db1)
        status1 = api.get_status(db_path=db1)

        # Export
        data = api.export_network(db_path=db1)
        Path(json_file).write_text(json.dumps(data))

        # Import into fresh DB
        api.init_db(db_path=db2)
        api.import_json(json_file, db_path=db2)
        status2 = api.get_status(db_path=db2)

        # Same node count and IN count
        assert status2["total"] == status1["total"]
        assert status2["in_count"] == status1["in_count"]

    def test_missing_file_raises(self, tmp_path):
        db = str(tmp_path / "test.db")
        api.init_db(db_path=db)
        with pytest.raises(FileNotFoundError):
            api.import_json("/nonexistent.json", db_path=db)

    def test_skip_duplicates(self, tmp_path):
        db = str(tmp_path / "test.db")
        json_file = str(tmp_path / "export.json")

        api.init_db(db_path=db)
        api.add_node("a", "Premise A", db_path=db)

        data = api.export_network(db_path=db)
        Path(json_file).write_text(json.dumps(data))

        # Import again — should skip existing
        result = api.import_json(json_file, db_path=db)
        assert result["nodes_imported"] == 0


class TestImportOwnOutlist:

    def test_store_with_a_node_in_its_own_outlist_round_trips(self, tmp_path):
        """A store may hold a node in its own outlist (written by an older
        version, which accepted it). Its export must import, not raise."""
        from reasons.storage import Storage
        src = str(tmp_path / "src.db")
        dst = str(tmp_path / "dst.db")
        net = Network()
        net.add_node("p", "P")
        net.add_node("a", "A")
        net.nodes["a"].justifications.append(
            Justification(type="SL", antecedents=["p"], outlist=["a"]))
        net._rebuild_dependents()
        store = Storage(src)
        store.save(net)
        store.close()
        json_file = tmp_path / "export.json"
        json_file.write_text(json.dumps(api.export_network(db_path=src)))
        result = api.import_json(str(json_file), db_path=dst)
        assert result["nodes_imported"] == 2
        assert api.show_node("a", db_path=dst)["justifications"]


class TestImportKeepsALabellingOfACycle:
    """An export whose values are a consistent and founded labelling of a
    cycle comes back with the same values, though import adds a cycle's
    nodes before what they rest on."""

    def _round_trip(self, net, tmp_path):
        from reasons.storage import Storage
        src = str(tmp_path / "src.db")
        dst = str(tmp_path / "dst.db")
        store = Storage(src)
        store.save(net)
        store.close()
        json_file = tmp_path / "export.json"
        json_file.write_text(json.dumps(api.export_network(db_path=src)))
        api.import_json(str(json_file), db_path=dst)
        store = Storage(dst)
        back = store.load()
        store.close()
        return {n: x.truth_value for n, x in back.nodes.items()}

    def test_cycle_that_lost_its_ground_is_out_and_stays_out(self, tmp_path):
        """a: (p) or (b); b: (a); p retracted: nothing outside the cycle
        holds a or b, and a cycle does not hold itself IN, so both are OUT,
        in the store and after the round trip."""
        net = Network()
        net.add_node("p", "P")
        net.add_node("a", "A", justifications=[Justification(type="SL", antecedents=["p"])])
        net.add_node("b", "B", justifications=[Justification(type="SL", antecedents=["a"])])
        net.add_justification("a", Justification(type="SL", antecedents=["b"]))
        net.retract("p")
        assert {n: x.truth_value for n, x in net.nodes.items()} == \
            {"p": "OUT", "a": "OUT", "b": "OUT"}
        assert self._round_trip(net, tmp_path) == {"p": "OUT", "a": "OUT", "b": "OUT"}

    def test_cycle_held_in_by_itself_in_an_older_store_is_repaired(self, tmp_path):
        """The same network as written by a version that let a and b hold
        each other IN: the export records them IN, and import labels them
        from the definition, OUT."""
        net = Network()
        net.add_node("p", "P")
        net.add_node("a", "A", justifications=[Justification(type="SL", antecedents=["p"])])
        net.add_node("b", "B", justifications=[Justification(type="SL", antecedents=["a"])])
        net.add_justification("a", Justification(type="SL", antecedents=["b"]))
        net.retract("p")
        net.nodes["a"].truth_value = net.nodes["b"].truth_value = "IN"
        assert self._round_trip(net, tmp_path) == {"p": "OUT", "a": "OUT", "b": "OUT"}

    def test_even_cycle_through_outlists_keeps_its_choice(self, tmp_path):
        """x: (unless y); y: (unless x); the export holds y IN, x OUT."""
        net = Network()
        net.add_node("y", "Y", justifications=[Justification(type="SL", outlist=["x"])])
        net.add_node("x", "X", justifications=[Justification(type="SL", outlist=["y"])])
        assert (net.nodes["x"].truth_value, net.nodes["y"].truth_value) == ("OUT", "IN")
        assert self._round_trip(net, tmp_path) == {"x": "OUT", "y": "IN"}


class TestImportKeepsARetraction:

    def test_retracted_node_on_a_cycle_stays_retracted(self, tmp_path):
        """a: (b); b: (a) or (p); retract a. Import adds a before b (a cycle),
        when a is OUT as exported and so not retracted; b then brings it IN
        unless import retracts it again from its exported retracted_at."""
        from reasons.storage import Storage
        net = Network()
        net.add_node("p", "P")
        net.add_node("a", "A", justifications=[Justification(type="SL", antecedents=["b"])])
        net.add_node("b", "B", justifications=[
            Justification(type="SL", antecedents=["a"]),
            Justification(type="SL", antecedents=["p"]),
        ])
        net.retract("a")
        assert (net.nodes["a"].truth_value, net.nodes["b"].truth_value) == ("OUT", "IN")
        src = str(tmp_path / "src.db")
        dst = str(tmp_path / "dst.db")
        store = Storage(src)
        store.save(net)
        store.close()
        json_file = tmp_path / "export.json"
        json_file.write_text(json.dumps(api.export_network(db_path=src)))
        api.import_json(str(json_file), db_path=dst)
        store = Storage(dst)
        back = store.load()
        store.close()
        assert back.nodes["a"].truth_value == "OUT"
        assert back.nodes["a"].metadata.get("_retracted") is True
        assert back.nodes["b"].truth_value == "IN"

    def test_node_exported_out_without_a_retraction_is_not_retracted(self, tmp_path):
        """a; z: (a unless c); c: (a unless z): an even cycle exported with z IN,
        c OUT and no retraction. Import adds c first (its id sorts first),
        when it is IN; it must not be retracted to match the export, or it
        stays OUT once z is retracted."""
        src = str(tmp_path / "src.db")
        dst = str(tmp_path / "dst.db")
        api.add_node("a", "a", db_path=src)
        api.add_node("z", "z", sl="a", db_path=src)
        api.add_node("c", "c", sl="a", unless="z", db_path=src)
        api.add_justification("z", sl="a", unless="c", db_path=src)
        exported = api.export_network(db_path=src)
        assert exported["nodes"]["c"]["truth_value"] == "OUT"
        assert not exported["nodes"]["c"].get("retracted_at")
        json_file = tmp_path / "export.json"
        json_file.write_text(json.dumps(exported))
        api.import_json(str(json_file), db_path=dst)
        from reasons.storage import Storage
        store = Storage(dst)
        back = store.load()
        store.close()
        assert "_retracted" not in back.nodes["c"].metadata
        assert {n: x.truth_value for n, x in back.nodes.items()} == {"a": "IN", "z": "IN", "c": "OUT"}
        api.retract_node("z", db_path=src)
        api.retract_node("z", db_path=dst)
        assert api.export_network(db_path=dst)["nodes"]["c"]["truth_value"] == "IN"


class TestImportLeavesNodesItSkips:
    """A node the store already holds is skipped by import_json: its
    value, retraction and times stay as they are, whatever the export
    holds for the same id."""

    T = "2030-01-02T03:04:05+00:00"
    FIELDS = ("truth_value", "updated_at", "reviewed_at", "verified_at", "retracted_at")

    def export(self):
        return {"nodes": {
            "a": {"text": "A", "truth_value": "OUT", "retracted": True,
                  "updated_at": self.T, "reviewed_at": self.T,
                  "verified_at": self.T, "retracted_at": self.T},
            "b": {"text": "B", "truth_value": "IN", "updated_at": self.T,
                  "reviewed_at": self.T, "verified_at": self.T},
            "c": {"text": "C", "truth_value": "IN", "updated_at": self.T,
                  "reviewed_at": self.T, "verified_at": self.T},
        }, "nogoods": []}

    def test_skipped_nodes_keep_value_and_times(self, tmp_path):
        db = str(tmp_path / "rms.db")
        api.init_db(db_path=db)
        api.add_node("a", "A", db_path=db)
        api.add_node("b", "B", db_path=db)
        api.retract_node("b", db_path=db)
        before = {n: {f: api.show_node(n, db_path=db)[f] for f in self.FIELDS} for n in "ab"}
        json_file = tmp_path / "export.json"
        json_file.write_text(json.dumps(self.export()))

        result = api.import_json(str(json_file), db_path=db)

        assert result["nodes_imported"] == 1
        after = {n: {f: api.show_node(n, db_path=db)[f] for f in self.FIELDS} for n in "ab"}
        assert after == before
        c = api.show_node("c", db_path=db)
        assert (c["reviewed_at"], c["verified_at"]) == (self.T, self.T)


class TestImportLeavesTheLabelsOfNodesItSkips:
    """A node the store already holds is skipped: it keeps its value and its
    retraction, whatever the export records for it."""

    @staticmethod
    def _even_cycle(db, first, second):
        """x; a: (x unless b); b: (x unless a). The node added first is IN."""
        api.add_node("x", "X", db_path=db)
        api.add_node(first, first, sl="x", unless=second, db_path=db)
        api.add_node(second, second, sl="x", unless=first, db_path=db)

    @staticmethod
    def _import(src, dst, tmp_path):
        json_file = tmp_path / "export.json"
        json_file.write_text(json.dumps(api.export_network(db_path=src)))
        return api.import_json(str(json_file), db_path=dst)

    @staticmethod
    def _state(db):
        from reasons.storage import Storage
        store = Storage(db)
        net = store.load()
        store.close()
        return {n: (x.truth_value, bool(x.metadata.get("_retracted")), x.retracted_at)
                for n, x in net.nodes.items()}

    def test_even_cycle_the_store_holds_keeps_its_choice(self, tmp_path):
        """The store holds a IN and b OUT; the export holds the other
        choice, b IN and a OUT, and a node c the store lacks."""
        src = str(tmp_path / "src.db")
        dst = str(tmp_path / "dst.db")
        self._even_cycle(src, "b", "a")
        api.add_node("c", "C", sl="x", db_path=src)
        self._even_cycle(dst, "a", "b")
        before = self._state(dst)
        assert (before["a"][0], before["b"][0]) == ("IN", "OUT")
        assert self._state(src)["a"][0] == "OUT"

        result = self._import(src, dst, tmp_path)

        assert result["nodes_imported"] == 1
        after = self._state(dst)
        assert {n: after[n] for n in before} == before
        assert after["c"][0] == "IN"

    def test_retraction_is_neither_taken_nor_dropped_on_a_skipped_node(self, tmp_path):
        """The export records a retracted (so b IN) and p IN; the store holds
        a IN and not retracted (so b OUT), and p retracted."""
        src = str(tmp_path / "src.db")
        dst = str(tmp_path / "dst.db")
        for db in (src, dst):
            self._even_cycle(db, "a", "b")
            api.add_node("p", "P", db_path=db)
        api.retract_node("a", db_path=src)
        api.retract_node("p", db_path=dst)
        exported = self._state(src)
        assert exported["a"][:2] == ("OUT", True) and exported["b"][0] == "IN"
        before = self._state(dst)
        assert before["a"][:2] == ("IN", False) and before["p"][:2] == ("OUT", True)

        result = self._import(src, dst, tmp_path)

        assert result["nodes_imported"] == 0
        assert self._state(dst) == before
