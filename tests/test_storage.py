"""Tests for SQLite persistence."""


import pytest

from reasons import Justification
from reasons.network import Network
from reasons.storage import Storage


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "test_reasons.db"


class TestRoundTrip:
    """Save and load preserves network state."""

    def test_empty_network(self, db_path):
        net = Network()
        store = Storage(db_path)
        store.save(net)
        loaded = store.load()
        assert loaded.nodes == {}
        assert loaded.nogoods == []
        store.close()

    def test_premises(self, db_path):
        net = Network()
        net.add_node("a", "Premise A")
        net.add_node("b", "Premise B")

        store = Storage(db_path)
        store.save(net)
        loaded = store.load()
        assert set(loaded.nodes.keys()) == {"a", "b"}
        assert loaded.nodes["a"].truth_value == "IN"
        assert loaded.nodes["a"].text == "Premise A"
        store.close()

    def test_derived_nodes(self, db_path):
        net = Network()
        net.add_node("a", "Premise A")
        net.add_node(
            "b", "Derived B",
            justifications=[Justification(type="SL", antecedents=["a"], label="test")],
        )

        store = Storage(db_path)
        store.save(net)
        loaded = store.load()

        b = loaded.nodes["b"]
        assert b.truth_value == "IN"
        assert len(b.justifications) == 1
        assert b.justifications[0].type == "SL"
        assert b.justifications[0].antecedents == ["a"]
        assert b.justifications[0].label == "test"
        # Dependent index rebuilt
        assert "b" in loaded.nodes["a"].dependents
        store.close()

    def test_retracted_state(self, db_path):
        net = Network()
        net.add_node("a", "Premise A")
        net.add_node(
            "b", "Derived B",
            justifications=[Justification(type="SL", antecedents=["a"])],
        )
        net.retract("a")

        store = Storage(db_path)
        store.save(net)
        loaded = store.load()
        assert loaded.nodes["a"].truth_value == "OUT"
        assert loaded.nodes["b"].truth_value == "OUT"
        store.close()

    def test_nogoods_persisted(self, db_path):
        net = Network()
        net.add_node("a", "Premise A")
        net.add_node("d", "Premise D")
        net.add_nogood(["a", "d"])

        store = Storage(db_path)
        store.save(net)
        loaded = store.load()
        assert len(loaded.nogoods) == 1
        assert loaded.nogoods[0].nodes == ["a", "d"]
        store.close()

    def test_log_persisted(self, db_path):
        net = Network()
        net.add_node("a", "Premise A")

        store = Storage(db_path)
        store.save(net)
        loaded = store.load()
        assert len(loaded.log) > 0
        assert any(e["action"] == "add" for e in loaded.log)
        store.close()

    def test_metadata_persisted(self, db_path):
        net = Network()
        net.add_node("a", "Premise A", source="repo:file.py", source_hash="abc123",
                      metadata={"confidence": 0.9})

        store = Storage(db_path)
        store.save(net)
        loaded = store.load()
        assert loaded.nodes["a"].source == "repo:file.py"
        assert loaded.nodes["a"].source_hash == "abc123"
        assert loaded.nodes["a"].metadata == {"confidence": 0.9}
        store.close()

    def test_propagation_works_after_load(self, db_path):
        """Load a network, then operate on it — propagation still works."""
        net = Network()
        net.add_node("a", "Premise A")
        net.add_node(
            "b", "Derived B",
            justifications=[Justification(type="SL", antecedents=["a"])],
        )

        store = Storage(db_path)
        store.save(net)
        loaded = store.load()

        # Retract in the loaded network
        loaded.retract("a")
        assert loaded.nodes["b"].truth_value == "OUT"

        # Restore
        loaded.assert_node("a")
        assert loaded.nodes["b"].truth_value == "IN"
        store.close()

    def test_save_overwrites(self, db_path):
        """Saving twice replaces the previous state: a node gone from the
        network is gone from the store, and a changed text is the new one
        (a save that appended would keep b and the old text)."""
        net = Network()
        net.add_node("a", "Premise A")
        net.add_node("b", "Premise B")

        store = Storage(db_path)
        store.save(net)

        del net.nodes["b"]
        net.nodes["a"].text = "Premise A, revised"
        net.add_node("c", "Premise C")
        store.save(net)

        loaded = store.load()
        assert set(loaded.nodes.keys()) == {"a", "c"}
        assert loaded.nodes["a"].text == "Premise A, revised"
        store.close()


class TestRetractionMarkOnANodeStoredIn:
    """An earlier version kept the retraction mark when a retracted node was
    given a justification or made a premise, and showed the node IN. Such a
    node is read as not retracted, keeps its value, and follows its
    justifications from then on."""

    def test_marked_node_stored_in_is_read_as_not_retracted(self, db_path):
        net = Network()
        net.add_node("p", "P")
        net.add_node("d", "D", justifications=[Justification(type="SL", antecedents=["p"])])
        net.add_node("e", "E", justifications=[Justification(type="SL", antecedents=["d"])])
        net.nodes["d"].metadata["_retracted"] = True  # as the earlier version left it
        net.nodes["d"].retracted_at = "2026-01-01T00:00:00+00:00"
        store = Storage(db_path)
        store.save(net)
        store.close()
        store = Storage(db_path)
        loaded = store.load()
        store.close()
        assert "_retracted" not in loaded.nodes["d"].metadata
        assert loaded.nodes["d"].truth_value == "IN"
        assert loaded.recompute_all() == []
        loaded.retract("p")
        assert (loaded.nodes["d"].truth_value, loaded.nodes["e"].truth_value) == ("OUT", "OUT")

    def test_marked_node_stored_out_stays_retracted(self, db_path):
        net = Network()
        net.add_node("p", "P")
        net.add_node("d", "D", justifications=[Justification(type="SL", antecedents=["p"])])
        net.retract("d")
        store = Storage(db_path)
        store.save(net)
        store.close()
        store = Storage(db_path)
        loaded = store.load()
        store.close()
        assert loaded.nodes["d"].metadata.get("_retracted") is True
        assert loaded.nodes["d"].truth_value == "OUT"
