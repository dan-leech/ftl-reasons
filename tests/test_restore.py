"""Network.restore: undo one retraction, named by the token it was made with."""

import json

from reasons import api
from reasons.network import Network


def _chain():
    from reasons import Justification
    net = Network()
    net.add_node("p", "premise")
    net.add_node("q", "other premise")
    net.add_node("d", "derived", justifications=[Justification("SL", ["p"])])
    net.add_node("e", "derived from d and q", justifications=[Justification("SL", ["d", "q"])])
    return net


class TestRestore:

    def test_restore_with_the_token_brings_back_the_node_and_dependents(self):
        net = _chain()
        net.retract("p", reason="broken", token="t1")
        assert net.nodes["p"].metadata["retract_token"] == "t1"
        changed = net.restore("p", "t1")
        assert sorted(changed) == ["d", "e", "p"]
        assert net.nodes["p"].truth_value == "IN"
        assert "retract_token" not in net.nodes["p"].metadata
        assert "_retracted" not in net.nodes["p"].metadata
        assert any(e["action"] == "restore" and e["target"] == "p" for e in net.log)

    def test_restore_with_another_token_does_nothing(self):
        net = _chain()
        net.retract("p", reason="broken", token="t1")
        assert net.restore("p", "t2") == []
        assert net.restore("p", "") == []
        assert net.nodes["p"].truth_value == "OUT"

    def test_a_later_retraction_in_the_same_second_drops_the_token(self):
        net = _chain()
        net.retract("p", reason="broken", token="t1")
        net.retract("p", reason="wrong in any case")
        assert "retract_token" not in net.nodes["p"].metadata
        assert net.nodes["p"].metadata["retract_reason"] == "wrong in any case"
        assert net.restore("p", "t1") == []
        assert net.nodes["p"].truth_value == "OUT"

    def test_retract_of_an_out_node_stores_the_newer_reason(self):
        # A change from 0.59, where retracting a node already OUT kept the old reason.
        net = _chain()
        net.retract("p", reason="first")
        net.retract("p", reason="second")
        assert net.nodes["p"].metadata["retract_reason"] == "second"

    def test_a_retraction_without_reason_of_an_out_node_also_drops_the_token(self):
        net = _chain()
        net.retract("p", reason="broken", token="t1")
        net.retract("p")
        assert net.restore("p", "t1") == []

    def test_restore_of_a_derived_node_follows_its_justifications(self):
        net = _chain()
        net.retract("d", reason="broken", token="t1")
        net.retract("p", reason="hand")
        assert net.restore("d", "t1") == []  # d stays OUT: p is OUT
        assert "_retracted" not in net.nodes["d"].metadata
        assert net.nodes["d"].truth_value == "OUT"
        net.assert_node("p")
        assert net.nodes["d"].truth_value == "IN"

    def test_restore_of_a_derived_node_whose_justification_holds(self):
        net = _chain()
        net.retract("d", reason="broken", token="t1")
        assert sorted(net.restore("d", "t1")) == ["d", "e"]

    def test_assert_drops_the_token(self):
        net = _chain()
        net.retract("p", reason="broken", token="t1")
        net.assert_node("p")
        assert "retract_token" not in net.nodes["p"].metadata

    def test_record_event_appends_to_the_log(self):
        net = _chain()
        net.record_event("repin", "p", "3-4 -> 5-6")
        assert net.log[-1]["action"] == "repin" and net.log[-1]["value"] == "3-4 -> 5-6"


def test_export_and_import_keep_the_token(tmp_path):
    db = str(tmp_path / "a.db")
    api.init_db(db_path=db)
    api.add_node("p", "premise", db_path=db)
    api.add_node("d", "derived", sl="p", db_path=db)
    with api._with_network(db, write=True) as net:
        net.retract("p", reason="broken", token="t1")
    path = tmp_path / "n.json"
    path.write_text(json.dumps(api.export_network(db_path=db)))
    db2 = str(tmp_path / "b.db")
    api.init_db(db_path=db2)
    api.import_json(str(path), db_path=db2)
    with api._with_network(db2, write=True) as net:
        assert net.nodes["p"].metadata["retract_token"] == "t1"
        assert sorted(net.restore("p", "t1")) == ["d", "p"]
