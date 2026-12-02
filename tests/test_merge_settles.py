"""After a merge, every node it took from theirs has the value its own
justifications and retraction give in the merged store.

The retraction of a node follows the side that wins it, the retraction
mark and the retraction time are set and cleared together, and a node
whose justification list was replaced is evaluated again with what rests
on it, so a propagate straight after a merge changes nothing and an
export of the merged store imports with the same labels.
"""

import json

import pytest

from reasons import api
from reasons.storage import Storage


@pytest.fixture
def ours(tmp_path):
    path = str(tmp_path / "ours.db")
    api.init_db(db_path=path)
    return path


@pytest.fixture
def theirs(tmp_path):
    path = str(tmp_path / "theirs.db")
    api.init_db(db_path=path)
    return path


def load(db):
    api.clear_network_cache(db)
    store = Storage(db)
    net = store.load()
    store.close()
    return net


def export_to(db, path, edit=None):
    data = api.export_network(db_path=db)
    if edit:
        edit(data["nodes"])
    path.write_text(json.dumps(data))
    return str(path)


def value(db, nid):
    return load(db).nodes[nid].truth_value


def retraction(db, nid):
    node = load(db).nodes[nid]
    return bool(node.metadata.get("_retracted")), bool(node.retracted_at)


def round_trip_labels(db, tmp_path, name="rt"):
    exported = export_to(db, tmp_path / f"{name}.json")
    imported = str(tmp_path / f"{name}.db")
    api.init_db(db_path=imported)
    api.import_json(exported, db_path=imported)
    return {nid: n.truth_value for nid, n in load(imported).nodes.items()}, imported


def labels(db):
    return {nid: n.truth_value for nid, n in load(db).nodes.items()}


class TestRetractionFollowsTheWinningSide:

    def test_retraction_kept_when_theirs_rewrites_a_retracted_node(self, ours, tmp_path):
        api.add_node("a", "A", db_path=ours)
        api.add_node("d", "D", sl="a", db_path=ours)
        api.retract_node("d", db_path=ours)

        def reword(nodes):
            nodes["d"]["text"] = "D reworded"
        theirs_file = export_to(ours, tmp_path / "theirs.json", reword)

        api.merge_networks(theirs_file, strategy="theirs", db_path=ours)
        assert value(ours, "d") == "OUT"
        assert retraction(ours, "d") == (True, True)
        assert api.propagate(db_path=ours)["changed"] == []
        assert value(ours, "d") == "OUT"

    def test_a_node_out_in_theirs_is_not_retracted_by_the_merge(self, ours, theirs, tmp_path):
        api.add_node("z", "Z", db_path=theirs)
        api.add_node("b", "B", sl="z", db_path=theirs)
        api.retract_node("z", db_path=theirs)
        theirs_file = export_to(theirs, tmp_path / "theirs.json")
        api.add_node("z", "Z", db_path=ours)
        api.add_node("b", "B", sl="z", db_path=ours)

        result = api.merge_networks(theirs_file, strategy="theirs", db_path=ours)
        assert result["kept_theirs"] == 2
        assert value(ours, "z") == "OUT" and value(ours, "b") == "OUT"
        assert retraction(ours, "z") == (True, True)
        # b is OUT because z is; it was never retracted on either side.
        assert retraction(ours, "b") == (False, False)

        rt_labels, imported = round_trip_labels(ours, tmp_path)
        assert rt_labels == labels(ours)
        api.assert_node("z", db_path=ours)
        api.assert_node("z", db_path=imported)
        assert value(ours, "b") == "IN"
        assert value(imported, "b") == "IN"

    def test_retraction_ended_on_theirs_side_is_ended_here(self, ours, tmp_path):
        api.add_node("a", "A", db_path=ours)
        api.add_node("d", "D", sl="a", db_path=ours)

        def reword(nodes):
            nodes["a"]["text"] = "A, as theirs has it"
        theirs_file = export_to(ours, tmp_path / "theirs.json", reword)
        api.retract_node("a", db_path=ours)

        api.merge_networks(theirs_file, strategy="theirs", db_path=ours)
        assert value(ours, "a") == "IN"
        assert retraction(ours, "a") == (False, False)
        assert api.propagate(db_path=ours)["changed"] == []


class TestReplacedListIsEvaluated:

    def test_newest_replacing_the_list_reevaluates_the_node_and_its_dependents(
            self, ours, tmp_path):
        api.add_node("a", "A", db_path=ours)
        api.add_node("b", "B", db_path=ours)
        api.add_node("d", "D", sl="a", db_path=ours)
        api.add_justification("d", sl="b", db_path=ours)
        api.add_node("e", "E", sl="d", db_path=ours)

        def keep_only_b(nodes):
            nodes["d"]["justifications"] = [
                j for j in nodes["d"]["justifications"] if j["antecedents"] == ["b"]]
            nodes["d"]["updated_at"] = "2999-01-01T00:00:00+00:00"
        theirs_file = export_to(ours, tmp_path / "theirs.json", keep_only_b)
        api.retract_node("b", db_path=ours)
        assert value(ours, "d") == "IN"

        result = api.merge_networks(theirs_file, strategy="newest", db_path=ours)
        assert result["kept_theirs"] == 1  # d; b stays ours, retracted
        assert value(ours, "b") == "OUT"
        assert value(ours, "d") == "OUT"
        assert value(ours, "e") == "OUT"
        assert api.propagate(db_path=ours)["changed"] == []

    def test_supporting_justification_points_into_the_new_list(self, ours, tmp_path):
        api.add_node("a", "A", db_path=ours)
        api.add_node("b", "B", db_path=ours)
        api.add_node("d", "D", sl="a", db_path=ours)
        api.add_justification("d", sl="b", db_path=ours)

        def keep_only_a(nodes):
            nodes["d"]["justifications"] = nodes["d"]["justifications"][:1]
        theirs_file = export_to(ours, tmp_path / "theirs.json", keep_only_a)
        assert load(ours).nodes["d"].supporting_justification == 1

        api.merge_networks(theirs_file, strategy="theirs", db_path=ours)
        node = load(ours).nodes["d"]
        assert len(node.justifications) == 1
        assert node.supporting_justification == 0


class TestValueOtherThanExported:

    def test_merge_output_names_a_node_whose_value_differs_from_theirs(
            self, ours, theirs, tmp_path, capsys):
        from reasons.cli import main
        import sys
        from unittest.mock import patch

        api.add_node("a", "A", db_path=theirs)
        api.add_node("d", "D", sl="a", unless="x", db_path=theirs)
        theirs_file = export_to(theirs, tmp_path / "theirs.json")
        api.add_node("a", "A", db_path=ours)
        api.add_node("x", "X", db_path=ours)
        api.add_node("d", "D", sl="a", unless="x", db_path=ours)

        argv = ["reasons", "--db", ours, "merge", theirs_file, "--strategy", "theirs"]
        with patch.object(sys, "argv", argv):
            main()
        out = capsys.readouterr().out
        assert "Kept theirs: 1" in out
        assert "d: exported IN, OUT here (its justifications give OUT in this store)" in out
        assert value(ours, "d") == "OUT"
