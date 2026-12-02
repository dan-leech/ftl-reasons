"""Link fingerprints on the paths the propagation rewrite changed.

Each test writes a link through one operation whose propagation was
rewritten (dependent registration with references to later nodes,
add-justification ending a retraction, transitive supersede, challenge,
import restoring an exported labelling), then checks three things: the
link carries a fingerprint, a later rewrite of the linked node's text
flags it, and neither the stamping nor the listing changes a truth value.

The PostgreSQL backend runs the same propagation over stored nodes and
stores no fingerprints; its tests check that labels survive round trips
with and without fingerprints in the data, and the link commands refuse --pg.
"""

import json
import sys
import uuid
from unittest.mock import patch

import pytest

from reasons import Justification, api
from reasons.network import Network


def values(net):
    return {nid: n.truth_value for nid, n in sorted(net.nodes.items())}


def suspects(net):
    return [(s["node_id"], s["index"], s["link_id"]) for s in net.suspect_links()]


class TestAddNode:

    def test_links_to_existing_nodes_are_stamped_beside_a_later_reference(self):
        net = Network()
        net.add_node("p", "p as written")
        net.add_node("d", "d rests on p unless x",
                     justifications=[Justification(type="SL", antecedents=["p"],
                                                   outlist=["x"])])
        j = net.nodes["d"].justifications[0]
        assert set(j.link_hashes) == {"p"}
        net.add_node("x", "x arrives later")
        # The later node is registered as a dependent source and takes d OUT.
        assert "d" in net.nodes["x"].dependents
        assert net.nodes["d"].truth_value == "OUT"

        before = values(net)
        net.nodes["p"].text = "p rewritten"
        assert suspects(net) == [("d", 0, "p")]
        assert values(net) == before

    def test_node_in_its_own_outlist_is_stamped_when_accepted(self):
        net = Network()
        net.add_node("p", "p as written")
        net.add_node("a", "a rests on p unless a",
                     justifications=[Justification(type="SL", antecedents=["p"],
                                                   outlist=["a"])])
        assert set(net.nodes["a"].justifications[0].link_hashes) == {"p", "a"}
        before = values(net)
        net.nodes["p"].text = "p rewritten"
        assert suspects(net) == [("a", 0, "p")]
        assert values(net) == before


class TestAddJustification:

    def test_new_justification_of_a_retracted_node_is_stamped(self):
        net = Network()
        net.add_node("p", "p as written")
        net.add_node("q", "q as written")
        net.add_node("d", "d rests on p",
                     justifications=[Justification(type="SL", antecedents=["p"])])
        net.retract("d")
        assert net.nodes["d"].truth_value == "OUT"

        net.add_justification("d", Justification(type="SL", antecedents=["q"]))
        # A new justification ends the retraction (the propagation rewrite).
        assert net.nodes["d"].truth_value == "IN"
        assert set(net.nodes["d"].justifications[1].link_hashes) == {"q"}

        before = values(net)
        net.nodes["q"].text = "q rewritten"
        assert suspects(net) == [("d", 1, "q")]
        assert values(net) == before


class TestSupersede:

    def test_transitive_supersede_stamps_every_target(self):
        net = Network()
        net.add_node("a", "first wording")
        net.add_node("b", "second wording")
        net.supersede("a", "b")
        net.add_node("c", "third wording")
        net.supersede("b", "c", transitive=True)

        assert values(net) == {"a": "OUT", "b": "OUT", "c": "IN"}
        # The new node is never among its own targets.
        assert not net.nodes["c"].justifications
        for nid in ("a", "b"):
            for j in net.nodes[nid].justifications:
                assert "c" in j.link_hashes

        before = values(net)
        net.nodes["c"].text = "third wording, amended"
        assert {(n, link) for n, _, link in suspects(net)} == {("a", "c"), ("b", "c")}
        assert values(net) == before


class TestChallenge:

    def test_challenge_of_a_premise_and_of_a_derived_node_is_stamped(self):
        net = Network()
        net.add_node("p", "p as written")
        net.add_node("d", "d rests on p",
                     justifications=[Justification(type="SL", antecedents=["p"])])
        net.challenge("p", "p is doubted", challenge_id="cp")
        net.challenge("d", "d is doubted", challenge_id="cd")
        assert values(net) == {"cd": "IN", "cp": "IN", "d": "OUT", "p": "OUT"}
        assert set(net.nodes["p"].justifications[0].link_hashes) == {"cp"}
        assert set(net.nodes["d"].justifications[0].link_hashes) == {"p", "cd"}

        before = values(net)
        net.nodes["cp"].text = "p is doubted, reworded"
        net.nodes["cd"].text = "d is doubted, reworded"
        assert suspects(net) == [("d", 0, "cd"), ("p", 0, "cp")]
        assert values(net) == before


class TestImport:

    def test_even_cycle_import_keeps_its_labelling_and_stamps_every_link(self, tmp_path):
        src = str(tmp_path / "src.db")
        dst = str(tmp_path / "dst.db")
        api.init_db(db_path=src)
        api.add_node("p", "p as written", db_path=src)
        # An even cycle through outlists; the second node is created first
        # with a reference to a node that does not exist yet.
        api.add_node("y", "y unless x", sl="p", unless="x", db_path=src)
        api.add_node("x", "x unless y", sl="p", unless="y", db_path=src)
        exported = api.export_network(db_path=src)
        labelling = {nid: nd["truth_value"] for nid, nd in exported["nodes"].items()}
        assert labelling["x"] != labelling["y"]
        # An export written before link fingerprints existed.
        for nd in exported["nodes"].values():
            for j in nd.get("justifications", []):
                j.pop("link_hashes", None)
        path = tmp_path / "export.json"
        path.write_text(json.dumps(exported))

        api.init_db(db_path=dst)
        api.import_json(str(path), db_path=dst)
        got = api.export_network(db_path=dst)
        assert {nid: nd["truth_value"] for nid, nd in got["nodes"].items()} == labelling
        result = api.check_links(db_path=dst)
        assert result["unstamped"] == 0
        assert result["suspect"] == []


def labels_of(export):
    return {nid: nd["truth_value"] for nid, nd in sorted(export["nodes"].items())}


class TestPostgresDoesNotCarryFingerprints:
    """The PostgreSQL backend stores no link fingerprints: its network,
    built over stored nodes, reads justifications without them, its export
    has none, and an import ignores the ones a SQLite export carries.
    Labels are unaffected either way."""

    @pytest.fixture
    def other_domain(self, pg_api):
        from reasons.pg import PgApi

        domains = []

        def make():
            back = PgApi(pg_api.conn, str(uuid.uuid4()))
            domains.append(back.domain_id)
            back.init_db()
            return back

        yield make
        pg_api.conn.rollback()
        with pg_api.conn.cursor() as cur:
            for domain_id in domains:
                for table in ("rms_propagation_log", "rms_justifications",
                              "rms_nogoods", "rms_network_meta", "rms_nodes"):
                    cur.execute(f"DELETE FROM {table} WHERE domain_id = %s", (domain_id,))
        pg_api.conn.commit()

    def test_round_trip_of_a_node_with_a_justification_keeps_labels(
            self, pg_api, other_domain):
        pg_api.add_node("p", "p as written")
        pg_api.add_node("q", "q as written")
        pg_api.add_node("d", "d rests on p unless q", sl="p", unless="q")
        pg_api.add_node("e", "e rests on d", sl="d")
        pg_api.retract_node("q")
        exported = pg_api.export_network()
        assert labels_of(exported) == {"d": "IN", "e": "IN", "p": "IN", "q": "OUT"}
        for nd in exported["nodes"].values():
            for j in nd["justifications"]:
                assert "link_hashes" not in j

        back = other_domain()
        back.import_json(exported)
        assert labels_of(back.export_network()) == labels_of(exported)
        back.assert_node("q")
        assert labels_of(back.export_network()) == {
            "d": "OUT", "e": "OUT", "p": "IN", "q": "IN"}

    def test_sqlite_export_with_fingerprints_imports_and_comes_back(
            self, tmp_path, pg_api):
        src = str(tmp_path / "src.db")
        dst = str(tmp_path / "dst.db")
        api.init_db(db_path=src)
        api.add_node("p", "p as written", db_path=src)
        api.add_node("y", "y unless x", sl="p", unless="x", db_path=src)
        api.add_node("x", "x unless y", sl="p", unless="y", db_path=src)
        api.add_node("e", "e rests on x", sl="x", db_path=src)
        exported = api.export_network(db_path=src)
        assert any(j.get("link_hashes") for nd in exported["nodes"].values()
                   for j in nd["justifications"])

        pg_api.import_json(exported)
        from_pg = pg_api.export_network()
        assert labels_of(from_pg) == labels_of(exported)
        assert not any("link_hashes" in j for nd in from_pg["nodes"].values()
                       for j in nd["justifications"])

        # Back into SQLite: the links are stamped at import, none flagged.
        path = tmp_path / "from_pg.json"
        path.write_text(json.dumps(from_pg))
        api.init_db(db_path=dst)
        api.import_json(str(path), db_path=dst)
        assert labels_of(api.export_network(db_path=dst)) == labels_of(exported)
        result = api.check_links(db_path=dst)
        assert result["unstamped"] == 0
        assert result["suspect"] == []


@pytest.mark.parametrize("argv", [
    ["check-links"], ["review-link", "p"], ["stamp-links"]])
def test_link_commands_refuse_pg(tmp_path, argv, capsys):
    from reasons.cli import main

    db = str(tmp_path / "r.db")
    with patch.object(sys, "argv", ["reasons", "--db", db, "--pg",
                                     "postgresql://unused", *argv]):
        with pytest.raises(SystemExit) as e:
            main()
    assert e.value.code == 1
    assert f"{argv[0]} is not supported with --pg" in capsys.readouterr().err
