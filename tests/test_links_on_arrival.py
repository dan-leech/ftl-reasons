"""A link to a node created after its dependent is stamped when the node
arrives, and a challenge arrives by the same path.

A justification may name a node that does not exist yet. When that node
is created (add, import, merge, sync-agent, challenge, defend), the nodes
that named it are evaluated again and their links to it take the
fingerprint of its text, so a later change of that text is seen by
check-links. Stamping on arrival fills only a missing fingerprint, so it
never clears a flag. check-links lists any link still unstamped and exits
with a code of its own when nothing is suspect.
"""

import json
import sqlite3
import sys
from io import StringIO
from unittest.mock import patch

import pytest

from reasons import Justification, api
from reasons.cli import main
from reasons.merkle import compute_text_hash
from reasons.network import Network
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


def rewrite_text(db, node_id, text):
    store = Storage(db)
    net = store.load()
    net.nodes[node_id].text = text
    store.save(net)
    store.close()
    api.clear_network_cache(db)


def suspects(db):
    return [(s["node_id"], s["index"], s["link_id"])
            for s in api.check_links(db_path=db)["suspect"]]


def run_cli(*args, db_path):
    argv = ["reasons", "--db", db_path, *args]
    stdout, stderr = StringIO(), StringIO()
    with patch.object(sys, "argv", argv), \
         patch.object(sys, "stdout", stdout), \
         patch.object(sys, "stderr", stderr):
        try:
            main()
        except SystemExit as e:
            return stdout.getvalue(), stderr.getvalue(), e.code
    return stdout.getvalue(), stderr.getvalue(), 0


class TestArrivalStamps:

    def test_link_to_a_node_added_later_is_stamped(self, db):
        api.add_node("d", "D rests on A", sl="a", db_path=db)
        api.add_node("a", "A original", db_path=db)
        assert api.check_links(db_path=db)["unstamped"] == 0
        rewrite_text(db, "a", "A rewritten: says the opposite")
        assert suspects(db) == [("d", 0, "a")]

    def test_outlist_link_to_a_node_added_later_is_stamped(self, db):
        api.add_node("p", "P", db_path=db)
        api.add_node("d", "D", sl="p", unless="x", db_path=db)
        api.add_node("x", "X", db_path=db)
        assert load(db).nodes["d"].justifications[0].link_hashes["x"] == compute_text_hash("X")
        assert load(db).nodes["d"].truth_value == "OUT"

    def test_justification_added_with_a_later_node_is_stamped(self, db):
        api.add_node("d", "D", db_path=db)
        api.add_justification("d", sl="later", db_path=db)
        api.add_node("later", "Later", db_path=db)
        assert api.check_links(db_path=db)["unstamped"] == 0

    def test_arrival_fills_only_a_missing_fingerprint(self):
        net = Network()
        net.add_node("d", "D", justifications=[Justification(
            type="SL", antecedents=["a"], link_hashes={"a": compute_text_hash("A before")})])
        net.add_node("a", "A after")
        assert net.nodes["d"].justifications[0].link_hashes["a"] == compute_text_hash("A before")
        assert [s["link_id"] for s in net.suspect_links()] == ["a"]

    def test_arrival_stamps_only_the_link_to_the_arriving_node(self):
        net = Network()
        net.add_node("b", "B")
        net.add_node("d", "D", justifications=[Justification(
            type="SL", antecedents=["a", "b"])], stamp=False)
        net.add_node("a", "A")
        assert set(net.nodes["d"].justifications[0].link_hashes) == {"a"}

    def test_sync_agent_claim_named_before_it_arrives(self, db, tmp_path):
        api.add_node("d", "D", sl="ag:c1", db_path=db)
        f = tmp_path / "agent.json"
        f.write_text(json.dumps({"nodes": {
            "c1": {"text": "C1", "truth_value": "IN", "justifications": []}}}))
        api.sync_agent("ag", str(f), db_path=db)
        assert api.check_links(db_path=db)["unstamped"] == 0
        f.write_text(json.dumps({"nodes": {
            "c1": {"text": "C1 rewritten", "truth_value": "IN", "justifications": []}}}))
        api.sync_agent("ag", str(f), db_path=db)
        assert suspects(db) == [("d", 0, "ag:c1")]

    def test_merge_text_change_of_a_node_named_before_it_arrived(self, db, tmp_path):
        api.add_node("n4", "N4", db_path=db)
        api.add_node("n9", "N9", sl="n4", unless="n12", db_path=db)
        api.add_node("n12", "N12", db_path=db)
        exported = api.export_network(db_path=db)
        exported["nodes"]["n12"]["text"] = "N12 changed"
        f = tmp_path / "theirs.json"
        f.write_text(json.dumps(exported))
        api.merge_networks(str(f), strategy="theirs", db_path=db)
        assert suspects(db) == [("n9", 0, "n12")]


class TestChallengeArrives:

    def test_node_naming_the_challenge_before_it_existed_goes_out(self, db):
        api.add_node("r", "R", unless="challenge-x", db_path=db)
        api.add_node("x", "X", db_path=db)
        assert load(db).nodes["r"].truth_value == "IN"
        result = api.challenge("x", "X is wrong", db_path=db)
        assert result["challenge_id"] == "challenge-x"
        net = load(db)
        assert net.nodes["r"].truth_value == "OUT"
        assert "r" in result["changed"]
        assert net.nodes["r"].justifications[0].link_hashes["challenge-x"] == \
            compute_text_hash("X is wrong")
        assert api.propagate(db_path=db)["changed"] == []
        assert api.check_links(db_path=db)["unstamped"] == 0

    def test_node_naming_the_defense_before_it_existed_is_evaluated(self, db):
        api.add_node("x", "X", db_path=db)
        api.challenge("x", "X is wrong", db_path=db)
        api.add_node("r", "R", sl="defense-challenge-x", db_path=db)
        assert load(db).nodes["r"].truth_value == "OUT"
        api.defend("x", "challenge-x", "X stands", db_path=db)
        net = load(db)
        assert net.nodes["r"].truth_value == "IN"
        assert net.nodes["x"].truth_value == "IN"
        assert api.propagate(db_path=db)["changed"] == []
        assert api.check_links(db_path=db)["unstamped"] == 0


class TestCheckLinksListsUnstamped:

    def _old_store(self, db):
        api.add_node("p", "P", db_path=db)
        api.add_node("d", "D", sl="p", db_path=db)
        api.add_node("e", "E", sl="d", unless="p", db_path=db)
        api.clear_network_cache(db)
        conn = sqlite3.connect(db)
        conn.execute("UPDATE justifications SET link_hashes_json = '{}'")
        conn.commit()
        conn.close()

    def test_api_lists_each_unstamped_link(self, db):
        self._old_store(db)
        result = api.check_links(db_path=db)
        assert result["unstamped"] == 3
        assert [(u["node_id"], u["index"], u["link_id"], u["role"])
                for u in result["unstamped_links"]] == [
            ("d", 0, "p", "antecedent"), ("e", 0, "d", "antecedent"), ("e", 0, "p", "outlist")]

    def test_unstamped_alone_exits_with_its_own_code(self, db):
        self._old_store(db)
        out, err, code = run_cli("check-links", db_path=db)
        assert code == 3
        assert "UNSTAMPED  d j0 <- p (antecedent)" in out
        assert "UNSTAMPED  e j0 <- p (outlist)" in out
        assert "unwatched" in out
        assert "'reasons stamp-links' without --from records the present text" in out

    def test_suspect_exits_1_also_with_unstamped_links(self, db):
        self._old_store(db)
        api.add_node("q", "Q v1", db_path=db)
        api.add_node("f", "F", sl="q", db_path=db)
        rewrite_text(db, "q", "Q v2")
        out, err, code = run_cli("check-links", db_path=db)
        assert code == 1
        assert "SUSPECT  f j0 <- q (antecedent)" in out
        assert "UNSTAMPED  d j0 <- p (antecedent)" in out

    def test_all_stamped_exits_0(self, db):
        api.add_node("p", "P", db_path=db)
        api.add_node("d", "D", sl="p", db_path=db)
        out, err, code = run_cli("check-links", db_path=db)
        assert code == 0
        assert "UNSTAMPED" not in out

    def test_fingerprints_erased_by_an_older_write_come_back_from_an_export(
            self, db, tmp_path):
        api.add_node("p", "P v1", db_path=db)
        api.add_node("q", "Q", db_path=db)
        api.add_node("d", "D", sl="p,q", db_path=db)
        rewrite_text(db, "p", "P v2")
        export = tmp_path / "before.json"
        export.write_text(json.dumps(api.export_network(db_path=db)))
        # A version without fingerprints writes the store: none is left.
        api.clear_network_cache(db)
        conn = sqlite3.connect(db)
        conn.execute("UPDATE justifications SET link_hashes_json = '{}'")
        conn.commit()
        conn.close()
        out, err, code = run_cli("check-links", db_path=db)
        assert code == 3
        assert "UNSTAMPED  d j0 <- p (antecedent)" in out
        assert "UNSTAMPED  d j0 <- q (antecedent)" in out
        out, err, code = run_cli("stamp-links", "--from", str(export), db_path=db)
        assert code == 0
        assert suspects(db) == [("d", 0, "p")]
        assert api.check_links(db_path=db)["unstamped"] == 0
