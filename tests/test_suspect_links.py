"""Tests for suspect links: justifications whose premises were rewritten.

A justification remembers a fingerprint of the text of each antecedent and
outlist node at the time the link was written. When a linked node's text
changes while the justification stands, the link is suspect until it is
reviewed. No truth value changes because of this.
"""

import json
import random
import sqlite3
import subprocess
import sys
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import pytest

from reasons import Justification, api
from reasons.cli import main
from reasons.import_agent import _update_node_justifications
from reasons.merkle import compute_text_hash
from reasons.network import Network
from reasons.storage import Storage


@pytest.fixture
def db(tmp_path):
    path = str(tmp_path / "reasons.db")
    api.init_db(db_path=path)
    return path


def rewrite_text(db_path, node_id, text):
    """Amend a node's text in place, as sync-agent or a merge does."""
    store = Storage(db_path)
    net = store.load()
    net.nodes[node_id].text = text
    store.save(net)
    store.close()
    api.clear_network_cache(db_path)


def truth_values(db_path):
    api.clear_network_cache(db_path)
    store = Storage(db_path)
    net = store.load()
    store.close()
    return {nid: n.truth_value for nid, n in net.nodes.items()}


def suspects(db_path):
    return [
        (s["node_id"], s["index"], s["link_id"])
        for s in api.check_links(db_path=db_path)["suspect"]
    ]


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


def small_network(db_path):
    api.add_node("p1", "Water boils at 100 C at sea level", db_path=db_path)
    api.add_node("p2", "The kettle is at sea level", db_path=db_path)
    api.add_node("d1", "The kettle boils at 100 C", sl="p1,p2", db_path=db_path)
    api.add_node("d2", "The kettle is not on a mountain", sl="p2", db_path=db_path)


class TestStamping:

    def test_add_stamps_antecedents(self, db):
        small_network(db)
        node = api.show_node("d1", db_path=db)
        assert node["justifications"][0]["link_hashes"] == {
            "p1": compute_text_hash("Water boils at 100 C at sea level"),
            "p2": compute_text_hash("The kettle is at sea level"),
        }

    def test_add_justification_stamps(self, db):
        small_network(db)
        api.add_justification("d2", sl="p1", db_path=db)
        node = api.show_node("d2", db_path=db)
        assert node["justifications"][1]["link_hashes"] == {
            "p1": compute_text_hash("Water boils at 100 C at sea level"),
        }

    def test_outlist_is_stamped(self, db):
        api.add_node("q", "An exception applies", db_path=db)
        api.add_node("d", "The default holds", unless="q", db_path=db)
        node = api.show_node("d", db_path=db)
        assert node["justifications"][0]["link_hashes"] == {
            "q": compute_text_hash("An exception applies"),
        }


class TestSuspect:

    def test_rewritten_premise_flags_dependent_and_keeps_truth(self, db):
        small_network(db)
        before = truth_values(db)
        rewrite_text(db, "p1", "Water boils at 100 C at standard pressure")

        result = api.check_links(db_path=db)
        assert [(s["node_id"], s["index"], s["link_id"], s["role"])
                for s in result["suspect"]] == [("d1", 0, "p1", "antecedent")]
        item = result["suspect"][0]
        assert item["old_hash"] == compute_text_hash("Water boils at 100 C at sea level")
        assert item["new_hash"] == compute_text_hash("Water boils at 100 C at standard pressure")
        assert result["suspect_count"] == 1
        assert truth_values(db) == before

    def test_untouched_premise_not_flagged(self, db):
        small_network(db)
        assert suspects(db) == []
        rewrite_text(db, "p2", "The kettle is at sea level")  # same text
        assert suspects(db) == []
        assert api.check_links(db_path=db)["unstamped"] == 0

    def test_rewritten_outlist_node_flags(self, db):
        api.add_node("q", "An exception applies", db_path=db)
        api.add_node("d", "The default holds", unless="q", db_path=db)
        api.retract_node("q", db_path=db)
        before = truth_values(db)
        rewrite_text(db, "q", "A different exception applies")
        result = api.check_links(db_path=db)
        assert [(s["node_id"], s["link_id"], s["role"]) for s in result["suspect"]] == [
            ("d", "q", "outlist"),
        ]
        assert truth_values(db) == before

    def test_review_clears(self, db):
        small_network(db)
        rewrite_text(db, "p1", "Water boils at 100 C at standard pressure")
        before = truth_values(db)
        result = api.review_link("d1", db_path=db)
        assert result["restamped"] == ["p1"]
        assert suspects(db) == []
        assert truth_values(db) == before

    def test_second_rewrite_flags_again(self, db):
        small_network(db)
        rewrite_text(db, "p1", "Water boils at 100 C at standard pressure")
        api.review_link("d1", db_path=db)
        rewrite_text(db, "p1", "Water boils at 99.97 C at standard pressure")
        assert suspects(db) == [("d1", 0, "p1")]

    def test_review_one_index(self, db):
        small_network(db)
        api.add_justification("d1", sl="p1", label="second", db_path=db)
        rewrite_text(db, "p1", "Water boils at 100 C at standard pressure")
        assert suspects(db) == [("d1", 0, "p1"), ("d1", 1, "p1")]
        api.review_link("d1", index=1, db_path=db)
        assert suspects(db) == [("d1", 0, "p1")]

    def test_review_bad_index(self, db):
        small_network(db)
        with pytest.raises(IndexError):
            api.review_link("d1", index=3, db_path=db)

    def test_supersede_does_not_flag(self, db):
        small_network(db)
        api.supersede_with_text("p1", "Water boils at 100 C at 1 atm", db_path=db)
        assert suspects(db) == []

    def test_mark_duplicate_does_not_flag(self, db):
        small_network(db)
        api.add_node("p3", "Same as p2", db_path=db)
        api.mark_duplicate("p2", "p3", db_path=db)
        assert suspects(db) == []

    def test_sync_agent_rewrite_flags(self, tmp_path, db):
        beliefs = (
            "## Beliefs\n\n"
            "### alpha-fact [IN] OBSERVATION\n"
            "Alpha is the first letter\n\n"
            "### beta-depends-alpha [IN] DERIVED\n"
            "Beta follows alpha\n"
            "- Depends on: alpha-fact\n"
        )
        p = tmp_path / "beliefs.md"
        p.write_text(beliefs)
        api.import_agent("remote", str(p), db_path=db)
        assert suspects(db) == []
        before = truth_values(db)

        p.write_text(beliefs.replace("Alpha is the first letter",
                                     "Alpha is the first letter of the alphabet"))
        api.sync_agent("remote", str(p), db_path=db)

        assert suspects(db) == [("remote:beta-depends-alpha", 0, "remote:alpha-fact")]
        assert truth_values(db) == before

    def test_dedup_rewrite_carries_fingerprint(self):
        net = Network()
        net.add_node("dup", "The sky is blue")
        net.add_node("canon", "The sky appears blue in daylight")
        net.add_node("d", "Blue light scatters", justifications=[
            Justification(type="SL", antecedents=["dup"]),
        ])
        api._rewrite_dependents(net, "dup", "canon")
        found = net.suspect_links()
        assert [(s["node_id"], s["link_id"]) for s in found] == [("d", "canon")]
        assert found[0]["old_hash"] == compute_text_hash("The sky is blue")


class TestRoundTrip:

    def test_export_import_keeps_fingerprints(self, db, tmp_path):
        small_network(db)
        rewrite_text(db, "p1", "Water boils at 100 C at standard pressure")
        exported = api.export_network(db_path=db)
        assert exported["nodes"]["d1"]["justifications"][0]["link_hashes"]["p1"] == \
            compute_text_hash("Water boils at 100 C at sea level")

        f = tmp_path / "network.json"
        f.write_text(json.dumps(exported))
        db2 = str(tmp_path / "copy.db")
        api.init_db(db_path=db2)
        api.import_json(str(f), db_path=db2)

        again = api.export_network(db_path=db2)
        for nid, ndata in exported["nodes"].items():
            assert [j["link_hashes"] for j in again["nodes"][nid]["justifications"]] == \
                [j["link_hashes"] for j in ndata["justifications"]]
        assert suspects(db2) == [("d1", 0, "p1")]

    def test_old_export_imports_without_flag(self, db, tmp_path):
        small_network(db)
        exported = api.export_network(db_path=db)
        for ndata in exported["nodes"].values():
            for j in ndata["justifications"]:
                j.pop("link_hashes", None)
        f = tmp_path / "old.json"
        f.write_text(json.dumps(exported))
        db2 = str(tmp_path / "copy.db")
        api.init_db(db_path=db2)
        api.import_json(str(f), db_path=db2)

        result = api.check_links(db_path=db2)
        assert result["suspect"] == []
        assert result["unstamped"] == 0
        rewrite_text(db2, "p2", "The kettle is on the coast")
        assert suspects(db2) == [("d1", 0, "p2"), ("d2", 0, "p2")]

    def test_import_stamps_forward_reference(self, tmp_path):
        data = {"nodes": {
            "a": {"text": "A rests on b", "truth_value": "IN",
                  "justifications": [{"type": "SL", "antecedents": ["b"], "outlist": []}]},
            "b": {"text": "B rests on a", "truth_value": "IN",
                  "justifications": [{"type": "SL", "antecedents": ["a"], "outlist": []}]},
        }}
        f = tmp_path / "cycle.json"
        f.write_text(json.dumps(data))
        db2 = str(tmp_path / "cycle.db")
        api.init_db(db_path=db2)
        api.import_json(str(f), db_path=db2)
        assert api.check_links(db_path=db2)["unstamped"] == 0

    def test_merge_of_own_export_reports_no_conflict(self, db, tmp_path):
        """A current export carries link_hashes; merge must not count them."""
        small_network(db)
        rewrite_text(db, "p1", "Water boils at 100 C at standard pressure")
        api.review_link("d1", db_path=db)
        exported = api.export_network(db_path=db)
        assert exported["nodes"]["d1"]["justifications"][0]["link_hashes"]
        f = tmp_path / "theirs.json"
        f.write_text(json.dumps(exported))
        result = api.merge_networks(str(f), strategy="ours", dry_run=True, db_path=db)
        assert result["conflicts"] == 0


class TestOldStore:

    def _make_old_store(self, db):
        small_network(db)
        api.clear_network_cache(db)
        conn = sqlite3.connect(db)
        conn.execute("ALTER TABLE justifications DROP COLUMN link_hashes_json")
        conn.commit()
        conn.close()

    def test_old_store_reads_without_flag_and_is_stamped(self, db):
        self._make_old_store(db)
        result = api.check_links(db_path=db)
        assert result["suspect"] == []
        assert result["unstamped"] == 3

        rewrite_text(db, "p1", "Water boils at 100 C at standard pressure")
        assert suspects(db) == []  # no fingerprint, nothing to compare

        stamped = api.stamp_links(db_path=db)
        assert stamped["stamped"] == 3
        assert api.check_links(db_path=db)["unstamped"] == 0

        rewrite_text(db, "p1", "Water boils at 99.97 C at standard pressure")
        assert suspects(db) == [("d1", 0, "p1")]

    def test_import_does_not_stamp_existing_nodes(self, db, tmp_path):
        self._make_old_store(db)
        f = tmp_path / "other.json"
        f.write_text(json.dumps({"nodes": {
            "d1": {"text": "other", "truth_value": "IN", "justifications": []},
            "x": {"text": "new node", "truth_value": "IN",
                  "justifications": [{"type": "SL", "antecedents": ["p1"], "outlist": []}]},
        }}))
        api.import_json(str(f), db_path=db)
        assert api.check_links(db_path=db)["unstamped"] == 3

    def test_stamp_never_clears_a_suspect(self, db):
        small_network(db)
        rewrite_text(db, "p1", "Water boils at 100 C at standard pressure")
        assert api.stamp_links(db_path=db)["stamped"] == 0
        assert suspects(db) == [("d1", 0, "p1")]


class TestPostgresRefused:
    """Fingerprints are SQLite only: a PostgreSQL caller is refused, never
    served from a SQLite file."""

    @pytest.mark.parametrize("call", [
        lambda db: api.check_links(db_path=db, pg_conninfo="postgresql://x", domain_id="d"),
        lambda db: api.review_link("d1", db_path=db, pg_conninfo="postgresql://x", domain_id="d"),
        lambda db: api.stamp_links(db_path=db, pg_conninfo="postgresql://x", domain_id="d"),
        lambda db: api.stamp_links(db_path=db, from_export="missing.json",
                                   pg_conninfo="postgresql://x", domain_id="d"),
    ], ids=["check_links", "review_link", "stamp_links", "stamp_links_from"])
    def test_pg_not_supported(self, db, call, tmp_path, monkeypatch):
        small_network(db)
        rewrite_text(db, "p1", "Water boils at 100 C at standard pressure")
        monkeypatch.chdir(tmp_path)
        api.clear_network_cache(db)
        before = Path(db).read_bytes()
        with pytest.raises(NotImplementedError, match="PostgreSQL"):
            call(db)
        assert Path(db).read_bytes() == before
        assert suspects(db) == [("d1", 0, "p1")]


class TestCli:

    def test_check_links_exit_status(self, db):
        small_network(db)
        out, err, code = run_cli("check-links", db_path=db)
        assert code == 0
        rewrite_text(db, "p1", "Water boils at 100 C at standard pressure")
        out, err, code = run_cli("check-links", db_path=db)
        assert code == 1
        assert "SUSPECT" in out and "d1" in out and "p1" in out

    def test_review_link_command(self, db):
        small_network(db)
        rewrite_text(db, "p1", "Water boils at 100 C at standard pressure")
        out, err, code = run_cli("review-link", "d1", db_path=db)
        assert code == 0
        assert "p1" in out
        out, err, code = run_cli("check-links", db_path=db)
        assert code == 0

    def test_review_link_index(self, db):
        small_network(db)
        api.add_justification("d1", sl="p1", db_path=db)
        rewrite_text(db, "p1", "Water boils at 100 C at standard pressure")
        out, err, code = run_cli("review-link", "d1", "--index", "0", db_path=db)
        assert code == 0
        assert suspects(db) == [("d1", 1, "p1")]

    def test_stamp_links_command(self, db):
        small_network(db)
        out, err, code = run_cli("stamp-links", db_path=db)
        assert code == 0
        assert "0" in out

    def test_show_and_explain_print_suspect(self, db):
        small_network(db)
        out, _, _ = run_cli("show", "d1", db_path=db)
        assert "suspect" not in out.lower()
        rewrite_text(db, "p1", "Water boils at 100 C at standard pressure")
        out, _, _ = run_cli("show", "d1", db_path=db)
        assert "suspect: p1" in out
        out, _, _ = run_cli("explain", "d1", db_path=db)
        assert "suspect: p1" in out


SYNC_BELIEFS = (
    "## Beliefs\n\n"
    "### alpha-fact [IN] OBSERVATION\n"
    "{alpha}\n\n"
    "### gamma-fact [IN] OBSERVATION\n"
    "Gamma is the third letter\n\n"
    "### beta-depends-alpha [IN] DERIVED\n"
    "Beta follows alpha\n"
    "- Depends on: {deps}\n"
)


class TestSyncCarry:
    """A fingerprint is replaced only by review-link, whatever sync replaces."""

    def _sync(self, tmp_path, db, alpha, deps):
        p = tmp_path / "beliefs.md"
        p.write_text(SYNC_BELIEFS.format(alpha=alpha, deps=deps))
        api.sync_agent("remote", str(p), db_path=db)

    def _import(self, tmp_path, db):
        p = tmp_path / "beliefs.md"
        p.write_text(SYNC_BELIEFS.format(alpha="Alpha is first", deps="alpha-fact"))
        api.import_agent("remote", str(p), db_path=db)

    def test_later_structure_change_keeps_unreviewed_flag(self, tmp_path, db):
        self._import(tmp_path, db)
        self._sync(tmp_path, db, "Alpha is not first", "alpha-fact")
        flagged = [("remote:beta-depends-alpha", 0, "remote:alpha-fact")]
        assert suspects(db) == flagged
        self._sync(tmp_path, db, "Alpha is not first", "alpha-fact, gamma-fact")
        assert suspects(db) == flagged

    def test_rewrite_and_structure_change_in_one_sync_flags(self, tmp_path, db):
        self._import(tmp_path, db)
        before = truth_values(db)
        self._sync(tmp_path, db, "Alpha is not first", "alpha-fact, gamma-fact")
        assert suspects(db) == [("remote:beta-depends-alpha", 0, "remote:alpha-fact")]
        assert truth_values(db) == before

    def test_replacement_stamps_new_links(self, tmp_path, db):
        self._import(tmp_path, db)
        self._sync(tmp_path, db, "Alpha is first", "alpha-fact, gamma-fact")
        result = api.check_links(db_path=db)
        assert result["suspect"] == []
        assert result["unstamped"] == 0

    def test_review_then_structure_change_stays_clear(self, tmp_path, db):
        self._import(tmp_path, db)
        self._sync(tmp_path, db, "Alpha is not first", "alpha-fact")
        api.review_link("remote:beta-depends-alpha", db_path=db)
        self._sync(tmp_path, db, "Alpha is not first", "alpha-fact, gamma-fact")
        assert suspects(db) == []


def test_carry_prefers_flagging_fingerprint_when_old_disagree():
    """d's j0 was reviewed after p changed, j1 was not: replacing the list
    must keep p's flag."""
    net = Network()
    net.add_node("p", "premise v1")
    net.add_node("q", "other premise")
    net.add_node("d", "derived", justifications=[
        Justification(type="SL", antecedents=["p"]),
        Justification(type="SL", antecedents=["p", "q"]),
    ])
    net.nodes["p"].text = "premise v2"
    net.review_links("d", index=0)
    assert [(s["index"], s["link_id"]) for s in net.suspect_links()] == [(1, "p")]
    _update_node_justifications(net, "d", [Justification(type="SL", antecedents=["p"])])
    assert [(s["index"], s["link_id"]) for s in net.suspect_links()] == [(0, "p")]


class TestMergeCarry:

    def _theirs_old_format(self, db, tmp_path, pid, did):
        exp = api.export_network(db_path=db)
        for nd in exp["nodes"].values():
            for j in nd["justifications"]:
                j.pop("link_hashes", None)
        exp["nodes"][pid]["text"] = "premise v2"
        exp["nodes"][did]["metadata"] = {"note": "theirs"}
        f = tmp_path / "theirs.json"
        f.write_text(json.dumps(exp))
        return str(f)

    @pytest.mark.parametrize("pid,did", [("a-premise", "z-derived"),
                                         ("z-premise", "a-derived")])
    def test_old_export_theirs_flags_in_either_id_order(self, db, tmp_path, pid, did):
        api.add_node(pid, "premise v1", db_path=db)
        api.add_node(did, "derived", sl=pid, db_path=db)
        f = self._theirs_old_format(db, tmp_path, pid, did)
        api.merge_networks(f, strategy="theirs", db_path=db)
        assert suspects(db) == [(did, 0, pid)]

    def test_old_export_theirs_keeps_local_flag(self, db, tmp_path):
        api.add_node("p", "premise v1", db_path=db)
        api.add_node("d", "derived", sl="p", db_path=db)
        f = self._theirs_old_format(db, tmp_path, "p", "d")
        rewrite_text(db, "p", "premise v2")
        assert suspects(db) == [("d", 0, "p")]
        api.merge_networks(f, strategy="theirs", db_path=db)
        assert suspects(db) == [("d", 0, "p")]

    def test_theirs_fingerprint_does_not_clear_ours_flag(self, db, tmp_path):
        """An export cannot tell a review from a stamp: a flag stays."""
        api.add_node("p", "premise v1", db_path=db)
        api.add_node("d", "derived", sl="p", db_path=db)
        rewrite_text(db, "p", "premise v2")
        exp = api.export_network(db_path=db)
        exp["nodes"]["d"]["justifications"][0]["link_hashes"] = {
            "p": compute_text_hash("premise v2")}
        exp["nodes"]["d"]["metadata"] = {"note": "theirs"}
        f = tmp_path / "theirs.json"
        f.write_text(json.dumps(exp))
        assert suspects(db) == [("d", 0, "p")]
        api.merge_networks(str(f), strategy="theirs", db_path=db)
        assert suspects(db) == [("d", 0, "p")]

    def test_theirs_flag_taken_when_ours_unstamped(self, db, tmp_path):
        """theirs recorded a fingerprint ours never had; theirs' flag arrives."""
        api.add_node("p", "premise v2", db_path=db)
        api.add_node("d", "derived", sl="p", db_path=db)
        exp = api.export_network(db_path=db)
        exp["nodes"]["d"]["justifications"][0]["link_hashes"] = {
            "p": compute_text_hash("premise v1")}
        exp["nodes"]["d"]["metadata"] = {"note": "theirs"}
        f = tmp_path / "theirs.json"
        f.write_text(json.dumps(exp))
        api.clear_network_cache(db)
        conn = sqlite3.connect(db)
        conn.execute("UPDATE justifications SET link_hashes_json = '{}'")
        conn.commit()
        conn.close()
        assert api.check_links(db_path=db)["unstamped"] == 1
        api.merge_networks(str(f), strategy="theirs", db_path=db)
        assert suspects(db) == [("d", 0, "p")]

    @pytest.mark.parametrize("strategy,a_text", [("theirs", "premise v2"),
                                                 ("ours", "premise v1")])
    def test_old_export_added_nodes_are_stamped(self, db, tmp_path, strategy, a_text):
        """Nodes merge adds from an export without fingerprints are stamped
        after every node and text change of the merge, as import_json does:
        forward references resolve and a premise text the merge changes
        raises no flag on a link theirs wrote against that text."""
        api.add_node("a", "premise v1", db_path=db)
        theirs = {"nodes": {
            "a": {"text": "premise v2", "truth_value": "IN", "justifications": []},
            "x": {"text": "x rests on a", "truth_value": "IN",
                  "justifications": [{"type": "SL", "antecedents": ["a"], "outlist": []}]},
            "c1": {"text": "c1 rests on c2", "truth_value": "IN",
                   "justifications": [{"type": "SL", "antecedents": ["c2"], "outlist": []}]},
            "c2": {"text": "c2 rests on c1", "truth_value": "IN",
                   "justifications": [{"type": "SL", "antecedents": ["c1"], "outlist": []}]},
        }}
        f = tmp_path / "theirs.json"
        f.write_text(json.dumps(theirs))
        result = api.merge_networks(str(f), strategy=strategy, db_path=db)
        assert result["added"] == 3

        checked = api.check_links(db_path=db)
        assert checked["suspect"] == []
        assert checked["unstamped"] == 0
        out, _, code = run_cli("check-links", db_path=db)
        assert code == 0
        assert "Unstamped" not in out
        exported = api.export_network(db_path=db)["nodes"]
        assert exported["x"]["justifications"][0]["link_hashes"] == {
            "a": compute_text_hash(a_text)}
        assert exported["c1"]["justifications"][0]["link_hashes"] == {
            "c2": compute_text_hash("c2 rests on c1")}

        rewrite_text(db, "a", "premise v3")
        assert suspects(db) == [("x", 0, "a")]


class TestMergeFirstStamp:
    """A link that has a fingerprint in neither store is stamped against
    the text its target has when the merge is done; a flag stands."""

    def _theirs(self, db, tmp_path, edit):
        exp = api.export_network(db_path=db)
        edit(exp["nodes"])
        f = tmp_path / "theirs.json"
        f.write_text(json.dumps(exp))
        return str(f)

    def test_node_added_from_an_old_export_is_not_flagged(self, db, tmp_path):
        api.add_node("a", "A as ours has it", db_path=db)

        def edit(nodes):
            nodes["a"]["text"] = "A reworded"
            nodes["n"] = {"text": "N rests on the reworded A", "truth_value": "IN",
                          "justifications": [{"type": "SL", "antecedents": ["a"],
                                              "outlist": [], "label": ""}]}
        f = self._theirs(db, tmp_path, edit)
        api.merge_networks(f, strategy="theirs", db_path=db)
        assert suspects(db) == []
        assert api.check_links(db_path=db)["unstamped"] == 0
        rewrite_text(db, "a", "A reworded again")
        assert suspects(db) == [("n", 0, "a")]

    def test_flag_theirs_holds_on_another_link_of_the_added_node_stands(
            self, db, tmp_path):
        api.add_node("a", "A as ours has it", db_path=db)
        api.add_node("b", "B now", db_path=db)

        def edit(nodes):
            nodes["a"]["text"] = "A reworded"
            nodes["n"] = {"text": "N", "truth_value": "IN",
                          "justifications": [{"type": "SL", "antecedents": ["a", "b"],
                                              "outlist": [], "label": "",
                                              "link_hashes": {"b": compute_text_hash("B before")}}]}
        f = self._theirs(db, tmp_path, edit)
        api.merge_networks(f, strategy="theirs", db_path=db)
        assert suspects(db) == [("n", 0, "b")]

    def test_flag_ours_holds_on_another_link_of_a_kept_node_stands(self, db, tmp_path):
        api.add_node("a", "A as ours has it", db_path=db)
        api.add_node("p", "P v1", db_path=db)
        api.add_node("d", "D", sl="p", db_path=db)
        rewrite_text(db, "p", "P v2")
        assert suspects(db) == [("d", 0, "p")]

        def edit(nodes):
            nodes["a"]["text"] = "A reworded"
            nodes["d"]["justifications"] = [{"type": "SL", "antecedents": ["p", "a"],
                                             "outlist": [], "label": ""}]
        f = self._theirs(db, tmp_path, edit)
        api.merge_networks(f, strategy="theirs", db_path=db)
        assert suspects(db) == [("d", 0, "p")]


class TestDefeaterLinks:

    def test_defeat_justification_stamps_defeater(self, db):
        small_network(db)
        r = api.defeat_justification("d2", 0, "the inference is invalid", db_path=db)
        assert api.check_links(db_path=db)["unstamped"] == 0
        rewrite_text(db, r["defeater_id"], "a different objection")
        assert suspects(db) == [("d2", 0, r["defeater_id"])]

    def test_defeat_with_scope_stamps_defeater(self, db):
        small_network(db)
        r = api.defeat_with_scope(
            "d2", 0,
            scope_findings=[{"antecedent": "p2", "establishes": "X",
                             "does_not_establish": "Y"}],
            missing_property="Y", db_path=db)
        assert api.check_links(db_path=db)["unstamped"] == 0
        rewrite_text(db, r["defeater_id"], "a different scope objection")
        assert ("d2", 0, r["defeater_id"]) in suspects(db)

    def test_migrate_defeaters_stamps_defeater(self, db):
        small_network(db)
        api.retract_node("d2", reason="Invalid reasoning", db_path=db)
        r = api.migrate_retract_to_defeaters(dry_run=False, db_path=db)
        did = r["migrated"][0]["defeater_id"]
        assert api.check_links(db_path=db)["unstamped"] == 0
        rewrite_text(db, did, "a different reason")
        assert suspects(db) == [("d2", 0, did)]

    def test_supersede_stamps_outlist_link(self, db):
        small_network(db)
        r = api.supersede_with_text("p1", "Water boils at 100 C at 1 atm", db_path=db)
        assert api.check_links(db_path=db)["unstamped"] == 0
        rewrite_text(db, r["new_id"], "Water boils at 100 C at one atmosphere")
        assert suspects(db) == [("p1", 0, r["new_id"])]


def build(db_path, p_text, d_text, gone, d_sl="p,q"):
    api.init_db(db_path=db_path)
    api.add_node("p", p_text, db_path=db_path)
    api.add_node("q", "q is stable", db_path=db_path)
    api.add_node("d", d_text, sl=d_sl, db_path=db_path)
    api.add_node("e", "e rests on q only", sl="q", db_path=db_path)
    api.add_node("f", "f rests on p, f text unchanged", sl="p", db_path=db_path)
    if gone:
        api.add_node("gone", "removed in build 2", db_path=db_path)


class TestStampFrom:
    """stamp-links --from OLD_EXPORT for stores rebuilt from scratch."""

    def _builds(self, tmp_path, d_sl="p,q", strip=False):
        b1 = str(tmp_path / "b1.db")
        build(b1, "p says one", "d derived from p and q", gone=True)
        exp = api.export_network(db_path=b1)
        if strip:
            for nd in exp["nodes"].values():
                for j in nd["justifications"]:
                    j.pop("link_hashes", None)
        old = tmp_path / "b1.json"
        old.write_text(json.dumps(exp))
        b2 = str(tmp_path / "b2.db")
        build(b2, "p says two", "d derived from p and q, reworded", gone=False, d_sl=d_sl)
        return b2, str(old)

    def test_changed_premise_flags_d_and_f_not_e(self, tmp_path):
        b2, old = self._builds(tmp_path)
        assert suspects(b2) == []
        out, err, code = run_cli("stamp-links", "--from", old, db_path=b2)
        assert code == 0, err
        assert "carried 2" in out
        assert "no equal 0" in out
        assert "gone 1" in out
        assert suspects(b2) == [("d", 0, "p"), ("f", 0, "p")]
        out, _, code = run_cli("check-links", db_path=b2)
        assert code == 1
        api.review_link("d", db_path=b2)
        api.review_link("f", db_path=b2)
        assert suspects(b2) == []

    def test_changed_structure_is_not_carried(self, tmp_path):
        b2, old = self._builds(tmp_path, d_sl="p")
        result = api.stamp_links(db_path=b2, from_export=old)
        assert result["no_equal"] == 1
        assert suspects(b2) == [("f", 0, "p")]

    def test_old_export_without_fingerprints_carries_nothing(self, tmp_path):
        b2, old = self._builds(tmp_path, strip=True)
        out, err, code = run_cli("stamp-links", "--from", old, db_path=b2)
        assert code == 0
        assert "carried 0" in out
        assert "no link fingerprints" in out
        assert suspects(b2) == []

    def test_second_run_is_idempotent(self, tmp_path):
        b2, old = self._builds(tmp_path)
        api.stamp_links(db_path=b2, from_export=old)
        first = api.export_network(db_path=b2)["nodes"]
        again = api.stamp_links(db_path=b2, from_export=old)
        assert again["carried"] == 0
        assert api.export_network(db_path=b2)["nodes"] == first
        assert suspects(b2) == [("d", 0, "p"), ("f", 0, "p")]

    def test_never_clears_a_suspect(self, tmp_path):
        b2, old = self._builds(tmp_path)
        old_data = json.loads(Path(old).read_text())
        # a later export recorded e's link to q against q's current text
        rewrite_text(b2, "q", "q changed after build")
        assert ("e", 0, "q") in suspects(b2)
        old_data["nodes"]["q"]["text"] = "q changed after build"
        old_data["nodes"]["e"]["justifications"][0]["link_hashes"] = {
            "q": compute_text_hash("q changed after build")}
        Path(old).write_text(json.dumps(old_data))
        api.stamp_links(db_path=b2, from_export=old)
        assert ("e", 0, "q") in suspects(b2)

    def test_truth_values_unchanged(self, tmp_path):
        b2, old = self._builds(tmp_path)
        before = truth_values(b2)
        api.stamp_links(db_path=b2, from_export=old)
        assert truth_values(b2) == before

    def test_reordered_antecedents_are_carried(self, tmp_path):
        b2, old = self._builds(tmp_path, d_sl="q,p")
        result = api.stamp_links(db_path=b2, from_export=old)
        assert result["no_equal"] == 0
        assert suspects(b2) == [("d", 0, "p"), ("f", 0, "p")]

    def test_duplicate_old_justifications_keep_the_flag(self, tmp_path):
        """old d has two equal justifications, j0 reviewed, j1 not."""
        b1 = str(tmp_path / "b1.db")
        api.init_db(db_path=b1)
        api.add_node("p", "p says one", db_path=b1)
        api.add_node("d", "derived", sl="p", db_path=b1)
        api.add_justification("d", sl="p", db_path=b1)
        rewrite_text(b1, "p", "p says two")
        api.review_link("d", index=0, db_path=b1)
        assert suspects(b1) == [("d", 1, "p")]
        old = tmp_path / "b1.json"
        old.write_text(json.dumps(api.export_network(db_path=b1)))
        b2 = str(tmp_path / "b2.db")
        api.init_db(db_path=b2)
        api.add_node("p", "p says two", db_path=b2)
        api.add_node("d", "derived", sl="p", db_path=b2)
        api.stamp_links(db_path=b2, from_export=str(old))
        assert suspects(b2) == [("d", 0, "p")]

    @pytest.mark.parametrize("content", [
        "{not json",
        "[1, 2]",
        '{"nodes": [1]}',
        '{"nodes": {"d": {"justifications": ["SL p"]}}}',
        '{"nodes": {"d": "text"}}',
        '{"nodes": {"d": {"justifications": [{"type": "SL", "antecedents": ["p"], '
        '"link_hashes": ["x"]}]}}}',
    ])
    def test_malformed_export_is_one_error_line(self, tmp_path, content):
        b2, _ = self._builds(tmp_path)
        bad = tmp_path / "bad.json"
        bad.write_text(content)
        # a save would overwrite this sentinel with the current time
        api.clear_network_cache(b2)
        conn = sqlite3.connect(b2)
        conn.execute("UPDATE network_meta SET value = 'sentinel' WHERE key = 'updated_at'")
        conn.commit()
        conn.close()
        before = api.export_network(db_path=b2)["nodes"]
        out, err, code = run_cli("stamp-links", "--from", str(bad), db_path=b2)
        assert code == 1
        assert "Traceback" not in err
        assert len(err.strip().splitlines()) == 1
        assert "not a reasons export" in err
        conn = sqlite3.connect(b2)
        stamp = conn.execute(
            "SELECT value FROM network_meta WHERE key = 'updated_at'").fetchone()[0]
        conn.close()
        assert stamp == "sentinel"
        assert api.export_network(db_path=b2)["nodes"] == before


STAMP_FROM_SCRIPT = r"""
import json, sys
from reasons import api
old, db = sys.argv[1], sys.argv[2]
api.init_db(db_path=db)
for i in range(10):
    api.add_node(f"p{i}", f"premise {i} v2" if i % 3 == 0 else f"premise {i}", db_path=db)
for i in range(10):
    api.add_node(f"d{i}", f"derived {i}", sl=f"p{i},p{(i * 7) % 10}", db_path=db)
r = api.stamp_links(db_path=db, from_export=old)
print(json.dumps([r, api.check_links(db_path=db)["suspect"],
                  api.export_network(db_path=db)["nodes"]], sort_keys=True))
"""


def test_stamp_from_independent_of_hash_seed(tmp_path):
    b1 = str(tmp_path / "old.db")
    api.init_db(db_path=b1)
    for i in range(10):
        api.add_node(f"p{i}", f"premise {i}", db_path=b1)
    for i in range(10):
        api.add_node(f"d{i}", f"derived {i}", sl=f"p{i},p{(i * 7) % 10}", db_path=b1)
    old = tmp_path / "old.json"
    old.write_text(json.dumps(api.export_network(db_path=b1)))
    outputs = []
    for seed in ("0", "1"):
        proc = subprocess.run(
            [sys.executable, "-c", STAMP_FROM_SCRIPT, str(old),
             str(tmp_path / f"new{seed}.db")],
            capture_output=True, text=True, check=True,
            env={"PYTHONHASHSEED": seed, "PATH": "",
                 "PYTHONPATH": str(Path(api.__file__).resolve().parent.parent)},
        )
        r, found, nodes = json.loads(proc.stdout)
        for nd in nodes.values():
            for k in ("created_at", "updated_at"):
                nd.pop(k, None)
        outputs.append((r, found, nodes))
    assert outputs[0] == outputs[1]
    assert outputs[0][0]["carried"] > 0
    assert len(outputs[0][1]) > 1


DETERMINISM_SCRIPT = r"""
import json, sys
from reasons import api
from reasons.storage import Storage
db = sys.argv[1]
api.init_db(db_path=db)
names = [f"p{i}" for i in range(12)]
for n in names:
    api.add_node(n, f"premise {n}", db_path=db)
for i in range(12):
    ants = ",".join(names[j] for j in range(12) if (i * 7 + j * 3) % 5 == 0)
    api.add_node(f"d{i}", f"derived {i}", sl=ants or names[i], db_path=db)
store = Storage(db)
net = store.load()
for n in names[::2]:
    net.nodes[n].text = net.nodes[n].text + " amended"
store.save(net)
store.close()
api.clear_network_cache(db)
print(json.dumps(api.check_links(db_path=db)["suspect"]))
"""


def test_listing_order_independent_of_hash_seed(tmp_path):
    outputs = []
    for seed in ("0", "1"):
        db_path = str(tmp_path / f"seed{seed}.db")
        proc = subprocess.run(
            [sys.executable, "-c", DETERMINISM_SCRIPT, db_path],
            capture_output=True, text=True, check=True,
            env={"PYTHONHASHSEED": seed, "PATH": "",
                 "PYTHONPATH": str(Path(api.__file__).resolve().parent.parent)},
        )
        outputs.append(json.loads(proc.stdout))
    assert outputs[0] == outputs[1]
    assert len(outputs[0]) > 1
    keys = [(s["node_id"], s["index"]) for s in outputs[0]]
    assert keys == sorted(keys)


def _oracle_suspects(written, texts):
    """Independent model: a link is suspect iff the text it was written
    against differs from the node's current text."""
    out = []
    for nid in sorted(written):
        for idx, links in enumerate(written[nid]):
            for link_id, text_then in links:
                if texts[link_id] != text_then:
                    out.append((nid, idx, link_id))
    return out


@pytest.mark.parametrize("seed", range(40))
def test_property_against_oracle(seed, tmp_path):
    rng = random.Random(seed)
    net = Network()
    texts: dict[str, str] = {}
    written: dict[str, list[list[tuple[str, str]]]] = {}
    pool = ["alpha", "beta", "gamma", "delta"]

    def new_links(candidates):
        k = rng.randint(1, min(3, len(candidates)))
        chosen = rng.sample(candidates, k)
        split = rng.randint(0, len(chosen))
        return chosen[:split], chosen[split:]

    for step in range(30):
        ids = sorted(texts)
        op = rng.choice(["premise", "derived", "justify", "rewrite", "review",
                         "replace"]
                        if ids else ["premise"])
        if op == "premise":
            nid = f"n{step}"
            texts[nid] = rng.choice(pool)
            net.add_node(nid, texts[nid])
        elif op == "derived":
            nid = f"n{step}"
            ants, outs = new_links(ids)
            texts[nid] = rng.choice(pool)
            net.add_node(nid, texts[nid], justifications=[
                Justification(type="SL", antecedents=ants, outlist=outs)])
            written[nid] = [[(x, texts[x]) for x in ants + outs]]
        elif op == "justify":
            nid = rng.choice(ids)
            others = [x for x in ids if x != nid]
            if not others:
                continue
            ants, outs = new_links(others)
            net.add_justification(nid, Justification(
                type="SL", antecedents=ants, outlist=outs))
            written.setdefault(nid, []).append([(x, texts[x]) for x in ants + outs])
        elif op == "rewrite":
            nid = rng.choice(ids)
            texts[nid] = rng.choice(pool)
            net.nodes[nid].text = texts[nid]
        elif op == "review" and written:
            nid = rng.choice(sorted(written))
            net.review_links(nid)
            written[nid] = [[(x, texts[x]) for x, _ in links] for links in written[nid]]
        elif op == "replace" and written:
            # sync-agent replacing a node's justification list with new objects
            nid = rng.choice(sorted(written))
            others = [x for x in ids if x != nid]
            new_list, new_written = [], []
            for links in written[nid]:
                if rng.random() < 0.5:
                    ants, outs = new_links(others)
                else:
                    j = net.nodes[nid].justifications[len(new_list)]
                    ants, outs = list(j.antecedents), list(j.outlist)
                new_list.append(Justification(type="SL", antecedents=ants, outlist=outs))
                new_written.append(ants + outs)
            held = {}
            for links in written[nid]:
                for x, then in links:
                    if x not in held or (held[x] == texts[x] and then != texts[x]):
                        held[x] = then
            _update_node_justifications(net, nid, new_list)
            written[nid] = [[(x, held.get(x, texts[x])) for x in links]
                            for links in new_written]

    truth_before = {nid: n.truth_value for nid, n in net.nodes.items()}
    got = [(s["node_id"], s["index"], s["link_id"]) for s in net.suspect_links()]
    assert got == _oracle_suspects(written, texts)
    assert {nid: n.truth_value for nid, n in net.nodes.items()} == truth_before

    db_path = str(tmp_path / "prop.db")
    store = Storage(db_path)
    store.save(net)
    loaded = store.load()
    store.close()
    assert [(s["node_id"], s["index"], s["link_id"]) for s in loaded.suspect_links()] == got
