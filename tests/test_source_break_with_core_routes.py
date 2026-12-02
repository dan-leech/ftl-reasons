"""The source-break commands on the routes the core fixes rewrote.

check-sources --retract retracts through Network.retract and review-source
--accept restores through Network.restore. The core fixes rewrote how a
retraction is written (the mark with its time), cleared and settled, how
export records it and how import-json and merge read it. These tests hold
the two together: a restore leaves what an assert leaves, and a break
comes back from an export retracted and still restorable.
"""

import json
import subprocess

import pytest

from reasons import Justification, api, model_calls
from reasons.network import Network
from tests.test_cli import run_cli
from tests.test_source_break import GUIDE, _commit, _edit, _git, _premise, _tv, _write

REFUSAL_MESSAGE = "model calls are refused"
QUOTED = "The guide says «The cache is flushed on every write.»"
LENIENT = "The parser accepts lenient mode input."
GROUND_KEYS = ("pinned_lines", "pinned_lines_hash", "pinned_sha", "quotations_seen")
VERDICTS = ("broken", "moved", "drifted", "unresolved", "file_changed", "unverified")


@pytest.fixture(autouse=True)
def no_switch_in_env(monkeypatch):
    monkeypatch.delenv(model_calls.NO_MODEL_ENV, raising=False)
    monkeypatch.delenv("REASONS_PG_CONNINFO", raising=False)


def _identity(repo):
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test")


@pytest.fixture
def origin(tmp_path):
    """A git repository with guide.md committed, and no store yet; stores
    and exports written into a checkout are not part of its history."""
    repo = tmp_path / "origin"
    repo.mkdir()
    _git(repo, "init", "-q")
    _identity(repo)
    _write(repo / ".gitignore", ["*.db*", "*.json"])
    _write(repo / "guide.md", GUIDE)
    _commit(repo, "init")
    return repo


def clone_of(origin, name):
    """Another checkout of the same history: a receiving store's own repository."""
    path = origin.parent / name
    subprocess.run(["git", "clone", "-q", str(origin), str(path)],
                   capture_output=True, check=True)
    _identity(path)
    return path


def store_in(repo, name="reasons.db"):
    db = str(repo / name)
    api.init_db(db_path=db)
    return db


def grounded_store(repo):
    """strict (pinned to 3-4) and cache (pinned to 7, its quotation recorded)."""
    db = store_in(repo)
    _premise(db, "strict", "The parser is strict", 3, 4)
    _premise(db, "cache", QUOTED, 7, 7)
    api.record_quotes("cache", db_path=db)
    return db


def export_of(db, path):
    path.write_text(json.dumps(api.export_network(db_path=db)))
    return str(path)


def ground(db, node_id):
    """What a node rests on, as the store holds it."""
    node = api.export_network(db_path=db)["nodes"][node_id]
    held = {"source": node["source"], "source_hash": node["source_hash"]}
    held.update({key: node["metadata"].get(key) for key in GROUND_KEYS})
    return held


def judged(db):
    """The verdict lists of check-sources, by node id, and the count judged."""
    result = api.check_sources(db_path=db)
    verdicts = {kind: [v["node_id"] for v in result[kind]] for kind in VERDICTS}
    verdicts["checked"] = result["checked"]
    return verdicts


def retraction(db):
    """(value, mark, time) of every node, read from an export."""
    nodes = api.export_network(db_path=db)["nodes"]
    return {nid: (nd["truth_value"], nd["retracted"], nd["retracted_at"])
            for nid, nd in sorted(nodes.items())}


FRESH = {"broken": [], "moved": [], "drifted": [], "unresolved": [],
         "file_changed": [], "unverified": [], "checked": 2}


# --- A restore leaves what an assert leaves ---


def _sl(antecedents=(), outlist=()):
    return Justification("SL", list(antecedents), list(outlist))


def _chain(net):
    net.add_node("p", "premise")
    net.add_node("d", "derived", justifications=[_sl(["p"])])
    net.add_node("e", "derived from d", justifications=[_sl(["d"])])


def _derived_valid(net):
    net.add_node("q", "premise")
    net.add_node("p", "derived", justifications=[_sl(["q"])])
    net.add_node("d", "rests on p", justifications=[_sl(["p"])])


def _derived_invalid(net):
    net.add_node("q", "premise")
    net.add_node("p", "derived", justifications=[_sl(["q"])])
    net.add_node("d", "rests on p", justifications=[_sl(["p"])])
    net.retract("q")


def _through_an_outlist(net):
    net.add_node("p", "premise")
    net.add_node("r", "premise")
    net.add_node("d", "holds unless p", justifications=[_sl(["r"], ["p"])])


def _paradox_below(net):
    net.add_node("p", "premise")
    net.add_node("x", "holds unless itself, while p holds",
                 justifications=[_sl(["p"], ["x"])])


SHAPES = {
    "a premise with a chain": (_chain, None),
    "a derived node its justification holds": (_derived_valid, None),
    "a derived node its justification does not hold": (_derived_invalid, None),
    "a premise in an outlist": (_through_an_outlist, None),
    "a paradox resting on the node": (_paradox_below, None),
    # An operation between the break and the restore leaves a component
    # without a labelling listed in net.unsettled; the restore of a node it
    # does not rest on must not report it as its own.
    "a paradox added elsewhere meanwhile": (
        _chain, lambda net: net.add_node("x", "holds unless itself",
                                         justifications=[_sl([], ["x"])])),
}


def _snapshot(net):
    return {nid: (n.truth_value, n.supporting_justification,
                  bool(n.metadata.get("_retracted")), bool(n.retracted_at),
                  "retract_token" in n.metadata, bool(n.metadata.get("_unsettled")))
            for nid, n in sorted(net.nodes.items())}


class TestRestoreTakesTheRouteOfAssert:

    @pytest.mark.parametrize("shape", sorted(SHAPES))
    def test_restore_leaves_what_assert_leaves(self, shape):
        build, meanwhile = SHAPES[shape]
        restored, asserted = Network(), Network()
        for net in (restored, asserted):
            build(net)
            net.retract("p", reason="broken", token="t1")
            assert net.nodes["p"].metadata["_retracted"] and net.nodes["p"].retracted_at
            if meanwhile:
                meanwhile(net)
        changed = restored.restore("p", "t1")
        assert changed == asserted.assert_node("p")
        assert _snapshot(restored) == _snapshot(asserted)
        assert (restored.unsettled, restored.undecided) == \
            (asserted.unsettled, asserted.undecided)
        node = restored.nodes["p"]
        assert not node.metadata.get("_retracted") and node.retracted_at == ""
        assert "retract_token" not in node.metadata

    def test_a_paradox_below_the_restored_node_is_reported(self):
        net = Network()
        _paradox_below(net)
        net.retract("p", reason="broken", token="t1")
        assert net.unsettled == []
        net.restore("p", "t1")
        assert net.unsettled == [["x"]]

    def test_restore_with_another_token_touches_nothing(self):
        net = Network()
        _chain(net)
        net.retract("p", reason="broken", token="t1")
        before = _snapshot(net)
        assert net.restore("p", "t2") == []
        assert _snapshot(net) == before


# --- A break travels ---


def broken_store(repo):
    """strict (pinned to 3-4) <- parser-safe; line 3 changed and committed;
    check-sources --retract run from the command line."""
    db = store_in(repo)
    _premise(db, "strict", "The parser is strict", 3, 4)
    _premise(db, "cache", "Writes flush the cache", 7, 7)
    api.add_node("parser-safe", "Bad input cannot reach the core", sl="strict", db_path=db)
    _edit(repo, 3, LENIENT)
    _commit(repo, "lenient")
    out, err, code = run_cli("check-sources", "--retract", db_path=db)
    assert code == 3, err
    assert "Retracted strict" in out
    return db


class TestBreakTravels:

    @pytest.mark.parametrize("route", ["import-json", "merge"])
    def test_a_break_comes_back_retracted_and_restorable(self, route, origin, tmp_path):
        theirs = clone_of(origin, "theirs")
        db = broken_store(origin)
        _git(theirs, "pull", "-q")
        target = store_in(theirs)
        exported = export_of(db, tmp_path / "export.json")
        if route == "import-json":
            api.import_json(exported, db_path=target)
        else:
            api.merge_networks(exported, strategy="theirs", db_path=target)
        assert retraction(target) == retraction(db)
        assert retraction(target)["strict"][:2] == ("OUT", True)
        for key in ("source_break", "retract_token", "retract_reason"):
            assert api.show_node("strict", db_path=target)["metadata"][key] == \
                api.show_node("strict", db_path=db)["metadata"][key]
        assert [r["node_id"] for r in api.awaiting_review(db_path=target)] == ["strict"]
        result = api.review_source("strict", accept=True, reviewer="alice", db_path=target)
        assert result["restored"] is True
        assert retraction(target)["strict"] == ("IN", False, "")
        assert _tv(target, "parser-safe") == "IN"

    def test_a_merge_over_a_node_of_ours_keeps_the_break_restorable(self, origin, tmp_path):
        theirs = clone_of(origin, "theirs")
        db = broken_store(origin)
        _git(theirs, "pull", "-q")
        target = store_in(theirs)
        api.add_node("strict", "The parser is strict", source="guide.md", db_path=target)
        api.add_node("parser-safe", "Bad input cannot reach the core", sl="strict",
                     db_path=target)
        api.merge_networks(export_of(db, tmp_path / "export.json"), strategy="theirs",
                           db_path=target)
        assert retraction(target)["strict"] == retraction(db)["strict"]
        assert _tv(target, "parser-safe") == "OUT"
        result = api.review_source("strict", accept=True, reviewer="alice", db_path=target)
        assert result["restored"] is True
        assert _tv(target, "parser-safe") == "IN"
