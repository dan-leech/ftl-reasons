"""The source-break commands on the routes the core fixes and the refusal rewrote.

check-sources, review-source, pin-lines and record-quotes keep a node's
ground in its source hash and its metadata (the pin, its lines hash and
commit, the quotations seen); check-sources --retract retracts through
Network.retract and review-source --accept restores through
Network.restore. The core fixes rewrote how a retraction is written (the
mark with its time) and settled, how export records it and how
import-json, merge, import-agent and sync-agent read it; the refusal of
model calls gave exit codes 3 and 4 to its own commands, and check-links
uses 3 for unstamped links. These tests hold the two together: a restore
leaves what an assert leaves, a ground survives every import route and is
judged in the receiving store's own repository, a break carries the mark
with its time and comes back from an export still restorable, each
command keeps its own exit codes, and none of the four commands calls a
model, so neither switch refuses them. A command that ends the retraction
a break made (assert, add-justification, convert-to-premise) ends the
break's claim on the node: no token and no record awaiting review remain.
A retraction that arrives from elsewhere after a break (sync-agent, a merge
that takes theirs) is a later retraction, which the review of the break
does not undo.
"""

import json
import sqlite3
import subprocess
import types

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


# --- A ground survives every import route ---


class TestGroundTravels:

    def test_the_source_store_holds_every_field(self, origin):
        db = grounded_store(origin)
        held = ground(db, "cache")
        assert all(held.values()), held
        assert held["pinned_lines"] == "7-7"
        assert held["pinned_sha"] == _git(origin, "rev-parse", "HEAD")
        assert held["quotations_seen"] == ["The cache is flushed on every write."]
        assert judged(db) == FRESH

    def test_export_then_import_json_keeps_the_ground(self, origin, tmp_path):
        theirs = clone_of(origin, "theirs")
        db = grounded_store(origin)
        target = store_in(theirs)
        api.import_json(export_of(db, tmp_path / "export.json"), db_path=target)
        for nid in ("cache", "strict"):
            assert ground(target, nid) == ground(db, nid)
        assert judged(target) == judged(db) == FRESH

    @pytest.mark.parametrize("ours", ["nothing", "the same ids with no ground"])
    def test_merge_keeps_the_ground(self, ours, origin, tmp_path):
        theirs = clone_of(origin, "theirs")
        db = grounded_store(origin)
        target = store_in(theirs)
        if ours != "nothing":
            api.add_node("strict", "The parser is strict", source="guide.md", db_path=target)
            api.add_node("cache", QUOTED, source="guide.md", db_path=target)
            assert ground(target, "cache")["pinned_lines"] is None
        result = api.merge_networks(export_of(db, tmp_path / "export.json"),
                                    strategy="theirs", db_path=target)
        assert (result["added"], result["kept_theirs"]) == \
            ((2, 0) if ours == "nothing" else (0, 2))
        for nid in ("cache", "strict"):
            assert ground(target, nid) == ground(db, nid)
        assert judged(target) == judged(db) == FRESH

    @pytest.mark.parametrize("route", ["import-agent", "sync-agent"])
    def test_an_agent_import_keeps_the_ground(self, route, origin):
        theirs = clone_of(origin, "theirs")
        db = grounded_store(origin)
        target = store_in(theirs)
        # The file lies in the receiving checkout, which becomes the root
        # the peer's sources are read under.
        exported = export_of(db, theirs / "peer.json")
        call = api.import_agent if route == "import-agent" else api.sync_agent
        call("peer", exported, db_path=target)
        for nid in ("cache", "strict"):
            assert ground(target, f"peer:{nid}") == ground(db, nid)
        verdicts = judged(target)
        assert verdicts == dict(FRESH)

    @pytest.mark.parametrize("route", ["import-json", "merge"])
    def test_the_receiving_store_judges_in_its_own_repository(self, route, origin, tmp_path):
        theirs = clone_of(origin, "theirs")
        db = grounded_store(origin)
        target = store_in(theirs)
        exported = export_of(db, tmp_path / "export.json")
        if route == "import-json":
            api.import_json(exported, db_path=target)
        else:
            api.merge_networks(exported, strategy="theirs", db_path=target)
        # The line changes in the receiving checkout alone.
        _edit(theirs, 7, "The cache is flushed on every second write.")
        _commit(theirs, "second write")
        verdicts = judged(target)
        assert verdicts["broken"] == ["cache"] and verdicts["checked"] == 2
        assert judged(db) == FRESH
        # And the same change in the source checkout is judged the same there.
        _edit(origin, 7, "The cache is flushed on every second write.")
        _commit(origin, "second write")
        assert judged(db) == verdicts
        kinds = [[e["kind"] for e in v["evidence"]]
                 for v in api.check_sources(db_path=target)["broken"]]
        assert kinds == [[e["kind"] for e in v["evidence"]]
                         for v in api.check_sources(db_path=db)["broken"]]
        assert kinds == [["quotation_missing", "pinned_text_changed"]]


# --- A break carries the mark with its time, and travels ---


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


class TestBreakIsARetractionOfTheCore:

    def test_retract_writes_the_mark_and_its_time_together(self, origin):
        db = broken_store(origin)
        nodes = api.export_network(db_path=db)["nodes"]
        strict = nodes["strict"]
        assert (strict["truth_value"], strict["retracted"]) == ("OUT", True)
        assert strict["retracted_at"]
        record = strict["metadata"]["source_break"]
        assert record["broken_at"] == strict["retracted_at"]
        assert record["break_id"] == strict["metadata"]["retract_token"]
        assert strict["metadata"]["retract_reason"] == record["reason"]
        # The dependent fell by the cascade: OUT, and not retracted itself.
        assert (nodes["parser-safe"]["truth_value"], nodes["parser-safe"]["retracted"],
                nodes["parser-safe"]["retracted_at"]) == ("OUT", False, "")

    def test_the_export_lists_it_among_the_retracted(self, origin):
        db = broken_store(origin)
        api.retract_node("cache", reason="by hand", db_path=db)
        nodes = api.export_network(db_path=db)["nodes"]
        assert {nid for nid, nd in nodes.items() if nd["retracted"]} == {"cache", "strict"}
        assert all(nodes[nid]["retracted_at"] for nid in ("cache", "strict"))

    def test_the_report_of_retracted_premises_lists_it(self, origin):
        db = broken_store(origin)
        result = api.report_gated(db_path=db)
        assert result["retracted_count"] == 1
        assert "strict" in result["report"]
        assert "source ground broken" in result["report"]

    def test_propagate_changes_nothing_after_a_break(self, origin):
        db = broken_store(origin)
        assert api.propagate(db_path=db)["changed"] == []
        assert (_tv(db, "strict"), _tv(db, "parser-safe")) == ("OUT", "OUT")

    def test_a_reviewed_break_leaves_no_mark_time_or_token(self, origin):
        db = broken_store(origin)
        result = api.review_source("strict", accept=True, reviewer="alice", db_path=db)
        assert result["restored"] is True and result["went_in"] == ["parser-safe", "strict"]
        strict = api.export_network(db_path=db)["nodes"]["strict"]
        assert (strict["truth_value"], strict["retracted"], strict["retracted_at"]) == \
            ("IN", False, "")
        assert "retract_token" not in strict["metadata"]
        assert api.propagate(db_path=db)["changed"] == []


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


# --- Another command that ends the retraction ends the break's claim ---


ENDED_WHY = "the retraction its break made was ended by another command"


def claim(db, node_id):
    """(value, mark, time, token held, record status) of a node."""
    node = api.export_network(db_path=db)["nodes"][node_id]
    meta = node["metadata"]
    return (node["truth_value"], node["retracted"], node["retracted_at"],
            "retract_token" in meta, meta.get("source_break", {}).get("status"))


def preview(db, node_id):
    result = api.review_source(node_id, db_path=db)
    return result["would_restore"], result["not_restored_why"]


class TestAnotherCommandEndsTheBreak:

    def test_a_break_holds_its_claim_until_then(self, origin):
        db = broken_store(origin)
        value, mark, time, token, status = claim(db, "strict")
        assert (value, mark, bool(time), token, status) == \
            ("OUT", True, True, True, "awaiting_review")
        assert preview(db, "strict") == (True, None)

    def test_add_justification_on_a_broken_node(self, origin):
        db = broken_store(origin)
        out, err, code = run_cli("add-justification", "strict", "--sl", "cache", db_path=db)
        assert code == 0, err
        assert claim(db, "strict") == ("IN", False, "", False, "ended")
        assert api.awaiting_review(db_path=db) == []
        out, _, _ = run_cli("review-source", "--pending", db_path=db)
        assert "Nothing awaits review." in out
        assert preview(db, "strict") == (False, ENDED_WHY)

        # OUT again by its justification alone: nothing retracted it again,
        # and the preview does not say so.
        api.retract_node("cache", reason="withdrawn", db_path=db)
        assert claim(db, "strict") == ("OUT", False, "", False, "ended")
        would_restore, why = preview(db, "strict")
        assert (would_restore, why) == (False, ENDED_WHY)
        out, _, code = run_cli("review-source", "strict", db_path=db)
        assert code == 0 and "retracted again" not in out
        assert f"it would not restore: {ENDED_WHY}" in out
        out, _, _ = run_cli("explain", "strict", db_path=db)
        assert "awaiting review" not in out and "text of lines 3-4" not in out
        out, _, _ = run_cli("show", "strict", db_path=db)
        assert "Source break" not in out

    def test_convert_to_premise_on_a_broken_node(self, origin):
        db = store_in(origin)
        _premise(db, "cache", "Writes flush the cache", 7, 7)
        api.add_node("strict", "The parser is strict", sl="cache", source="guide.md",
                     db_path=db)
        api.hash_sources(db_path=db)
        api.pin_lines("strict", 3, 4, db_path=db)
        _edit(origin, 3, LENIENT)
        _commit(origin, "lenient")
        out, err, code = run_cli("check-sources", "--retract", db_path=db)
        assert code == 3 and "Retracted strict" in out
        assert claim(db, "strict")[3:] == (True, "awaiting_review")

        out, err, code = run_cli("convert-to-premise", "strict", db_path=db)
        assert code == 0, err
        assert claim(db, "strict") == ("IN", False, "", False, "ended")
        assert api.awaiting_review(db_path=db) == []
        assert preview(db, "strict") == (False, ENDED_WHY)

    def test_assert_on_a_broken_node(self, origin):
        db = broken_store(origin)
        api.assert_node("strict", db_path=db)
        assert claim(db, "strict") == ("IN", False, "", False, "ended")
        assert api.awaiting_review(db_path=db) == []
        assert preview(db, "strict") == (False, ENDED_WHY)

    def test_the_ground_is_judged_again_after_the_claim_ended(self, origin):
        db = broken_store(origin)
        run_cli("add-justification", "strict", "--sl", "cache", db_path=db)
        out, _, code = run_cli("check-sources", "--retract", db_path=db)
        assert code == 3 and "Retracted strict" in out
        value, mark, time, token, status = claim(db, "strict")
        assert (value, mark, bool(time), token, status) == \
            ("OUT", True, True, True, "awaiting_review")
        result = api.review_source("strict", accept=True, reviewer="alice", db_path=db)
        assert result["restored"] is True
        assert claim(db, "strict") == ("IN", False, "", False, "reviewed")

    def test_accept_after_the_claim_ended_re_pins_and_restores_nothing(self, origin):
        db = broken_store(origin)
        run_cli("add-justification", "strict", "--sl", "cache", db_path=db)
        api.retract_node("cache", reason="withdrawn", db_path=db)
        result = api.review_source("strict", accept=True, reviewer="alice", db_path=db)
        assert (result["restored"], result["not_restored_why"]) == (False, ENDED_WHY)
        assert claim(db, "strict") == ("OUT", False, "", False, "reviewed")

    @pytest.mark.parametrize("command", ["add_justification", "convert_to_premise",
                                         "assert_node"])
    def test_the_network_ends_a_retraction_in_one_place(self, command):
        net = Network()
        net.add_node("q", "premise")
        net.add_node("p", "derived", justifications=[_sl(["q"])])
        net.retract("p", reason="broken", token="t1")
        net.nodes["p"].metadata["source_break"] = {
            "status": "awaiting_review", "break_id": "t1", "reason": "broken"}
        if command == "add_justification":
            net.add_justification("p", _sl(["q"]))
        else:
            getattr(net, command)("p")
        node = net.nodes["p"]
        assert (node.truth_value, node.retracted_at) == ("IN", "")
        assert "_retracted" not in node.metadata and "retract_token" not in node.metadata
        record = node.metadata["source_break"]
        assert record["status"] == "ended" and record["ended_at"]
        assert net.restore("p", "t1") == []


# --- A retraction that arrives from elsewhere ends the break's claim ---


WITHDRAWN = "remote withdrew it"


def again(reason):
    return f"it was retracted again after the break ({reason})"


def peer_store(repo, derived=False):
    """The peer's store: strict pinned to 3-4, a premise or resting on cache."""
    db = store_in(repo)
    _premise(db, "cache", "Writes flush the cache", 7, 7)
    if derived:
        api.add_node("strict", "The parser is strict", sl="cache", source="guide.md",
                     db_path=db)
        api.hash_sources(db_path=db)
        api.pin_lines("strict", 3, 4, db_path=db)
    else:
        _premise(db, "strict", "The parser is strict", 3, 4)
    return db


def broken_here(origin, tmp_path, derived=False):
    """The peer's store imported with import-agent into a clone, where line 3
    then changes and check-sources --retract breaks peer:strict. Returns
    (the peer's store, the receiving store)."""
    theirs = clone_of(origin, "theirs")
    peer = peer_store(origin, derived)
    target = store_in(theirs)
    api.import_agent("peer", export_of(peer, tmp_path / "first.json"), db_path=target)
    _edit(theirs, 3, LENIENT)
    _commit(theirs, "lenient")
    out, err, code = run_cli("check-sources", "--retract", db_path=target)
    assert code == 3 and "Retracted peer:strict" in out, (out, err)
    assert claim(target, "peer:strict")[3:] == (True, "awaiting_review")
    assert preview(target, "peer:strict") == (True, None)
    return peer, target


def reason_of(db, node_id):
    return api.show_node(node_id, db_path=db)["metadata"].get("retract_reason")


class TestARemoteRetractionEndsTheBreak:

    @pytest.mark.parametrize("derived", [False, True], ids=["premise", "derived"])
    def test_sync_agent_brings_the_remote_retraction_as_a_later_one(
            self, derived, origin, tmp_path):
        peer, target = broken_here(origin, tmp_path, derived)
        api.retract_node("strict", reason=WITHDRAWN, db_path=peer)
        second = export_of(peer, tmp_path / "second.json")
        api.sync_agent("peer", second, db_path=target)

        value, mark, time, token, status = claim(target, "peer:strict")
        assert (value, mark, bool(time), token) == ("OUT", True, True, False)
        assert reason_of(target, "peer:strict") == WITHDRAWN
        assert preview(target, "peer:strict") == (False, again(WITHDRAWN))

        out, err, code = run_cli("review-source", "peer:strict", "--accept", "--by", "alice",
                                 db_path=target)
        assert code == 0, err
        assert f"Not restored: {again(WITHDRAWN)}." in out and "Restored" not in out
        assert claim(target, "peer:strict")[:2] == ("OUT", True)
        assert reason_of(target, "peer:strict") == WITHDRAWN

        # The same file again changes nothing more.
        before = claim(target, "peer:strict")
        api.sync_agent("peer", second, db_path=target)
        assert claim(target, "peer:strict") == before

    def test_a_remote_retraction_without_a_reason_names_the_agent(self, origin, tmp_path):
        peer, target = broken_here(origin, tmp_path)
        api.retract_node("strict", db_path=peer)
        api.sync_agent("peer", export_of(peer, tmp_path / "second.json"), db_path=target)
        assert claim(target, "peer:strict")[:2] + claim(target, "peer:strict")[3:4] == \
            ("OUT", True, False)
        assert preview(target, "peer:strict") == (False, again("retracted by peer"))
        result = api.review_source("peer:strict", accept=True, reviewer="alice",
                                   db_path=target)
        assert result["restored"] is False
        assert _tv(target, "peer:strict") == "OUT"

    def test_a_node_the_remote_removed_is_not_restored(self, origin, tmp_path):
        peer, target = broken_here(origin, tmp_path)
        data = api.export_network(db_path=peer)
        del data["nodes"]["strict"]
        second = tmp_path / "second.json"
        second.write_text(json.dumps(data))
        result = api.sync_agent("peer", str(second), db_path=target)
        assert result["beliefs_removed"] == 1
        assert claim(target, "peer:strict")[:2] + claim(target, "peer:strict")[3:4] == \
            ("OUT", True, False)
        assert preview(target, "peer:strict") == (False, again("removed by peer"))
        result = api.review_source("peer:strict", accept=True, reviewer="alice",
                                   db_path=target)
        assert result["restored"] is False
        assert _tv(target, "peer:strict") == "OUT"

    def test_a_sync_that_brings_the_node_in_ends_the_claim(self, origin, tmp_path):
        peer, target = broken_here(origin, tmp_path)
        api.sync_agent("peer", export_of(peer, tmp_path / "second.json"), db_path=target)
        assert claim(target, "peer:strict") == ("IN", False, "", False, "ended")
        assert api.awaiting_review(db_path=target) == []
        assert preview(target, "peer:strict") == (False, ENDED_WHY)

    def test_a_peers_own_token_does_not_arrive_on_a_node_already_here(
            self, origin, tmp_path):
        # The peer breaks its own node, which is already here and IN. Every
        # sync brings the peer's metadata again; its token names a retraction
        # of the peer's store and is not taken, so the first sync retracts
        # the node once and a later sync is not one more retraction.
        theirs = clone_of(origin, "theirs")
        peer = peer_store(origin)
        target = store_in(theirs)
        api.import_agent("peer", export_of(peer, tmp_path / "first.json"), db_path=target)
        _edit(origin, 3, LENIENT)
        _commit(origin, "lenient")
        api.check_sources(retract=True, db_path=peer)
        assert claim(peer, "strict")[3:] == (True, "awaiting_review")
        second = export_of(peer, tmp_path / "second.json")

        api.sync_agent("peer", second, db_path=target)
        value, mark, time, token, status = claim(target, "peer:strict")
        assert (value, mark, bool(time), token, status) == \
            ("OUT", True, True, False, "awaiting_review")
        long_ago = "2000-01-01T00:00:00+00:00"
        with api._with_network(target, write=True) as net:
            net.nodes["peer:strict"].retracted_at = long_ago
        for _ in range(2):
            api.sync_agent("peer", second, db_path=target)
            assert claim(target, "peer:strict") == \
                ("OUT", True, long_ago, False, "awaiting_review")
        assert preview(target, "peer:strict")[0] is False

    def test_import_agent_skips_a_node_already_here(self, origin, tmp_path):
        # import-agent adds nodes and never updates one: the remote's
        # retraction does not arrive by it, with or without a break here.
        peer, target = broken_here(origin, tmp_path)
        before = claim(target, "peer:strict")
        api.retract_node("strict", reason=WITHDRAWN, db_path=peer)
        second = export_of(peer, tmp_path / "second.json")
        result = api.import_agent("peer", second, db_path=target)
        assert (result["claims_imported"], result["claims_skipped"]) == (0, 2)
        assert claim(target, "peer:strict") == before
        assert reason_of(target, "peer:strict") != WITHDRAWN
        # It arrives by sync-agent, and ends the claim then.
        api.sync_agent("peer", second, db_path=target)
        assert preview(target, "peer:strict") == (False, again(WITHDRAWN))

    def test_import_json_skips_a_node_already_here(self, origin, tmp_path):
        theirs = clone_of(origin, "theirs")
        db = broken_store(origin)
        remote = store_in(theirs)
        api.add_node("strict", "The parser is strict", source="guide.md", db_path=remote)
        api.retract_node("strict", reason=WITHDRAWN, db_path=remote)
        before = claim(db, "strict")
        result = api.import_json(export_of(remote, tmp_path / "remote.json"), db_path=db)
        assert result["nodes_imported"] == 0
        assert claim(db, "strict") == before
        assert preview(db, "strict") == (True, None)


def merged_over_a_break(origin, tmp_path, strategy, theirs_updated=None):
    """Ours holds strict broken by check-sources; theirs holds it retracted by
    hand. Returns ours after the merge with the given strategy."""
    theirs = clone_of(origin, "theirs")
    db = broken_store(origin)
    remote = store_in(theirs)
    _premise(remote, "strict", "The parser is strict", 3, 4)
    _premise(remote, "cache", "Writes flush the cache", 7, 7)
    api.add_node("parser-safe", "Bad input cannot reach the core", sl="strict",
                 db_path=remote)
    api.retract_node("strict", reason=WITHDRAWN, db_path=remote)
    data = api.export_network(db_path=remote)
    if theirs_updated:
        data["nodes"]["strict"]["updated_at"] = theirs_updated
    exported = tmp_path / "remote.json"
    exported.write_text(json.dumps(data))
    api.merge_networks(str(exported), strategy=strategy, db_path=db)
    return db


class TestAMergedRetractionEndsTheBreak:

    @pytest.mark.parametrize("strategy, theirs_updated", [
        ("theirs", None), ("newest", "2999-01-01T00:00:00+00:00")],
        ids=["theirs", "newest, theirs newer"])
    def test_a_strategy_that_takes_theirs_takes_its_retraction(
            self, strategy, theirs_updated, origin, tmp_path):
        db = merged_over_a_break(origin, tmp_path, strategy, theirs_updated)
        value, mark, time, token, status = claim(db, "strict")
        assert (value, mark, bool(time), token, status) == ("OUT", True, True, False, None)
        assert reason_of(db, "strict") == WITHDRAWN
        assert api.awaiting_review(db_path=db) == []
        assert preview(db, "strict") == (False, "it was not retracted by check-sources")
        result = api.review_source("strict", accept=True, reviewer="alice", db_path=db)
        assert result["restored"] is False
        assert (_tv(db, "strict"), _tv(db, "parser-safe")) == ("OUT", "OUT")
        assert reason_of(db, "strict") == WITHDRAWN

    @pytest.mark.parametrize("strategy, theirs_updated", [
        ("ours", None), ("newest", "2000-01-01T00:00:00+00:00"), ("interactive", None)],
        ids=["ours", "newest, ours newer", "interactive"])
    def test_a_strategy_that_keeps_ours_keeps_the_break(
            self, strategy, theirs_updated, origin, tmp_path):
        db = merged_over_a_break(origin, tmp_path, strategy, theirs_updated)
        assert claim(db, "strict")[3:] == (True, "awaiting_review")
        assert reason_of(db, "strict") != WITHDRAWN
        assert preview(db, "strict") == (True, None)
        result = api.review_source("strict", accept=True, reviewer="alice", db_path=db)
        assert result["restored"] is True
        assert (_tv(db, "strict"), _tv(db, "parser-safe")) == ("IN", "IN")


# --- Each command keeps its own exit codes ---


def erase_fingerprints(db):
    conn = sqlite3.connect(db)
    with conn:
        conn.execute("UPDATE justifications SET link_hashes_json = '{}'")
    conn.close()
    api.clear_network_cache(db)


def unregister_repos(db):
    with api._with_network(db, write=True) as net:
        net.repos.clear()


@pytest.fixture
def both_kinds(origin, monkeypatch, tmp_path_factory):
    """One store with an unstamped link and an unresolved source: 'far' is
    read through a registered repository that is then no longer registered;
    'near' is pinned in the store's own directory."""
    monkeypatch.setenv("HOME", str(tmp_path_factory.mktemp("home")))
    db = store_in(origin)
    api.add_repo("docs", str(origin), db_path=db)
    _premise(db, "far", "Writes flush the cache", 7, 7, source="docs/guide.md")
    _premise(db, "near", "The parser is strict", 3, 4)
    api.add_node("dep", "derived", sl="far,near", db_path=db)
    assert api.check_sources(db_path=db)["checked"] == 2
    unregister_repos(db)
    erase_fingerprints(db)
    return db


class TestExitCodesStayApart:

    @pytest.mark.parametrize("env_refuses", [False, True])
    def test_one_store_with_an_unstamped_link_and_an_unresolved_source(
            self, both_kinds, origin, env_refuses, monkeypatch):
        db = both_kinds
        if env_refuses:
            monkeypatch.setenv(model_calls.NO_MODEL_ENV, "1")
        api.refuse_model_calls(db_path=db)

        out, err, code = run_cli("check-links", db_path=db)
        assert code == 3 and "UNSTAMPED" in out
        assert "UNRESOLVED" not in out and REFUSAL_MESSAGE not in err

        out, err, code = run_cli("check-sources", db_path=db)
        assert code == 4 and "UNRESOLVED" in out
        assert "repository docs is not registered" in out
        assert "UNSTAMPED" not in out and REFUSAL_MESSAGE not in err

        # A broken ground beside the unresolved source: 3, for the break.
        _edit(origin, 3, LENIENT)
        out, err, code = run_cli("check-sources", db_path=db)
        assert code == 3 and "BROKEN  near" in out and "UNRESOLVED" in out
        assert REFUSAL_MESSAGE not in err
        out, err, code = run_cli("check-links", db_path=db)
        assert code == 3 and "UNSTAMPED" in out and "BROKEN" not in out

        # Each code follows its own cause alone.
        out, err, code = run_cli("stamp-links", db_path=db)
        assert code == 0, err
        out, err, code = run_cli("check-links", db_path=db)
        assert code == 0, err
        out, err, code = run_cli("check-sources", "--retract", db_path=db)
        assert code == 3 and "Retracted near" in out
        out, err, code = run_cli("check-sources", db_path=db)
        assert code == 4 and "BROKEN" not in out and "UNRESOLVED" in out
        api.add_repo("docs", str(origin), db_path=db)
        out, err, code = run_cli("check-sources", db_path=db)
        assert code == 0, (out, err)

    def test_a_retraction_by_check_sources_makes_no_link_suspect(self, origin):
        db = broken_store(origin)
        out, err, code = run_cli("check-links", db_path=db)
        assert code == 0, (out, err)
        api.review_source("strict", accept=True, reviewer="alice", db_path=db)
        out, err, code = run_cli("check-links", db_path=db)
        assert code == 0, (out, err)

    def test_json_output_keeps_the_codes(self, both_kinds):
        out, err, code = run_cli("check-sources", "--format", "json", db_path=both_kinds)
        assert code == 4
        assert [v["node_id"] for v in json.loads(out)["unresolved"]] == ["far"]


# --- None of the four commands calls a model ---


class TransportReached(AssertionError):
    """Raised by a trapped transport: no test here may reach a model."""


@pytest.fixture
def transport(monkeypatch):
    """Trap the ways llm.py and embeddings.py reach a model; return the touches.

    The source commands ask git, so a git process passes; any other
    process started while the trap is set is a touch.
    """
    from reasons import embeddings, llm

    touched = []

    def trap(name):
        def _trap(*args, **kwargs):
            touched.append(name)
            raise TransportReached(name)
        return _trap

    def git_only(real, name):
        def _guard(args, *rest, **kwargs):
            argv = [args] if isinstance(args, (str, bytes)) else list(args)
            if argv[:1] != ["git"]:
                touched.append(f"{name}:{argv[:1]}")
                raise TransportReached(name)
            return real(args, *rest, **kwargs)
        return _guard

    monkeypatch.setattr("reasons.llm.shutil.which", trap("which"))
    monkeypatch.setattr(subprocess, "run", git_only(subprocess.run, "subprocess.run"))
    monkeypatch.setattr(subprocess, "Popen", git_only(subprocess.Popen, "subprocess.Popen"))
    monkeypatch.setattr(llm, "ChatAnthropic", trap("ChatAnthropic"))
    monkeypatch.setattr(llm, "ChatAnthropicVertex", trap("ChatAnthropicVertex"))
    monkeypatch.setattr(llm, "_openai_mod", types.SimpleNamespace(OpenAI=trap("OpenAI")))
    monkeypatch.setattr(embeddings.urllib.request, "urlopen", trap("urlopen"))
    return touched


SWITCHES = ["level refuse", "level refuse-language-models", "environment"]


@pytest.fixture(params=SWITCHES)
def refusing(request, origin, monkeypatch):
    """A store with a pinned node and a quotation, under one of the switches."""
    db = grounded_store(origin)
    api.add_node("dep", "derived", sl="strict,cache", db_path=db)
    if request.param == "environment":
        monkeypatch.setenv(model_calls.NO_MODEL_ENV, "1")
    else:
        api.refuse_model_calls(
            db_path=db, except_embeddings=request.param != "level refuse")
    assert api.model_calls_status(db_path=db)["refused"] is True
    return db


class TestSourceCommandsCallNoModel:

    def test_the_four_commands_run_and_a_model_command_is_refused(
            self, refusing, origin, transport):
        db = refusing
        sha = _git(origin, "rev-parse", "HEAD")
        lines_hash = api.show_node("strict", db_path=db)["metadata"]["pinned_lines_hash"]

        def ran(*args, expect=0):
            out, err, code = run_cli(*args, db_path=db)
            assert code == expect, (args, out, err)
            assert REFUSAL_MESSAGE not in err and REFUSAL_MESSAGE not in out
            return out

        assert "2 checked: 0 broken" in ran("check-sources")
        assert "PINNED  strict" in ran("pin-lines", "strict", "3", "4")
        assert "PINNED  strict" in ran("pin-lines", "strict", "3", "4",
                                       "--lines-hash", lines_hash, "--sha", sha)
        assert "RECORDED  cache" in ran("record-quotes", "cache")
        assert "RECORDED  cache" in ran(
            "record-quotes", "cache", "--quote", "The cache is flushed on every write.")
        assert "PREVIEW  strict" in ran("review-source", "strict")
        assert "Nothing awaits review." in ran("review-source", "--pending")

        _edit(origin, 3, LENIENT)
        _commit(origin, "lenient")
        assert "BROKEN  strict" in ran("check-sources", expect=3)
        assert "Retracted strict" in ran("check-sources", "--retract", expect=3)
        assert "strict" in ran("review-source", "--pending")
        assert "Restored strict" in ran("review-source", "strict", "--accept", "--by", "alice")
        assert "2 checked: 0 broken" in ran("check-sources", "--retract")
        assert "KEPT OUT  cache" in ran("review-source", "cache", "--keep-out", "--by", "alice")

        # The refusal still stops a model command on the same store.
        out, err, code = run_cli("review-beliefs", db_path=db)
        assert code == 3 and REFUSAL_MESSAGE in err
        with pytest.raises(model_calls.ModelCallsRefused):
            api.review_beliefs(db_path=db)
        assert transport == []

    def test_no_table_of_model_commands_names_them(self):
        from reasons import cli
        for command in ("check-sources", "review-source", "pin-lines", "record-quotes",
                        "check-quotes"):
            assert command not in cli._MODEL_CALLING_COMMANDS
            assert command not in cli._EMBEDDING_CALLING_COMMANDS

    def test_the_source_modules_import_no_model_transport(self):
        import ast
        import inspect
        from reasons import check_quotes, check_stale, source_break
        for module in (source_break, check_quotes, check_stale):
            names = set()
            for node in ast.walk(ast.parse(inspect.getsource(module))):
                if isinstance(node, ast.ImportFrom):
                    names.add(node.module or "")
                    names.update(alias.name for alias in node.names)
                elif isinstance(node, ast.Import):
                    names.update(alias.name for alias in node.names)
            assert not names & {"llm", "embeddings", "model_calls", "urllib.request",
                                "urllib", "http.client", "socket"}, module.__name__
