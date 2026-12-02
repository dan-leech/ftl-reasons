"""A node whose ground in a source file changed is broken by check-sources --retract.

The ground of a node is what it rests on in its source: the text of its
pinned lines and the file itself. When the ground is broken and nobody has
reviewed the node, ``check-sources --retract`` retracts it with the evidence
recorded; its dependents fall by the normal cascade. ``review-source`` shows
the old and new text and, with ``--accept``, re-pins the node and restores
it if this feature retracted it.
"""

import hashlib
import json
import os
import random
import subprocess
import sys

import pytest

from reasons import api
from reasons.check_stale import hash_lines
from tests.test_cli import run_cli


def _write(path, lines):
    path.write_text("".join(line + "\n" for line in lines))


def _git(repo, *args):
    return subprocess.run(["git", *args], cwd=repo, capture_output=True,
                          check=True, text=True).stdout.strip()


def _commit(repo, message="change"):
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


GUIDE = [
    "Guide",                                          # 1
    "",                                               # 2
    "The parser accepts only strict mode input.",     # 3
    "Unknown keys are rejected with an error.",       # 4
    "",                                               # 5
    "Cache",                                          # 6
    "The cache is flushed on every write.",           # 7
    "Reads never flush the cache.",                   # 8
]


@pytest.fixture
def repo(tmp_path):
    """A git repository with guide.md and a store beside it."""
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "test@example.com")
    _git(tmp_path, "config", "user.name", "Test")
    _write(tmp_path / "guide.md", GUIDE)
    _commit(tmp_path, "init")
    return tmp_path


@pytest.fixture
def db(repo):
    path = str(repo / "reasons.db")
    api.init_db(db_path=path)
    return path


def _premise(db, node_id, text, start=None, end=None, source="guide.md"):
    api.add_node(node_id, text, source=source, db_path=db)
    api.hash_sources(db_path=db)
    if start is not None:
        api.pin_lines(node_id, start, end, db_path=db)


def _strict_network(db):
    """strict (pinned to 3-4) <- parser-safe <- deploy-ok; cache (pinned to 7)."""
    _premise(db, "strict", "The parser is strict", 3, 4)
    _premise(db, "cache", "Writes flush the cache", 7, 7)
    api.add_node("parser-safe", "Bad input cannot reach the core", sl="strict", db_path=db)
    api.add_node("deploy-ok", "The service may be deployed", sl="parser-safe,cache",
                 db_path=db)


def _tv(db, node_id):
    return api.show_node(node_id, db_path=db)["truth_value"]


def _meta(db, node_id):
    return api.show_node(node_id, db_path=db)["metadata"]


def _lines_of(repo):
    return (repo / "guide.md").read_text().splitlines()


def _edit(repo, index, text):
    lines = _lines_of(repo)
    lines[index - 1] = text
    _write(repo / "guide.md", lines)


def _insert(repo, index, text):
    lines = _lines_of(repo)
    lines.insert(index - 1, text)
    _write(repo / "guide.md", lines)


H = "ab" * 32


# --- The pin is settable from data ---


class TestPinFromData:

    def test_pin_lines_takes_the_hash_and_commit_from_data(self, repo, db):
        sha = _git(repo, "rev-parse", "HEAD")
        api.add_node("strict", "The parser is strict", source="guide.md", db_path=db)
        result = api.pin_lines("strict", 3, 4, lines_hash=H, sha=sha, db_path=db)
        meta = _meta(db, "strict")
        assert (meta["pinned_lines"], meta["pinned_lines_hash"], meta["pinned_sha"]) == \
            ("3-4", H, sha)
        assert result["sha_verified"] is True
        assert "pinned_sha_unverified" not in meta

    def test_pin_from_data_may_run_past_the_current_file(self, repo, db):
        api.add_node("strict", "The parser is strict", source="guide.md", db_path=db)
        api.pin_lines("strict", 40, 41, lines_hash=H, db_path=db)
        assert _meta(db, "strict")["pinned_lines"] == "40-41"

    def test_a_malformed_lines_hash_is_refused(self, repo, db):
        api.add_node("strict", "The parser is strict", source="guide.md", db_path=db)
        for bad in ("nothex", "AB" * 32, "ab" * 31, "zz" * 32):
            with pytest.raises(ValueError, match="64 lowercase hex"):
                api.pin_lines("strict", 3, 4, lines_hash=bad, db_path=db)
        _, err, code = run_cli("pin-lines", "strict", "3", "4", "--lines-hash", "nothex",
                               db_path=db)
        assert code == 1 and "64 lowercase hex" in err
        assert "pinned_lines" not in _meta(db, "strict")

    def test_a_commit_that_does_not_exist_is_kept_as_unverified(self, repo, db):
        api.add_node("strict", "The parser is strict", source="guide.md", db_path=db)
        out, _, code = run_cli("pin-lines", "strict", "3", "4", "--lines-hash", H,
                               "--sha", "deadbeef" * 5, db_path=db)
        assert code == 0
        assert "not found in the repository" in out
        meta = _meta(db, "strict")
        assert meta["pinned_sha"] == "deadbeef" * 5
        assert meta["pinned_sha_unverified"] is True

    def test_pin_lines_cli_prints_the_pin_in_data_form(self, repo, db):
        api.add_node("strict", "The parser is strict", source="guide.md", db_path=db)
        out, _, code = run_cli("pin-lines", "strict", "3", "4", db_path=db)
        assert code == 0
        h = hash_lines(repo / "guide.md", 3, 4)
        sha = _git(repo, "rev-parse", "HEAD")
        assert f"reasons pin-lines strict 3 4 --lines-hash {h} --sha {sha}" in out

    def test_sha_without_lines_hash_is_refused(self, repo, db):
        api.add_node("strict", "The parser is strict", source="guide.md", db_path=db)
        _, err, code = run_cli("pin-lines", "strict", "3", "4", "--sha", "abc", db_path=db)
        assert code == 1 and "--lines-hash" in err


class TestLineEndings:

    def test_crlf_is_read_as_lf(self, repo):
        lf = hash_lines(repo / "guide.md", 3, 4)
        (repo / "guide.md").write_bytes((repo / "guide.md").read_bytes().replace(b"\n", b"\r\n"))
        assert hash_lines(repo / "guide.md", 3, 4) == lf
        assert lf == hashlib.sha256("\n".join(GUIDE[2:4]).encode()).hexdigest()

    def test_a_crlf_checkout_breaks_nothing(self, repo, db):
        _strict_network(db)
        (repo / "guide.md").write_bytes((repo / "guide.md").read_bytes().replace(b"\n", b"\r\n"))
        assert api.check_stale(db_path=db)["stale"] == []


# --- What breaks a ground, and what does not ---


def _broken_ids(result):
    return [v["node_id"] for v in result["broken"]]


def _evidence(db, node_id):
    return _meta(db, node_id)["source_break"]["evidence"]


class TestJudgeAndBreak:

    def test_changed_pinned_text_breaks_the_premise_and_dependents_fall(self, repo, db):
        _strict_network(db)
        _edit(repo, 3, "The parser accepts lenient mode input.")
        result = api.check_sources(retract=True, db_path=db)
        assert _broken_ids(result) == ["strict"]
        assert result["went_out"] == ["deploy-ok", "parser-safe", "strict"]
        assert (_tv(db, "strict"), _tv(db, "cache")) == ("OUT", "IN")
        meta = _meta(db, "strict")
        record = meta["source_break"]
        assert record["status"] == "awaiting_review"
        assert meta["retract_reason"] == record["reason"]
        assert meta["retract_token"] == record["break_id"]
        [evidence] = record["evidence"]
        assert evidence["kind"] == "pinned_text_changed"
        assert evidence["lines"] == "3-4"
        assert evidence["old_hash"] == meta["pinned_lines_hash"]
        assert evidence["new_hash"] == hash_lines(repo / "guide.md", 3, 4)
        assert record["commit_seen"] == _git(repo, "rev-parse", "HEAD")

    def test_a_true_move_is_re_pinned_with_its_commit_and_printed(self, repo, db):
        _strict_network(db)
        old_hash = _meta(db, "strict")["pinned_lines_hash"]
        _insert(repo, 1, "Preface")
        _insert(repo, 1, "Title")
        sha = _commit(repo, "preface")
        out, _, code = run_cli("check-sources", "--retract", db_path=db)
        assert code == 0
        meta = _meta(db, "strict")
        assert (meta["pinned_lines"], meta["pinned_lines_hash"], meta["pinned_sha"]) == \
            ("5-6", old_hash, sha)
        assert f"reasons pin-lines strict 5 6 --lines-hash {old_hash} --sha {sha}" in out
        assert _tv(db, "strict") == "IN"
        log = api.get_log(db_path=db)["entries"]
        assert any(e["action"] == "repin" and e["target"] == "strict" for e in log)
        assert api.check_sources(db_path=db)["moved"] == []

    def test_a_move_not_committed_is_reported_and_not_re_pinned(self, repo, db):
        _strict_network(db)
        _insert(repo, 1, "Title")
        result = api.check_sources(retract=True, db_path=db)
        assert [m["node_id"] for m in result["moved"]] == ["cache", "strict"]
        assert result["repinned"] == [] and result["broken"] == []
        assert _meta(db, "strict")["pinned_lines"] == "3-4"

    def test_moved_lines_are_only_reported_without_retract(self, repo, db):
        _strict_network(db)
        _insert(repo, 1, "Title")
        _commit(repo)
        result = api.check_sources(db_path=db)
        assert [m["node_id"] for m in result["moved"]] == ["cache", "strict"]
        assert _meta(db, "strict")["pinned_lines"] == "3-4"

    def test_changed_text_found_in_another_function_is_changed_not_moved(self, repo, db):
        code = ["def f(x):", "    if x:", "        return None", "    return x",
                "", "def g(y):", "    if not y:", "        return None", "    return y"]
        _write(repo / "code.py", code)
        _commit(repo)
        _premise(db, "f-none", "f returns None for a true x", 3, 3, source="code.py")
        code[2] = "        raise ValueError(x)"
        _write(repo / "code.py", code)
        _commit(repo)
        result = api.check_sources(retract=True, db_path=db)
        assert result["moved"] == []
        assert _broken_ids(result) == ["f-none"]
        assert _meta(db, "f-none")["pinned_lines"] == "3-3"

    def test_a_text_found_twice_now_is_changed(self, repo, db):
        _strict_network(db)
        _edit(repo, 7, "Writes are cached.")
        _insert(repo, 1, "The cache is flushed on every write.")
        _insert(repo, 1, "The cache is flushed on every write.")
        _commit(repo)
        result = api.check_sources(retract=True, db_path=db)
        assert _broken_ids(result) == ["cache"]
        assert _evidence(db, "cache")[0]["found"] == 2

    def test_a_text_not_unique_at_the_pinned_commit_is_changed(self, repo, db):
        lines = GUIDE + ["The cache is flushed on every write."]
        _write(repo / "guide.md", lines)
        _commit(repo)
        _premise(db, "cache", "Writes flush the cache", 7, 7)
        _write(repo / "guide.md", ["Title"] + GUIDE[:6] + GUIDE[7:]
               + ["The cache is flushed on every write."])
        _commit(repo)
        result = api.check_sources(retract=True, db_path=db)
        assert _broken_ids(result) == ["cache"]

    def test_a_move_with_the_pinned_commit_absent_is_changed(self, repo, db):
        api.add_node("strict", "The parser is strict", source="guide.md", db_path=db)
        api.pin_lines("strict", 3, 4, lines_hash=hash_lines(repo / "guide.md", 3, 4),
                      sha="deadbeef" * 5, db_path=db)
        _insert(repo, 1, "Title")
        _commit(repo)
        result = api.check_sources(retract=True, db_path=db)
        assert _broken_ids(result) == ["strict"]
        assert "cannot be read" in result["broken"][0]["evidence"][0]["note"]

    def test_a_pin_past_the_end_says_so(self, repo, db):
        api.add_node("strict", "The parser is strict", source="guide.md", db_path=db)
        api.hash_sources(db_path=db)
        api.pin_lines("strict", 300, 301, lines_hash=H, db_path=db)
        out, _, code = run_cli("check-sources", db_path=db)
        assert code == 1
        assert "lines 300-301 are past the end of guide.md (8 lines)" in out

    def test_a_gone_file_breaks(self, repo, db):
        _strict_network(db)
        _git(repo, "rm", "-q", "guide.md")
        result = api.check_sources(retract=True, db_path=db)
        assert _broken_ids(result) == ["cache", "strict"]
        assert _tv(db, "deploy-ok") == "OUT"
        assert [e["kind"] for e in _evidence(db, "strict")] == ["source_gone"]

    def test_a_source_never_read_is_not_judged(self, repo, db):
        api.add_node("hearsay", "Someone said so", source="notes/missing.md", db_path=db)
        result = api.check_sources(retract=True, db_path=db)
        assert result["broken"] == [] and result["checked"] == 0
        assert _tv(db, "hearsay") == "IN"

    def test_an_untouched_ground_does_nothing(self, repo, db):
        _strict_network(db)
        before = api.export_network(db_path=db)["nodes"]
        result = api.check_sources(retract=True, db_path=db)
        assert result["broken"] == result["moved"] == result["went_out"] == []
        assert result["checked"] == 2
        assert api.export_network(db_path=db)["nodes"] == before

    def test_whole_file_hash_only_reports(self, repo, db):
        _premise(db, "loose", "The guide covers caching")
        _edit(repo, 8, "Reads flush nothing.")
        result = api.check_sources(retract=True, db_path=db)
        assert result["broken"] == []
        assert [v["node_id"] for v in result["file_changed"]] == ["loose"]
        assert _tv(db, "loose") == "IN"

    def test_report_only_is_the_default(self, repo, db):
        _strict_network(db)
        _edit(repo, 3, "The parser accepts lenient mode input.")
        before = api.export_network(db_path=db)["nodes"]
        result = api.check_sources(db_path=db)
        assert _broken_ids(result) == ["strict"]
        assert result["went_out"] == []
        assert api.export_network(db_path=db)["nodes"] == before

    def test_a_node_already_out_is_not_judged(self, repo, db):
        _strict_network(db)
        api.retract_node("strict", reason="withdrawn by the author", db_path=db)
        _edit(repo, 3, "The parser accepts lenient mode input.")
        assert api.check_sources(retract=True, db_path=db)["broken"] == []
        meta = _meta(db, "strict")
        assert "source_break" not in meta
        assert meta["retract_reason"] == "withdrawn by the author"

    def test_retract_prints_nodes_that_went_in_through_an_outlist(self, repo, db):
        _strict_network(db)
        api.add_node("q", "Another premise", db_path=db)
        api.add_node("lenient", "Input may be lenient", sl="q", unless="strict", db_path=db)
        assert _tv(db, "lenient") == "OUT"
        _edit(repo, 3, "The parser accepts lenient mode input.")
        out, _, code = run_cli("check-sources", "--retract", db_path=db)
        assert code == 0
        assert "[+] lenient" in out and "[-] parser-safe" in out
        assert _tv(db, "lenient") == "IN"

    def test_cli_report_counts_by_kind_and_exits_1(self, repo, db):
        _strict_network(db)
        _edit(repo, 3, "The parser accepts lenient mode input.")
        out, _, code = run_cli("check-sources", db_path=db)
        assert code == 1
        assert "BROKEN  strict" in out
        assert "2 checked: 1 broken (1 pinned text changed, 0 gone), 0 moved, " \
               "0 unresolved, 0 changed (whole file)" in out
        assert _tv(db, "strict") == "IN"
        out, _, code = run_cli("check-sources", "--retract", db_path=db)
        assert code == 0 and "Retracted strict" in out

    def test_cli_refuses_pg(self, repo, db):
        _, err, code = run_cli("--pg", "postgresql://localhost/none", "check-sources")
        assert code == 1 and "not supported with --pg" in err


# --- A source whose root does not resolve is unresolved, never broken ---


class TestUnresolved:

    @pytest.fixture
    def registered(self, repo, db, monkeypatch, tmp_path_factory):
        """Nodes sourced as docs/guide.md through a registered repository 'docs'."""
        monkeypatch.setenv("HOME", str(tmp_path_factory.mktemp("home")))
        api.add_repo("docs", str(repo), db_path=db)
        for nid, (start, end) in (("strict", (3, 4)), ("cache", (7, 7))):
            _premise(db, nid, f"claim {nid}", start, end, source="docs/guide.md")
        api.add_node("dep", "derived", sl="strict,cache", db_path=db)
        assert api.check_sources(db_path=db)["checked"] == 2
        return db

    def _set_repos(self, db, repos):
        with api._with_network(db, write=True) as net:
            net.repos.clear()
            net.repos.update(repos)

    def test_an_unregistered_repository_breaks_nothing(self, repo, registered):
        self._set_repos(registered, {})
        out, _, code = run_cli("check-sources", "--retract", db_path=registered)
        assert code == 1
        assert "UNRESOLVED" in out and "repository docs is not registered" in out
        assert [_tv(registered, n) for n in ("strict", "cache", "dep")] == ["IN"] * 3
        result = api.check_sources(db_path=registered)
        assert [u["node_id"] for u in result["unresolved"]] == ["cache", "strict"]
        assert result["broken"] == []

    def test_a_registered_path_that_does_not_exist_breaks_nothing(self, repo, registered):
        self._set_repos(registered, {"docs": str(repo / "moved-away")})
        result = api.check_sources(retract=True, db_path=registered)
        assert result["broken"] == [] and result["went_out"] == []
        assert len(result["unresolved"]) == 2
        assert "is missing" in result["unresolved"][0]["why"]

    def test_a_registered_path_that_is_not_a_git_repository_breaks_nothing(
            self, repo, registered, tmp_path_factory):
        empty = tmp_path_factory.mktemp("empty-mount")
        self._set_repos(registered, {"docs": str(empty)})
        result = api.check_sources(retract=True, db_path=registered)
        assert result["broken"] == [] and len(result["unresolved"]) == 2

    def test_retract_breaks_the_resolved_and_exits_1_on_the_unresolved(
            self, repo, registered):
        _premise(registered, "local", "a local claim", 3, 4)
        _edit(repo, 3, "The parser accepts lenient mode input.")
        self._set_repos(registered, {})
        out, _, code = run_cli("check-sources", "--retract", db_path=registered)
        assert code == 1
        assert _tv(registered, "local") == "OUT"
        assert _tv(registered, "strict") == "IN"

    def test_repo_narrows_the_check(self, repo, registered):
        _premise(registered, "local", "a local claim", 3, 4)
        _edit(repo, 3, "The parser accepts lenient mode input.")
        result = api.check_sources(repo="docs", db_path=registered)
        assert _broken_ids(result) == ["strict"]
        out, _, _ = run_cli("check-sources", "--repo", "docs", db_path=registered)
        assert "local" not in out
