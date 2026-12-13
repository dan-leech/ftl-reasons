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

from reasons import api, check_stale
from reasons.check_stale import hash_lines
from reasons.command_scope import command_scope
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


def _keep_root_trusted(repo, db):
    """Cite one more file under the store's directory, so that the root stays
    trusted (it holds a cited source that agrees with the store) when
    guide.md goes or changes."""
    _write(repo / "other.md", ["kept"])
    _commit(repo)
    _premise(db, "other", "claim on other.md", source="other.md")


# --- The pin is settable from data ---


class TestCommitsFoundAreKept:
    """Within one command or batch (a command scope) pin-lines asks git once
    per repository for a commit named in full that it found; a commit not
    found, or named in part, is asked again, and nothing is kept outside a
    scope."""

    @pytest.fixture
    def asked(self, monkeypatch):
        calls = []
        run = subprocess.run

        def counting(args, **kwargs):
            if args[:2] == ["git", "cat-file"]:
                calls.append(args[-1])
            return run(args, **kwargs)
        monkeypatch.setattr(check_stale.subprocess, "run", counting)
        return calls

    def test_a_found_commit_is_asked_once_in_a_scope(self, repo, db, asked):
        sha = _git(repo, "rev-parse", "HEAD")
        with command_scope():
            for nid in ("a", "b", "c"):
                api.add_node(nid, "The parser is strict", source="guide.md", db_path=db)
                assert api.pin_lines(nid, 3, 4, lines_hash=H, sha=sha, db_path=db)["sha_verified"]
        assert asked == [f"{sha}^{{commit}}"]

    def test_nothing_is_kept_outside_a_scope(self, repo, db, asked):
        sha = _git(repo, "rev-parse", "HEAD")
        api.add_node("a", "The parser is strict", source="guide.md", db_path=db)
        for _ in range(2):
            assert api.pin_lines("a", 3, 4, lines_hash=H, sha=sha, db_path=db)["sha_verified"]
        assert len(asked) == 2

    def test_a_repository_made_below_is_asked_again(self, repo):
        """The commit is in the repository above; once a repository is made
        in the file's own directory git finds that one, which lacks it."""
        sub = repo / "sub"
        sub.mkdir()
        _write(sub / "f.md", ["in sub"])
        sha = _commit(repo, "sub")
        with command_scope():
            assert check_stale.commit_exists(sub / "f.md", sha)
            _git(sub, "init", "-q")
            _git(sub, "-c", "user.name=r", "-c", "user.email=r@x", "commit", "-q",
                 "--allow-empty", "-m", "b")
            assert not check_stale.commit_exists(sub / "f.md", sha)

    def test_a_commit_not_found_is_asked_again_and_found_after_a_fetch(self, repo, db, asked,
                                                                        tmp_path_factory):
        other = tmp_path_factory.mktemp("other")
        _git(other, "init", "-q")
        _git(other, "config", "user.email", "test@example.com")
        _git(other, "config", "user.name", "Test")
        _write(other / "notes.md", ["elsewhere"])
        sha = _commit(other, "elsewhere")
        api.add_node("a", "The parser is strict", source="guide.md", db_path=db)
        with command_scope():
            assert not api.pin_lines("a", 3, 4, lines_hash=H, sha=sha, db_path=db)["sha_verified"]
            assert not api.pin_lines("a", 3, 4, lines_hash=H, sha=sha, db_path=db)["sha_verified"]
            _git(repo, "fetch", "-q", str(other), "HEAD")
            assert api.pin_lines("a", 3, 4, lines_hash=H, sha=sha, db_path=db)["sha_verified"]
        assert len(asked) == 3

    def test_a_commit_named_in_part_is_asked_each_time(self, repo, db, asked):
        short = _git(repo, "rev-parse", "--short", "HEAD")
        api.add_node("a", "The parser is strict", source="guide.md", db_path=db)
        with command_scope():
            for _ in range(2):
                assert api.pin_lines("a", 3, 4, lines_hash=H, sha=short, db_path=db)["sha_verified"]
        assert len(asked) == 2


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

    def test_a_move_with_the_pinned_commit_absent_drifts(self, repo, db):
        api.add_node("strict", "The parser is strict", source="guide.md", db_path=db)
        api.pin_lines("strict", 3, 4, lines_hash=hash_lines(repo / "guide.md", 3, 4),
                      sha="deadbeef" * 5, db_path=db)
        _insert(repo, 1, "Title")
        _commit(repo)
        result = api.check_sources(retract=True, db_path=db)
        assert result["broken"] == [] and result["repinned"] == []
        assert [(d["node_id"], d["new_lines"]) for d in result["drifted"]] == [("strict", "4-5")]
        assert _meta(db, "strict")["pinned_lines"] == "3-4"
        assert _tv(db, "strict") == "IN"

    def test_a_pin_past_the_end_says_so(self, repo, db):
        api.add_node("strict", "The parser is strict", source="guide.md", db_path=db)
        api.hash_sources(db_path=db)
        api.pin_lines("strict", 300, 301, lines_hash=H, db_path=db)
        out, _, code = run_cli("check-sources", db_path=db)
        assert code == 3
        assert "lines 300-301 are past the end of guide.md (8 lines)" in out

    def test_a_gone_file_breaks(self, repo, db):
        _strict_network(db)
        _keep_root_trusted(repo, db)
        _git(repo, "rm", "-q", "guide.md")
        _commit(repo, "remove guide.md")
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
        _keep_root_trusted(repo, db)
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
        assert code == 3
        assert "[+] lenient" in out and "[-] parser-safe" in out
        assert _tv(db, "lenient") == "IN"

    def test_cli_report_counts_by_kind_and_exits_3_on_broken(self, repo, db):
        _strict_network(db)
        _edit(repo, 3, "The parser accepts lenient mode input.")
        out, _, code = run_cli("check-sources", db_path=db)
        assert code == 3
        assert "BROKEN  strict" in out
        assert "2 checked: 1 broken (0 quotation gone, 1 pinned text changed, 0 gone), " \
               "0 moved, 0 drifted (unverified), 0 quotation(s) never seen, 0 unresolved, " \
               "0 changed (whole file)" in out
        assert _tv(db, "strict") == "IN"
        out, _, code = run_cli("check-sources", "--retract", db_path=db)
        assert code == 3 and "Retracted strict" in out
        out, _, code = run_cli("check-sources", "--retract", db_path=db)
        assert code == 0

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
        assert code == 4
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

    def test_retract_breaks_the_resolved_and_exits_3_beside_the_unresolved(
            self, repo, registered):
        _premise(registered, "local", "a local claim", 3, 4)
        _edit(repo, 3, "The parser accepts lenient mode input.")
        self._set_repos(registered, {})
        out, _, code = run_cli("check-sources", "--retract", db_path=registered)
        assert code == 3
        assert "UNRESOLVED" in out
        assert _tv(registered, "local") == "OUT"
        assert _tv(registered, "strict") == "IN"

    def test_repo_narrows_the_check(self, repo, registered):
        _premise(registered, "local", "a local claim", 3, 4)
        _edit(repo, 3, "The parser accepts lenient mode input.")
        result = api.check_sources(repo="docs", db_path=registered)
        assert _broken_ids(result) == ["strict"]
        out, _, _ = run_cli("check-sources", "--repo", "docs", db_path=registered)
        assert "local" not in out


# --- Which roots are trusted: a store away from its sources breaks nothing ---


class TestRoots:

    def test_a_store_copied_away_from_its_sources_retracts_nothing(
            self, repo, db, tmp_path_factory):
        for i in range(5):
            _premise(db, f"n{i}", f"claim {i}", 3, 4)
        copy = tmp_path_factory.mktemp("backup") / "reasons.db"
        copy.write_bytes((repo / "reasons.db").read_bytes())
        result = api.check_sources(retract=True, db_path=str(copy))
        assert result["broken"] == [] and result["went_out"] == []
        assert len(result["unresolved"]) == 5
        assert "agrees with the store" in result["unresolved"][0]["why"]

    def test_a_store_copied_beside_one_unrelated_file_of_a_cited_name_retracts_nothing(
            self, repo, db, tmp_path_factory):
        for i in range(5):
            _write(repo / f"f{i}.md", [f"text of f{i}", "more"])
        _commit(repo)
        for i in range(5):
            _premise(db, f"n{i}", f"claim {i}", 1, 1, source=f"f{i}.md")
        elsewhere = tmp_path_factory.mktemp("elsewhere")
        _write(elsewhere / "f0.md", ["something else entirely", "other"])
        (elsewhere / "reasons.db").write_bytes((repo / "reasons.db").read_bytes())
        result = api.check_sources(retract=True, db_path=str(elsewhere / "reasons.db"))
        assert result["broken"] == [] and result["went_out"] == []
        assert len(result["unresolved"]) == 5

    def test_a_git_root_whose_one_cited_file_changed_is_trusted_by_its_commit(
            self, repo, db):
        _premise(db, "strict", "The parser is strict", 3, 4)
        _edit(repo, 3, "The parser accepts lenient mode input.")
        _commit(repo)
        result = api.check_sources(retract=True, db_path=db)
        assert _broken_ids(result) == ["strict"] and result["unresolved"] == []

    def test_absolute_paths_vouch_only_for_their_own_directory(self, db, tmp_path_factory):
        x = tmp_path_factory.mktemp("x")
        y = tmp_path_factory.mktemp("y")
        _write(x / "a.md", ["x one", "x two"])
        _write(y / "b.md", ["y one", "y two"])
        for nid, path in (("nx", x / "a.md"), ("ny", y / "b.md")):
            _premise(db, nid, f"claim {nid}", 2, 2, source=str(path))
        y.rename(y.parent / (y.name + "-moved"))
        result = api.check_sources(retract=True, db_path=db)
        assert result["broken"] == [] and result["went_out"] == []
        assert [u["node_id"] for u in result["unresolved"]] == ["ny"]

    def test_a_root_holding_four_of_five_cited_files_reports_the_fifth_gone(self, repo, db):
        for name in "abcde":
            _write(repo / f"{name}.md", [f"text of {name}"])
        _commit(repo)
        for name in "abcde":
            _premise(db, name, f"claim {name}", 1, 1, source=f"{name}.md")
        _git(repo, "rm", "-q", "e.md")
        _commit(repo, "remove e.md")
        result = api.check_sources(retract=True, db_path=db)
        assert _broken_ids(result) == ["e"] and result["unresolved"] == []
        assert _evidence(db, "e")[0]["kind"] == "source_gone"

    def test_a_one_part_source_is_not_looked_up_in_the_current_directory(
            self, repo, db, tmp_path_factory, monkeypatch):
        _strict_network(db)
        _write(repo / "other.md", ["a line of its own"])
        _commit(repo)
        _premise(db, "other", "claim on other.md", 1, 1, source="other.md")
        _git(repo, "rm", "-q", "other.md")
        _commit(repo, "remove other.md")
        elsewhere = tmp_path_factory.mktemp("elsewhere")
        _write(elsewhere / "other.md", ["a line of its own"])
        monkeypatch.chdir(elsewhere)
        result = api.check_sources(retract=True, db_path=db)
        assert _broken_ids(result) == ["other"]
        assert _evidence(db, "other")[0]["kind"] == "source_gone"

    def test_a_store_in_an_unrelated_git_repository_is_not_trusted_by_its_pinned_commits(
            self, repo, db, tmp_path_factory):
        # The pins carry commits of the store's own repository. Another
        # repository does not hold them, so the one file of a cited name
        # there, with other content, vouches for nothing.
        _five_cited_files(repo, db, 2)
        assert all(_meta(db, f"n{i}")["pinned_sha"] for i in range(5))
        other = tmp_path_factory.mktemp("unrelated")
        _git(other, "init", "-q")
        _git(other, "config", "user.email", "test@example.com")
        _git(other, "config", "user.name", "Test")
        _write(other / "f0.md", ["another project", "unrelated"])
        _commit(other, "init")
        copy = _store_copied_to(repo, other)
        out, _, code = run_cli("check-sources", "--retract", db_path=copy)
        assert code == 4 and "agrees with the store" in out
        result = api.check_sources(retract=True, db_path=copy)
        assert result["broken"] == [] and result["went_out"] == []
        assert [u["node_id"] for u in result["unresolved"]] == [f"n{i}" for i in range(5)]
        assert [_tv(copy, f"n{i}") for i in range(5)] == ["IN"] * 5


# --- A file that is not there: gone only where git records its removal ---


def _five_lines(i):
    return [f"title {i}", f"the distinct claim number {i}", "}", "", "end"]


def _five_cited_files(repo, db, line):
    """f0.md to f4.md committed in repo, with a node on each pinned to one line."""
    for i in range(5):
        _write(repo / f"f{i}.md", _five_lines(i))
    _commit(repo, "five files")
    for i in range(5):
        _premise(db, f"n{i}", f"claim {i}", line, line, source=f"f{i}.md")


def _store_copied_to(repo, directory):
    """The store of repo copied into directory; the copy's path."""
    copy = directory / "reasons.db"
    copy.write_bytes((repo / "reasons.db").read_bytes())
    return str(copy)


NO_REMOVAL = "no commit reachable from HEAD records its removal"
ANOTHER_FILE = ("a commit removed a file at that path, but the node's record does not show "
                "it was this file")


def _assert_absent_are_unresolved(db, absent, nodes, why=NO_REMOVAL):
    """check-sources --retract exits 4, the nodes on absent files are unresolved
    as absent, for the reason why, and every node is still IN."""
    out, _, code = run_cli("check-sources", "--retract", db_path=db)
    assert code == 4
    assert "is absent from" in out
    assert why in out
    result = api.check_sources(retract=True, db_path=db)
    assert result["broken"] == [] and result["went_out"] == []
    assert [u["node_id"] for u in result["unresolved"]] == absent
    assert all("is absent from" in u["why"] and why in u["why"] for u in result["unresolved"])
    assert [_tv(db, nid) for nid in nodes] == ["IN"] * len(nodes)
    return result


class TestAbsentFile:
    """Absence alone breaks nothing, however the root came to be trusted."""

    FIVE = [f"n{i}" for i in range(5)]

    @pytest.mark.parametrize("shared, line", [("}", 3), ("", 4), ("end", 5)],
                             ids=["brace", "blank", "end"])
    def test_a_root_trusted_by_one_shared_line_retracts_nothing(
            self, repo, db, tmp_path_factory, shared, line):
        _five_cited_files(repo, db, line)
        elsewhere = tmp_path_factory.mktemp("elsewhere")
        _write(elsewhere / "f0.md", ["unrelated", shared, "more"])
        copy = _store_copied_to(repo, elsewhere)
        result = _assert_absent_are_unresolved(copy, self.FIVE[1:], self.FIVE)
        assert [d["node_id"] for d in result["drifted"]] == ["n0"]

    def test_a_root_trusted_by_a_copy_of_one_cited_file_retracts_nothing(
            self, repo, db, tmp_path_factory):
        _five_cited_files(repo, db, 2)
        elsewhere = tmp_path_factory.mktemp("elsewhere")
        _write(elsewhere / "f0.md", _five_lines(0))
        copy = _store_copied_to(repo, elsewhere)
        _assert_absent_are_unresolved(copy, self.FIVE[1:], self.FIVE)

    def test_a_root_trusted_by_an_empty_file_retracts_nothing(
            self, repo, db, tmp_path_factory):
        _write(repo / "__init__.py", [])
        _write(repo / "a.py", ["a = 1"])
        _write(repo / "b.py", ["b = 2"])
        _commit(repo, "a package")
        for nid, name in (("ni", "__init__.py"), ("na", "a.py"), ("nb", "b.py")):
            _premise(db, nid, f"claim on {name}", source=name)
        elsewhere = tmp_path_factory.mktemp("elsewhere")
        _write(elsewhere / "__init__.py", [])
        copy = _store_copied_to(repo, elsewhere)
        _assert_absent_are_unresolved(copy, ["na", "nb"], ["ni", "na", "nb"])

    def test_a_store_copied_into_an_older_checkout_retracts_nothing(
            self, repo, db, tmp_path_factory):
        # f1.md to f4.md were added after the commit checked out: they were
        # never removed, and HEAD does not descend from their pinned commit.
        _write(repo / "f0.md", _five_lines(0))
        _commit(repo, "the first file")
        _five_cited_files(repo, db, 2)
        old = tmp_path_factory.mktemp("older") / "checkout"
        _git(repo, "clone", "-q", str(repo), str(old))
        _git(old, "checkout", "-q", "HEAD~1")
        assert not (old / "f1.md").exists()
        copy = _store_copied_to(repo, old)
        _assert_absent_are_unresolved(copy, self.FIVE[1:], self.FIVE)

    def test_a_store_moved_to_another_directory_of_its_repository_retracts_nothing(
            self, repo, db):
        # The pinned commits are ancestors of HEAD, but they never held the
        # files under this directory.
        _five_cited_files(repo, db, 2)
        (repo / "sub").mkdir()
        _write(repo / "sub" / "f0.md", _five_lines(0))
        copy = _store_copied_to(repo, repo / "sub")
        _assert_absent_are_unresolved(copy, self.FIVE[1:], self.FIVE)

    def test_a_file_removed_by_a_commit_after_the_pinned_commit_is_gone(self, repo, db):
        _five_cited_files(repo, db, 2)
        _write(repo / "later.md", ["a later commit"])
        _commit(repo, "something else")
        _git(repo, "rm", "-q", "f3.md")
        _git(repo, "mv", "f4.md", "renamed.md")
        _commit(repo, "remove one file, rename another")
        out, _, code = run_cli("check-sources", "--retract", db_path=db)
        assert code == 3
        assert "f3.md is gone" in out and "f4.md is gone" in out
        assert "Retracted n3" in out and "Retracted n4" in out
        assert [_tv(db, nid) for nid in self.FIVE] == ["IN", "IN", "IN", "OUT", "OUT"]
        assert [e["kind"] for e in _evidence(db, "n3")] == ["source_gone"]

    def test_a_file_without_a_pinned_commit_removed_by_a_commit_is_gone(self, repo, db):
        _write(repo / "notes.md", ["a note"])
        _commit(repo, "notes")
        _premise(db, "loose", "claim on the notes", source="notes.md")
        _keep_root_trusted(repo, db)
        assert "pinned_sha" not in _meta(db, "loose")
        _git(repo, "rm", "-q", "notes.md")
        _commit(repo, "remove the notes")
        result = api.check_sources(retract=True, db_path=db)
        assert _broken_ids(result) == ["loose"] and result["unresolved"] == []
        assert _evidence(db, "loose")[0]["kind"] == "source_gone"
        assert _tv(db, "loose") == "OUT"

    def test_a_file_without_a_pinned_commit_deleted_in_the_working_tree_alone_is_unresolved(
            self, repo, db):
        # The node of the case above: a committed, unchanged file, cited by
        # its whole-file hash alone. It is deleted and no commit removes it:
        # HEAD's tree still holds it, so history records no removal, though
        # the commit that added it holds a file with the recorded hash.
        _write(repo / "notes.md", ["a note"])
        _commit(repo, "notes")
        _premise(db, "loose", "claim on the notes", source="notes.md")
        _keep_root_trusted(repo, db)
        meta = _meta(db, "loose")
        assert "pinned_sha" not in meta and "pinned_lines" not in meta
        assert api.show_node("loose", db_path=db)["source_hash"]
        (repo / "notes.md").unlink()
        _assert_absent_are_unresolved(db, ["loose"], ["loose", "other"])

    def test_a_file_deleted_in_the_working_tree_alone_is_unresolved(self, repo, db):
        _strict_network(db)
        _keep_root_trusted(repo, db)
        nodes = ["strict", "cache", "parser-safe", "deploy-ok", "other"]
        (repo / "guide.md").unlink()
        _assert_absent_are_unresolved(db, ["cache", "strict"], nodes)
        _git(repo, "rm", "-q", "--cached", "guide.md")  # staged, still in no commit
        _assert_absent_are_unresolved(db, ["cache", "strict"], nodes)

    def test_a_file_never_committed_is_unresolved_when_absent(self, repo, db):
        _keep_root_trusted(repo, db)
        _write(repo / "draft.md", ["a draft"])
        _premise(db, "draft", "claim on the draft", source="draft.md")
        (repo / "draft.md").unlink()
        _assert_absent_are_unresolved(db, ["draft"], ["draft", "other"])

    def test_a_path_history_held_only_as_a_directory_is_unresolved_when_absent(
            self, repo, db):
        # History holds docs/a.md and the removal of docs/: commits touched
        # what was under that name, but none ever held a file named docs.
        (repo / "docs").mkdir()
        _write(repo / "docs" / "a.md", ["a page"])
        _commit(repo, "a directory of docs")
        _git(repo, "rm", "-q", "-r", "docs")
        _commit(repo, "remove the directory")
        _keep_root_trusted(repo, db)
        _write(repo / "docs", ["one file of docs, never committed"])
        _premise(db, "docs", "claim on docs", source="docs")
        assert "pinned_sha" not in _meta(db, "docs")
        (repo / "docs").unlink()
        _assert_absent_are_unresolved(db, ["docs"], ["docs", "other"])

    @pytest.mark.parametrize("pin_from_data", [False, True],
                             ids=["whole-file hash", "pin from data"])
    def test_a_file_put_again_at_a_removed_path_is_unresolved_when_deleted(
            self, repo, db, pin_from_data):
        # A commit removed f.md. The node's file is another one, written at
        # that path afterwards and never committed: no commit removed it.
        _write(repo / "f.md", ["old content"])
        _commit(repo, "a file")
        _git(repo, "rm", "-q", "f.md")
        _commit(repo, "removed long ago")
        _keep_root_trusted(repo, db)
        _write(repo / "f.md", ["line one", "line two"])
        if pin_from_data:
            api.add_node("n", "claim on the new file", source="f.md", db_path=db)
            api.pin_lines("n", 1, 1, lines_hash=hash_lines(repo / "f.md", 1, 1), db_path=db)
            assert not api.show_node("n", db_path=db)["source_hash"]
        else:
            _premise(db, "n", "claim on the new file", source="f.md")
        assert "pinned_sha" not in _meta(db, "n")
        (repo / "f.md").unlink()
        _assert_absent_are_unresolved(db, ["n"], ["n", "other"], ANOTHER_FILE)

    def test_a_one_character_pin_agreeing_with_a_removed_file_by_accident_is_unresolved(
            self, repo, db):
        # The removed f.md and the file written there afterwards share a "}"
        # line, and the node is pinned to it from data, without a commit:
        # pinned text standing in a removed file does not make it the node's.
        _write(repo / "f.md", ["old content", "}"])
        _commit(repo, "a file")
        _git(repo, "rm", "-q", "f.md")
        _commit(repo, "removed long ago")
        _keep_root_trusted(repo, db)
        _write(repo / "f.md", ["new content", "}"])
        api.add_node("n", "claim on the new file", source="f.md", db_path=db)
        api.pin_lines("n", 2, 2, lines_hash=hash_lines(repo / "f.md", 2, 2), db_path=db)
        assert _meta(db, "n")["pinned_lines_hash"] == hashlib.sha256(b"}").hexdigest()
        assert "pinned_sha" not in _meta(db, "n")
        (repo / "f.md").unlink()
        _assert_absent_are_unresolved(db, ["n"], ["n", "other"], ANOTHER_FILE)

    def _hashed_then_pinned_from_data(self, repo, db):
        """notes.md committed; a node with its whole-file hash and a pin from data
        on line 2, without a commit."""
        _keep_root_trusted(repo, db)
        _write(repo / "notes.md", ["Notes", "The rule is alpha.", "End"])
        _commit(repo, "notes")
        _premise(db, "rule", "The rule is alpha", source="notes.md")
        api.pin_lines("rule", 2, 2, lines_hash=hash_lines(repo / "notes.md", 2, 2), db_path=db)
        assert "pinned_sha" not in _meta(db, "rule")

    def test_a_removed_file_that_held_the_pinned_text_is_unresolved_when_its_hash_is_older(
            self, repo, db):
        # The cost of judging by the whole-file hash alone: the file was the
        # node's and a commit removed it, but the hash is of an older version.
        self._hashed_then_pinned_from_data(repo, db)
        _write(repo / "notes.md", ["Notes, revised", "", "The rule is alpha.", "End"])
        _commit(repo, "revise around the rule")
        _git(repo, "rm", "-q", "notes.md")
        _commit(repo, "remove the notes")
        _assert_absent_are_unresolved(db, ["rule"], ["rule", "other"], ANOTHER_FILE)

    def test_a_removed_file_agreeing_in_neither_hash_nor_pinned_text_is_unresolved(
            self, repo, db):
        self._hashed_then_pinned_from_data(repo, db)
        _write(repo / "notes.md", ["Notes, revised", "The rule is beta.", "End"])
        _commit(repo, "change the rule")
        _git(repo, "rm", "-q", "notes.md")
        _commit(repo, "remove the notes")
        _assert_absent_are_unresolved(db, ["rule"], ["rule", "other"], ANOTHER_FILE)


class TestRootOutsideGit:
    """A registered root that holds its files but is no git repository is judged."""

    @pytest.fixture
    def notes(self, tmp_path_factory):
        root = tmp_path_factory.mktemp("notes")
        _write(root / "n.md", ["Notes", "", "The rule is alpha.", "Keep it.", "", "End"])
        _write(root / "o.md", ["Other notes"])
        store = tmp_path_factory.mktemp("store")
        db = str(store / "reasons.db")
        api.init_db(db_path=db)
        api.add_repo("notes", str(root), db_path=db)
        api.add_node("rule", "The rule is alpha", source="notes/n.md", db_path=db)
        api.add_node("loose", "The notes exist", source="notes/n.md", db_path=db)
        api.add_node("dep", "derived", sl="rule", db_path=db)
        api.add_node("other", "Other notes exist", source="notes/o.md", db_path=db)
        api.hash_sources(db_path=db)
        api.pin_lines("rule", 3, 3, db_path=db)
        return root, db

    def test_an_untouched_root_outside_git_is_judged_fresh(self, notes):
        root, db = notes
        result = api.check_sources(db_path=db)
        assert result["unresolved"] == [] and result["checked"] == 3
        _, _, code = run_cli("check-sources", db_path=db)
        assert code == 0

    def test_a_changed_pin_outside_git_breaks(self, notes):
        root, db = notes
        _write(root / "n.md", ["Notes", "", "The rule is beta.", "Keep it.", "", "End"])
        result = api.check_sources(retract=True, db_path=db)
        assert _broken_ids(result) == ["rule"]
        assert [v["node_id"] for v in result["file_changed"]] == ["loose"]
        assert (_tv(db, "rule"), _tv(db, "dep")) == ("OUT", "OUT")

    def test_a_line_inserted_above_outside_git_drifts(self, notes):
        root, db = notes
        _write(root / "n.md", ["Title", "Notes", "", "The rule is alpha.", "Keep it.", "", "End"])
        out, _, code = run_cli("check-sources", "--retract", db_path=db)
        assert code == 4
        assert "DRIFTED rule" in out and "lines 3-3 -> 4-4" in out and "unverified" in out
        assert "now at lines 3-3: |" in out
        assert "proposed pin: reasons pin-lines rule 4 4" in out
        assert "1 drifted (unverified)" in out
        assert _meta(db, "rule")["pinned_lines"] == "3-3" and _tv(db, "rule") == "IN"
        preview = api.review_source("rule", db_path=db)
        assert preview["pin"]["pinned_lines"] == "4-4"
        assert preview["old_text"] == "The rule is alpha."
        assert preview["text_at_old_lines"] == ""
        out, _, _ = run_cli("review-source", "rule", db_path=db)
        assert "now at the old lines 3-3" in out and "at the proposed lines 4-4" in out
        api.review_source("rule", accept=True, reviewer="alice", db_path=db)
        assert _meta(db, "rule")["pinned_lines"] == "4-4"
        assert api.check_sources(db_path=db)["drifted"] == []

    def test_a_root_where_every_cited_file_changed_is_unresolved(self, notes):
        # The cost of trusting a root by content: outside git, with every cited
        # file changed, nothing tells this root from an unrelated directory.
        root, db = notes
        _write(root / "n.md", ["Notes", "", "The rule is beta.", "Keep it.", "", "End"])
        _write(root / "o.md", ["Other notes, rewritten"])
        result = api.check_sources(retract=True, db_path=db)
        assert result["broken"] == [] and result["went_out"] == []
        assert sorted(u["node_id"] for u in result["unresolved"]) == ["loose", "other", "rule"]
        assert "agrees with the store" in result["unresolved"][0]["why"]

    def test_an_absent_file_outside_git_is_unresolved(self, notes):
        root, db = notes
        (root / "o.md").unlink()
        result = _assert_absent_are_unresolved(db, ["other"], ["rule", "loose", "dep", "other"])
        assert result["checked"] == 3

    def test_a_drifted_text_found_twice_is_changed(self, notes):
        root, db = notes
        _write(root / "n.md", ["The rule is alpha.", "Notes", "", "The rule is alpha.",
                               "Keep it.", "", "End"])
        result = api.check_sources(db_path=db)
        assert _broken_ids(result) == ["rule"] and result["drifted"] == []


class TestMoveByLineMapping:

    CODE_A = ["def f(x):", "    if x:", "        return None", "    return x", "",
              "def g(y):", "    if y:", "        return y", "    return y"]

    def test_a_replaced_line_whose_text_appears_elsewhere_is_changed(self, repo, db):
        _write(repo / "code.py", self.CODE_A)
        _commit(repo)
        _premise(db, "f-none", "f returns None for a true x", 3, 3, source="code.py")
        code = list(self.CODE_A)
        code[2] = "        raise ValueError(x)"
        code[7] = "        return None"
        _write(repo / "code.py", code)
        _commit(repo)
        result = api.check_sources(retract=True, db_path=db)
        assert result["moved"] == [] and result["repinned"] == []
        assert _broken_ids(result) == ["f-none"]
        assert _meta(db, "f-none")["pinned_lines"] == "3-3"

    def test_retract_advances_a_fresh_pin_to_head_and_prints_it(self, repo, db):
        _strict_network(db)
        _edit(repo, 8, "Reads flush nothing.")
        sha = _commit(repo)
        out, _, code = run_cli("check-sources", "--retract", db_path=db)
        assert code == 0
        h = _meta(db, "strict")["pinned_lines_hash"]
        assert f"ADVANCED strict  new pin: reasons pin-lines strict 3 4 --lines-hash {h} " \
               f"--sha {sha}" in out
        assert _meta(db, "strict")["pinned_sha"] == sha

    def test_retract_lists_advanced_pins_in_json(self, repo, db):
        _strict_network(db)
        _edit(repo, 8, "Reads flush nothing.")
        sha = _commit(repo)
        out, _, _ = run_cli("check-sources", "--retract", "--format", "json", db_path=db)
        advanced = json.loads(out)["advanced"]
        assert [(p["node_id"], p["pinned_sha"]) for p in advanced] == \
            [("cache", sha), ("strict", sha)]

    def test_no_advance_while_the_file_differs_from_head(self, repo, db):
        _strict_network(db)
        old = _meta(db, "strict")["pinned_sha"]
        _edit(repo, 8, "Reads flush nothing.")
        _commit(repo)
        _edit(repo, 1, "Handbook")  # not committed: HEAD does not hold the file as it is
        assert api.check_sources(retract=True, db_path=db)["advanced"] == []
        assert _meta(db, "strict")["pinned_sha"] == old

    def test_report_mode_never_advances(self, repo, db):
        _strict_network(db)
        old = _meta(db, "strict")["pinned_sha"]
        _edit(repo, 8, "Reads flush nothing.")
        _commit(repo)
        assert api.check_sources(db_path=db)["advanced"] == []
        assert _meta(db, "strict")["pinned_sha"] == old

    def test_a_pin_from_data_without_sha_drifts_on_an_insert(self, repo, db):
        api.add_node("strict", "The parser is strict", source="guide.md", db_path=db)
        out, _, code = run_cli("pin-lines", "strict", "3", "4", "--lines-hash",
                               hash_lines(repo / "guide.md", 3, 4), db_path=db)
        assert code == 0 and "without --sha" in out and "drifted" in out
        _insert(repo, 1, "Title")
        _commit(repo)
        result = api.check_sources(retract=True, db_path=db)
        assert result["broken"] == [] and [d["node_id"] for d in result["drifted"]] == ["strict"]


# --- Review: shown first, acted on only when asked ---


LENIENT = "The parser accepts lenient mode input."


def _broken_strict(repo, db, commit=True):
    _strict_network(db)
    _edit(repo, 3, LENIENT)
    if commit:
        _commit(repo, "lenient")
    api.check_sources(retract=True, db_path=db)


class TestReview:

    def test_review_by_default_shows_and_changes_nothing(self, repo, db):
        _broken_strict(repo, db)
        before = api.export_network(db_path=db)["nodes"]
        result = api.review_source("strict", reviewer="alice", db_path=db)
        assert result["status"] == "preview" and result["restored"] is False
        assert result["would_restore"] is True
        assert result["old_text"] == ("The parser accepts only strict mode input.\n"
                                      "Unknown keys are rejected with an error.")
        assert result["new_text"] == LENIENT + "\nUnknown keys are rejected with an error."
        assert api.export_network(db_path=db)["nodes"] == before
        out, _, code = run_cli("review-source", "strict", db_path=db)
        assert code == 0
        assert "only strict mode input" in out and "lenient mode input" in out
        assert "--accept" in out
        assert api.export_network(db_path=db)["nodes"] == before

    def test_accept_restores_the_node_and_its_dependents(self, repo, db):
        _broken_strict(repo, db)
        sha = _git(repo, "rev-parse", "HEAD")
        result = api.review_source("strict", accept=True, reviewer="alice", db_path=db)
        assert result["restored"] is True
        assert result["went_in"] == ["deploy-ok", "parser-safe", "strict"]
        node = api.show_node("strict", db_path=db)
        meta = node["metadata"]
        assert meta["pinned_lines_hash"] == hash_lines(repo / "guide.md", 3, 4)
        assert meta["pinned_sha"] == sha == result["pin"]["pinned_sha"]
        assert result["uncommitted"] is False
        assert "retract_reason" not in meta and "retract_token" not in meta
        record = meta["source_break"]
        assert (record["status"], record["reviewed_by"]) == ("reviewed", "alice")
        assert record["reviewed_at"] == node["reviewed_at"]
        assert api.check_sources(db_path=db)["broken"] == []

    def test_accept_and_keep_out_together_are_refused(self, repo, db):
        _broken_strict(repo, db)
        with pytest.raises(ValueError, match="either"):
            api.review_source("strict", accept=True, keep_out=True, db_path=db)
        _, err, code = run_cli("review-source", "strict", "--accept", "--keep-out",
                               db_path=db)
        assert code == 2 or code == 1

    def test_accept_restores_only_what_this_feature_broke(self, repo, db):
        _strict_network(db)
        api.retract_node("cache", reason="cache claim withdrawn", db_path=db)
        _edit(repo, 3, LENIENT)
        api.check_sources(retract=True, db_path=db)
        result = api.review_source("strict", accept=True, reviewer="alice", db_path=db)
        assert result["went_in"] == ["parser-safe", "strict"]
        assert (_tv(db, "cache"), _tv(db, "deploy-ok")) == ("OUT", "OUT")
        assert _meta(db, "cache")["retract_reason"] == "cache claim withdrawn"

    def test_a_node_retracted_by_hand_beforehand_is_not_reasserted(self, repo, db):
        _strict_network(db)
        api.retract_node("strict", reason="withdrawn by the author", db_path=db)
        _edit(repo, 3, LENIENT)
        api.check_sources(retract=True, db_path=db)
        result = api.review_source("strict", accept=True, reviewer="alice", db_path=db)
        assert result["restored"] is False
        assert "not retracted by check-sources" in result["not_restored_why"]
        assert _tv(db, "strict") == "OUT"
        meta = _meta(db, "strict")
        assert meta["retract_reason"] == "withdrawn by the author"
        assert meta["pinned_lines_hash"] == hash_lines(repo / "guide.md", 3, 4)

    def test_a_hand_retraction_in_the_same_second_after_the_break_holds(self, repo, db):
        _broken_strict(repo, db)
        api.retract_node("strict", reason="wrong in any case", db_path=db)
        out, _, _ = run_cli("review-source", "strict", db_path=db)
        assert "would not restore: it was retracted again after the break" in out
        out, _, _ = run_cli("review-source", "strict", "--accept", "--by", "alice",
                            db_path=db)
        assert "Not restored: it was retracted again after the break " \
               "(wrong in any case)." in out
        assert (_tv(db, "strict"), _meta(db, "strict")["retract_reason"]) == \
            ("OUT", "wrong in any case")

    def test_keep_out(self, repo, db):
        _broken_strict(repo, db)
        result = api.review_source("strict", keep_out=True, reviewer="alice",
                                   note="lenient mode is the default now", db_path=db)
        assert result["restored"] is False and result["status"] == "kept_out"
        assert (_tv(db, "strict"), _tv(db, "parser-safe")) == ("OUT", "OUT")
        meta = _meta(db, "strict")
        assert meta["source_break"]["status"] == "kept_out"
        assert "no longer holds" in meta["retract_reason"]
        assert "lenient mode is the default now" in meta["retract_reason"]
        assert "retract_token" not in meta
        assert api.awaiting_review(db_path=db) == []
        assert api.check_sources(retract=True, db_path=db)["broken"] == []

    def test_keep_out_on_an_in_node_retracts_it(self, repo, db):
        _strict_network(db)
        result = api.review_source("strict", keep_out=True, reviewer="alice", db_path=db)
        assert result["went_out"] == ["deploy-ok", "parser-safe", "strict"]

    def test_a_second_change_after_review_breaks_again(self, repo, db):
        _broken_strict(repo, db)
        api.review_source("strict", accept=True, reviewer="alice", db_path=db)
        _edit(repo, 4, "Unknown keys are ignored.")
        _commit(repo)
        result = api.check_sources(retract=True, db_path=db)
        assert _broken_ids(result) == ["strict"]
        record = _meta(db, "strict")["source_break"]
        assert record["status"] == "awaiting_review" and "reviewed_by" not in record
        assert _tv(db, "deploy-ok") == "OUT"

    def test_accept_is_refused_for_a_gone_file(self, repo, db):
        _strict_network(db)
        _keep_root_trusted(repo, db)
        _git(repo, "rm", "-q", "guide.md")
        _commit(repo, "remove guide.md")
        api.check_sources(retract=True, db_path=db)
        with pytest.raises(ValueError, match="not found"):
            api.review_source("strict", accept=True, reviewer="alice", db_path=db)
        api.review_source("strict", keep_out=True, reviewer="alice", db_path=db)
        assert [r["node_id"] for r in api.awaiting_review(db_path=db)] == ["cache"]

    def test_without_the_old_text_accept_asks_for_lines(self, repo, db):
        _keep_root_trusted(repo, db)
        api.add_node("strict", "The parser is strict", source="guide.md", db_path=db)
        api.pin_lines("strict", 3, 4, lines_hash=hash_lines(repo / "guide.md", 3, 4),
                      sha="deadbeef" * 5, db_path=db)
        _insert(repo, 1, "Title")
        _edit(repo, 4, LENIENT)
        _commit(repo)
        api.check_sources(retract=True, db_path=db)
        preview = api.review_source("strict", db_path=db)
        assert preview["old_text"] is None and preview["pin"] is None
        with pytest.raises(ValueError, match="--lines"):
            api.review_source("strict", accept=True, reviewer="alice", db_path=db)
        assert _meta(db, "strict")["pinned_lines"] == "3-4"
        result = api.review_source("strict", accept=True, lines=(4, 5), reviewer="alice",
                                   db_path=db)
        assert result["restored"] is True
        assert _meta(db, "strict")["pinned_lines"] == "4-5"

    def test_old_text_is_found_when_the_pin_numbers_a_newer_file(self, repo, db):
        # Pinned while an insertion above was not committed: the numbers count
        # the working file, the pinned commit holds the text two lines higher.
        _insert(repo, 1, "Title")
        _insert(repo, 1, "Preface")
        _premise(db, "strict", "The parser is strict", 5, 6)
        assert _meta(db, "strict")["pinned_sha"] == _git(repo, "rev-parse", "HEAD")
        _edit(repo, 5, LENIENT)
        _commit(repo)
        api.check_sources(retract=True, db_path=db)
        preview = api.review_source("strict", db_path=db)
        assert preview["old_text"] == ("The parser accepts only strict mode input.\n"
                                       "Unknown keys are rejected with an error.")

    def test_accept_re_pins_to_given_lines(self, repo, db):
        _broken_strict(repo, db)
        api.review_source("strict", accept=True, lines=(4, 4), reviewer="alice", db_path=db)
        meta = _meta(db, "strict")
        assert meta["pinned_lines"] == "4-4"
        assert meta["pinned_lines_hash"] == hash_lines(repo / "guide.md", 4, 4)
        assert _tv(db, "strict") == "IN"

    def test_accept_says_when_the_new_pin_is_not_committed(self, repo, db):
        _broken_strict(repo, db, commit=False)
        result = api.review_source("strict", accept=True, reviewer="alice", db_path=db)
        assert result["uncommitted"] is True

    def test_awaiting_review_lists_only_the_unreviewed(self, repo, db):
        _strict_network(db)
        _edit(repo, 3, LENIENT)
        _edit(repo, 7, "The cache is flushed on idle.")
        api.check_sources(retract=True, db_path=db)
        assert [r["node_id"] for r in api.awaiting_review(db_path=db)] == ["cache", "strict"]
        api.review_source("cache", accept=True, reviewer="alice", db_path=db)
        assert [r["node_id"] for r in api.awaiting_review(db_path=db)] == ["strict"]

    def test_cli_accept_prints_the_cascade_and_the_pin(self, repo, db):
        _broken_strict(repo, db)
        out, err, code = run_cli("review-source", "strict", "--accept", "--by", "alice",
                                 db_path=db)
        assert code == 0, err
        h = hash_lines(repo / "guide.md", 3, 4)
        assert f"reasons pin-lines strict 3 4 --lines-hash {h}" in out
        assert "Restored strict" in out and "[+] parser-safe" in out

    def test_cli_pending_and_keep_out(self, repo, db):
        _broken_strict(repo, db)
        out, _, code = run_cli("review-source", "--pending", db_path=db)
        assert code == 0 and "strict" in out
        out, _, code = run_cli("review-source", "strict", "--keep-out", "--by", "alice",
                               db_path=db)
        assert code == 0 and "kept OUT" in out
        out, _, _ = run_cli("review-source", "--pending", db_path=db)
        assert "strict" not in out

    def test_cli_review_refuses_pg(self, repo, db):
        _, err, code = run_cli("--pg", "postgresql://localhost/none", "review-source", "x")
        assert code == 1 and "not supported with --pg" in err

    def test_listing_order_does_not_depend_on_the_hash_seed(self, repo, db):
        _write(repo / "many.md", [f"line {i}" for i in range(1, 15)])
        _commit(repo)
        for i in range(12):
            _premise(db, f"n{i:02d}", f"Claim {i}", i + 1, i + 1, source="many.md")
        _strict_network(db)
        _write(repo / "many.md", [f"edited {i}" for i in range(1, 15)])
        _edit(repo, 3, "Gone too.")

        def run(seed, *args):
            proc = subprocess.run(
                [sys.executable, "-c", "from reasons.cli import main; main()",
                 "--db", db, *args],
                capture_output=True, text=True, cwd=repo,
                env={**os.environ, "PYTHONHASHSEED": seed})
            return proc.stdout

        reports = [run(seed, "check-sources", "--format", "json") for seed in ("0", "1", "2")]
        assert reports[0] and reports[0] == reports[1] == reports[2]
        run("0", "check-sources", "--retract")
        pendings = [run(seed, "review-source", "--pending") for seed in ("0", "1", "2")]
        assert pendings[0] and pendings[0] == pendings[1] == pendings[2]
        names = [line.split()[0] for line in pendings[0].splitlines()
                 if line.startswith("  ") and not line.startswith("   ")]
        assert names == sorted(names) and len(names) == 13


# --- Export and import keep the pins and the break ---


class TestRoundTrip:

    def test_export_import_keeps_the_pin_and_the_break(self, repo, db, tmp_path_factory):
        _broken_strict(repo, db)
        path = tmp_path_factory.mktemp("copy") / "network.json"
        path.write_text(json.dumps(api.export_network(db_path=db)))
        db2 = str(repo / "copy.db")
        api.init_db(db_path=db2)
        api.import_json(str(path), db_path=db2)
        a, b = api.show_node("strict", db_path=db), api.show_node("strict", db_path=db2)
        for key in ("pinned_lines", "pinned_lines_hash", "pinned_sha", "source_break",
                    "retract_reason", "retract_token"):
            assert a["metadata"][key] == b["metadata"][key]
        assert b["truth_value"] == "OUT"
        assert [r["node_id"] for r in api.awaiting_review(db_path=db2)] == ["strict"]
        result = api.review_source("strict", accept=True, reviewer="alice", db_path=db2)
        assert result["restored"] is True
        assert _tv(db2, "parser-safe") == "IN"


# --- A store rebuilt from data at every build ---


class TestRebuiltStore:

    def _build(self, repo, name, pin_args):
        """Build a fresh store from data, as a build would: add, then pin from data."""
        db = str(repo / name)
        api.init_db(db_path=db)
        api.add_node("strict", "The parser is strict", source="guide.md", db_path=db)
        api.add_node("parser-safe", "Bad input cannot reach the core", sl="strict",
                     db_path=db)
        out, err, code = run_cli(*pin_args, db_path=db)
        assert code == 0, err
        return db

    @staticmethod
    def _pin_args(out):
        line = [x for x in out.splitlines() if "reasons pin-lines" in x][0]
        return line.split("reasons ", 1)[1].split()

    def test_a_pin_from_data_breaks_at_a_later_commit(self, repo):
        # Commit A: the claim is written and pinned; the pin is kept in the data.
        sha_a = _git(repo, "rev-parse", "HEAD")
        db_a = str(repo / "a.db")
        api.init_db(db_path=db_a)
        api.add_node("strict", "The parser is strict", source="guide.md", db_path=db_a)
        out, _, _ = run_cli("pin-lines", "strict", "3", "4", db_path=db_a)
        pin_args = self._pin_args(out)
        assert pin_args[-1] == sha_a

        # Commit B: the cited lines change. A fresh build with the pin from A.
        _edit(repo, 3, LENIENT)
        sha_b = _commit(repo, "lenient")
        db_b = self._build(repo, "b.db", pin_args)
        out, _, code = run_cli("check-sources", "--retract", db_path=db_b)
        assert code == 3
        assert (_tv(db_b, "strict"), _tv(db_b, "parser-safe")) == ("OUT", "OUT")
        record = _meta(db_b, "strict")["source_break"]
        assert record["evidence"][0]["kind"] == "pinned_text_changed"
        assert record["commit_seen"] == sha_b

        # Review shows, then accepts, and prints the new pin to paste into the data.
        out, _, _ = run_cli("review-source", "strict", db_path=db_b)
        assert _tv(db_b, "strict") == "OUT"
        out, err, code = run_cli("review-source", "strict", "--accept", "--by", "alice",
                                 db_path=db_b)
        assert code == 0, err
        assert (_tv(db_b, "strict"), _tv(db_b, "parser-safe")) == ("IN", "IN")
        new_args = self._pin_args(out)
        assert new_args[-1] == sha_b

        # Commit C: lines move. A build with the pin from B re-pins and prints it.
        _insert(repo, 1, "Title")
        sha_c = _commit(repo, "title")
        db_c = self._build(repo, "c.db", new_args)
        out, _, code = run_cli("check-sources", "--retract", db_path=db_c)
        assert code == 0 and _tv(db_c, "parser-safe") == "IN"
        moved_args = self._pin_args(out)
        assert moved_args[2:4] == ["4", "5"] and moved_args[-1] == sha_c

        # The next build, with the moved pin, is fresh.
        db_d = self._build(repo, "d.db", moved_args)
        result = api.check_sources(retract=True, db_path=db_d)
        assert result["broken"] == result["moved"] == []


# --- explain and show print the evidence ---


class TestEvidenceShown:

    def test_explain_gives_the_evidence_of_a_changed_pin(self, repo, db):
        _broken_strict(repo, db)
        [step] = api.explain_node("strict", db_path=db)["steps"]
        assert step["reason"] == "retracted premise"
        assert step["source_break"]["evidence"][0]["kind"] == "pinned_text_changed"
        evidence = _evidence(db, "strict")[0]
        out, _, code = run_cli("explain", "strict", db_path=db)
        assert code == 0
        assert "text of lines 3-4 of guide.md changed" in out
        assert f"lines hash {evidence['old_hash']} -> {evidence['new_hash']}" in out
        assert "awaiting review: reasons review-source strict" in out

    def test_explain_on_a_broken_derived_node_gives_the_evidence(self, repo, db):
        api.add_node("q", "A premise", db_path=db)
        api.add_node("dq", "Derived, and resting on line 7", sl="q", source="guide.md",
                     db_path=db)
        api.hash_sources(db_path=db)
        api.pin_lines("dq", 7, 7, db_path=db)
        _edit(repo, 7, "The cache is flushed on idle.")
        api.check_sources(retract=True, db_path=db)
        assert _tv(db, "dq") == "OUT"
        steps = api.explain_node("dq", db_path=db)["steps"]
        assert steps[0]["reason"] == "retracted"
        assert "source_break" in steps[0]
        out, _, _ = run_cli("explain", "dq", db_path=db)
        assert "failed: \n" not in out + "\n" and "— failed: " not in out
        assert "text of lines 7-7 of guide.md changed" in out

    def test_show_gives_the_evidence(self, repo, db):
        _broken_strict(repo, db)
        out, _, code = run_cli("show", "strict", db_path=db)
        assert code == 0
        assert "Source break (awaiting review):" in out
        assert "text of lines 3-4 of guide.md changed" in out
        assert "commit seen:" in out

    def test_explain_after_review_says_nothing_of_the_break(self, repo, db):
        _broken_strict(repo, db)
        api.review_source("strict", accept=True, reviewer="alice", db_path=db)
        [step] = api.explain_node("strict", db_path=db)["steps"]
        assert step["reason"] == "premise" and "source_break" not in step


# --- Property: random edits and reviews against a short oracle ---


def _labels_from_definition(db):
    """Labels recomputed from the definition: a premise is IN unless retracted;
    a derived node is IN when one of its justifications holds (to a fixpoint)."""
    nodes = api.export_network(db_path=db)["nodes"]
    labels = {nid: "OUT" if n["truth_value"] == "OUT" and not n["justifications"] else "IN"
              for nid, n in nodes.items()}
    for _ in range(len(nodes) + 1):
        new = dict(labels)
        for nid, n in nodes.items():
            if n["justifications"]:
                new[nid] = "IN" if any(
                    all(labels.get(a) == "IN" for a in j["antecedents"])
                    and all(labels.get(o) != "IN" for o in j["outlist"])
                    for j in n["justifications"]) else "OUT"
        if new == labels:
            break
        labels = new
    return labels


@pytest.mark.parametrize("seed", range(20))
def test_random_edits_and_reviews_match_the_oracle(tmp_path, seed):
    rng = random.Random(seed)
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "test@example.com")
    _git(tmp_path, "config", "user.name", "Test")
    fresh = iter(f"line {n}" for n in range(10**6))
    lines = [next(fresh) for _ in range(10)]
    _write(tmp_path / "s.md", lines)
    _commit(tmp_path)
    db = str(tmp_path / "reasons.db")
    api.init_db(db_path=db)

    # Oracle, apart from the implementation. Every line of the file is
    # distinct, so git's line mapping has one answer: a pinned line that an
    # edit replaces or deletes is changed, any other pinned line has moved to
    # where its text stands (re-pinned, since every edit is committed). The
    # "false move" replaces a pinned line and puts its old text at least two
    # lines away: changed, though the text stands once elsewhere. Each premise
    # has its pinned text and line and a state: "in", "broken" (by
    # check-sources) or "out" (by a person, never restored).
    pin, state, pending = {}, {}, set()
    for i in range(3):
        k = rng.randrange(len(lines)) + 1
        api.add_node(f"p{i}", f"Premise {i}", source="s.md", db_path=db)
        api.pin_lines(f"p{i}", k, k, db_path=db)
        pin[f"p{i}"] = (lines[k - 1], k)
        state[f"p{i}"] = "in"
    api.add_node("d", "Both", sl="p0,p1", db_path=db)
    api.add_node("e", "All", sl="d,p2", db_path=db)

    for _ in range(25):
        op = rng.choice(["edit", "edit", "edit", "false_move", "review", "preview",
                         "keep_out", "retract"])
        p = f"p{rng.randrange(3)}"
        if op in ("edit", "false_move"):
            touched = None
            k = rng.randrange(len(lines))
            kind = "false_move" if op == "false_move" else rng.choice(
                ["replace", "insert", "delete"])
            if kind == "false_move" and state[p] == "in":
                k = pin[p][1] - 1
                old_text = lines[k]
                lines[k] = next(fresh)
                # At least two unchanged lines between the old and the new place,
                # so that no line mapping keeps the old line.
                far = [j for j in range(len(lines) + 1) if j >= k + 3 or j <= k - 2]
                if far:
                    lines.insert(rng.choice(far), old_text)
                touched = old_text
            elif kind == "replace" or kind == "false_move":
                touched, lines[k] = lines[k], next(fresh)
            elif kind == "insert":
                lines.insert(k, next(fresh))
            elif len(lines) > 1:
                touched = lines.pop(k)
            _write(tmp_path / "s.md", lines)
            _commit(tmp_path)
            api.check_sources(retract=True, db_path=db)
            for q in state:
                text, k = pin[q]
                if state[q] != "in":
                    continue
                if text == touched:
                    state[q] = "broken"
                    pending.add(q)
                else:
                    pin[q] = (text, lines.index(text) + 1)
        elif op == "review":
            k = rng.randrange(len(lines)) + 1
            api.review_source(p, accept=True, lines=(k, k), reviewer="r", db_path=db)
            pin[p] = (lines[k - 1], k)
            if state[p] == "broken":
                state[p] = "in"
            pending.discard(p)
        elif op == "preview":
            before = api.export_network(db_path=db)["nodes"]
            api.review_source(p, reviewer="r", db_path=db)
            assert api.export_network(db_path=db)["nodes"] == before
        elif op == "keep_out":
            api.review_source(p, keep_out=True, reviewer="r", db_path=db)
            state[p] = "out"
            pending.discard(p)
        else:
            api.retract_node(p, reason="by hand", db_path=db)
            state[p] = "out"

        expected = {q: "IN" if s == "in" else "OUT" for q, s in state.items()}
        expected["d"] = "IN" if expected["p0"] == expected["p1"] == "IN" else "OUT"
        expected["e"] = "IN" if expected["d"] == expected["p2"] == "IN" else "OUT"
        actual = {nid: n["truth_value"]
                  for nid, n in api.export_network(db_path=db)["nodes"].items()}
        assert actual == expected, (seed, op, p, lines)
        assert actual == _labels_from_definition(db)
        assert [r["node_id"] for r in api.awaiting_review(db_path=db)] == sorted(pending)
        for q in state:
            if state[q] == "in":
                assert _meta(db, q)["pinned_lines"] == f"{pin[q][1]}-{pin[q][1]}", (seed, q)
