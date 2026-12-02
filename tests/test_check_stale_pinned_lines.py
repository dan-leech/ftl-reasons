"""Staleness that follows a node's pinned lines instead of its whole file."""

import hashlib
import subprocess

import pytest

from reasons import api
from reasons.check_stale import (
    check_stale,
    file_lines_changed_since,
    hash_file,
    hash_lines,
    hash_sources,
    map_lines_through_hunks,
    pin_lines,
    pin_update,
)
from reasons.network import Network

from tests.test_cli import run_cli


def _lines(n):
    return [f"line {i}" for i in range(1, n + 1)]


def _write(path, lines):
    path.write_text("\n".join(lines) + "\n")


def _git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, capture_output=True, check=True)


def _commit(repo, message="change"):
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", message)


@pytest.fixture
def repo(tmp_path):
    """A git repository holding source.md with ten numbered lines."""
    _git(tmp_path, "init")
    _git(tmp_path, "config", "user.email", "test@example.com")
    _git(tmp_path, "config", "user.name", "Test")
    _write(tmp_path / "source.md", _lines(10))
    _commit(tmp_path, "init")
    return tmp_path


def _pinned_net(repo, start=3, end=4):
    net = Network()
    net.add_node("n", "A claim about two lines", source="source.md",
                 source_hash=hash_file(repo / "source.md"))
    pin_lines(net, "n", start, end, db_dir=repo)
    return net


def _check(net, repo, git_aware=False, upgrade_hashes=False):
    results, upgraded, bumped = check_stale(
        net, db_dir=repo, git_aware=git_aware, upgrade_hashes=upgrade_hashes)
    return results


class TestHashesStored:

    def test_pin_lines_stores_lines_hash(self, repo):
        net = _pinned_net(repo, 3, 4)
        meta = net.nodes["n"].metadata
        assert meta["pinned_lines_hash"] == hash_lines(repo / "source.md", 3, 4)

    def test_hash_lines_ignores_text_outside_the_range(self, repo):
        before = hash_lines(repo / "source.md", 3, 4)
        lines = _lines(10)
        lines[7] = "edited"
        _write(repo / "source.md", lines)
        assert hash_lines(repo / "source.md", 3, 4) == before
        assert hash_lines(repo / "source.md", 7, 8) != before

    def test_hash_sources_stores_lines_hash(self, repo):
        net = Network()
        net.add_node("n", "claim", source="source.md")
        net.nodes["n"].metadata["pinned_lines"] = "2-3"
        hash_sources(net, db_dir=repo)
        assert net.nodes["n"].metadata["pinned_lines_hash"] == hash_lines(
            repo / "source.md", 2, 3)

    def test_hash_sources_force_refreshes_lines_hash(self, repo):
        net = _pinned_net(repo, 3, 4)
        lines = _lines(10)
        lines[2] = "edited"
        _write(repo / "source.md", lines)
        hash_sources(net, db_dir=repo, force=True)
        assert net.nodes["n"].metadata["pinned_lines_hash"] == hash_lines(
            repo / "source.md", 3, 4)

    def test_pin_update_refreshes_lines_hash(self, repo):
        net = _pinned_net(repo, 3, 4)
        lines = _lines(10)
        lines[2] = "edited"
        _write(repo / "source.md", lines)
        _commit(repo)
        pin_update(net, ["n"], db_dir=repo)
        assert net.nodes["n"].metadata["pinned_lines_hash"] == hash_lines(
            repo / "source.md", 3, 4)


@pytest.mark.parametrize("git_aware", [False, True], ids=["hash", "git"])
class TestPinnedStaleness:
    """The content-hash path and the --git path give the same verdicts."""

    def test_fresh_after_edit_elsewhere(self, repo, git_aware):
        net = _pinned_net(repo, 3, 4)
        lines = _lines(10)
        lines[7] = "edited"
        _write(repo / "source.md", lines)
        _commit(repo)
        assert _check(net, repo, git_aware) == []

    def test_stale_after_edit_inside_lines(self, repo, git_aware):
        net = _pinned_net(repo, 3, 4)
        lines = _lines(10)
        lines[3] = "edited"
        _write(repo / "source.md", lines)
        _commit(repo)
        results = _check(net, repo, git_aware)
        assert [r["reason"] for r in results] == ["content_changed"]
        assert results[0]["pinned_lines"] == "3-4"

    def test_stale_after_insertion_inside_lines(self, repo, git_aware):
        net = _pinned_net(repo, 3, 4)
        lines = _lines(10)
        lines.insert(3, "inserted between the pinned lines")
        _write(repo / "source.md", lines)
        _commit(repo)
        results = _check(net, repo, git_aware)
        assert [r["reason"] for r in results] == ["content_changed"]

    def test_moved_after_insertion_above(self, repo, git_aware):
        net = _pinned_net(repo, 3, 4)
        _write(repo / "source.md", ["new a", "new b"] + _lines(10))
        _commit(repo)
        results = _check(net, repo, git_aware)
        assert len(results) == 1
        moved = results[0]
        assert moved["reason"] == "lines_moved"
        assert moved["old_lines"] == "3-4"
        assert moved["new_lines"] == "5-6"
        assert moved["matches"] == 1
        # A moved node keeps its pin until the user re-pins it.
        assert net.nodes["n"].metadata["pinned_lines"] == "3-4"

    def test_fresh_after_append(self, repo, git_aware):
        net = _pinned_net(repo, 3, 4)
        with (repo / "source.md").open("a") as f:
            f.write("appended 1\nappended 2\n")
        _commit(repo)
        assert _check(net, repo, git_aware) == []

    def test_unpinned_node_stale_on_any_edit(self, repo, git_aware):
        net = Network()
        net.add_node("n", "claim", source="source.md",
                     source_hash=hash_file(repo / "source.md"))
        if git_aware:
            net.nodes["n"].metadata["pinned_sha"] = _head(repo)
        lines = _lines(10)
        lines[7] = "edited"
        _write(repo / "source.md", lines)
        _commit(repo)
        results = _check(net, repo, git_aware)
        assert [r["reason"] for r in results] == ["content_changed"]
        assert "pinned_lines" not in results[0]
        assert "pinned_lines_hash" not in net.nodes["n"].metadata


def _head(repo):
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo,
                          capture_output=True, text=True).stdout.strip()


class TestMovedDuplicates:

    def test_text_in_two_places_keeps_the_nearest(self, tmp_path):
        _write(tmp_path / "source.md", ["a", "b", "x", "y", "c", "d", "e", "f"])
        net = Network()
        net.add_node("n", "claim", source="source.md",
                     source_hash=hash_file(tmp_path / "source.md"))
        pin_lines(net, "n", 3, 4, db_dir=tmp_path)
        _write(tmp_path / "source.md",
               ["new", "a", "b", "changed", "y", "c", "x", "y", "d",
                "e", "f", "g", "x", "y"])
        results = _check(net, tmp_path)
        assert len(results) == 1
        assert results[0]["reason"] == "lines_moved"
        assert results[0]["new_lines"] == "7-8"
        assert results[0]["matches"] == 2


class TestBackfill:

    def _old_pin(self, repo):
        """A node pinned before lines hashes existed: lines but no hash."""
        net = Network()
        net.add_node("n", "claim", source="source.md",
                     source_hash=hash_file(repo / "source.md"))
        net.nodes["n"].metadata["pinned_lines"] = "3-4"
        return net

    def test_upgrade_hashes_backfills_when_file_unchanged(self, repo):
        net = self._old_pin(repo)
        assert _check(net, repo, upgrade_hashes=True) == []
        assert net.nodes["n"].metadata["pinned_lines_hash"] == hash_lines(
            repo / "source.md", 3, 4)
        lines = _lines(10)
        lines[7] = "edited"
        _write(repo / "source.md", lines)
        assert _check(net, repo) == []

    def test_no_backfill_without_flag(self, repo):
        net = self._old_pin(repo)
        _check(net, repo)
        assert "pinned_lines_hash" not in net.nodes["n"].metadata

    def test_no_backfill_when_file_changed(self, repo):
        net = self._old_pin(repo)
        lines = _lines(10)
        lines[7] = "edited"
        _write(repo / "source.md", lines)
        results = _check(net, repo, upgrade_hashes=True)
        # Without a lines hash the whole file decides, as before.
        assert [r["reason"] for r in results] == ["content_changed"]
        assert "pinned_lines_hash" not in net.nodes["n"].metadata

    def test_api_counts_unhashed_and_backfilled(self, repo):
        db = str(repo / "reasons.db")
        api.init_db(db_path=db)
        api.add_node("n", "claim", source="source.md", db_path=db)
        api.hash_sources(db_path=db)
        with api._with_network(db, write=True) as net:
            net.nodes["n"].metadata["pinned_lines"] = "3-4"
        before = api.check_stale(db_path=db)
        assert before["lines_unhashed"] == 1
        assert before["lines_backfilled"] == 0
        after = api.check_stale(upgrade_hashes=True, db_path=db)
        assert after["lines_unhashed"] == 0
        assert after["lines_backfilled"] == 1


class TestGitLineMapping:

    def test_insertion_inside_range_counts_as_change(self, repo):
        sha = _head(repo)
        lines = _lines(10)
        lines.insert(3, "inserted")
        _write(repo / "source.md", lines)
        assert file_lines_changed_since(repo / "source.md", sha, 3, 4)

    def test_insertion_above_is_not_a_change(self, repo):
        sha = _head(repo)
        _write(repo / "source.md", ["new"] + _lines(10))
        assert not file_lines_changed_since(repo / "source.md", sha, 3, 4)

    def test_git_path_without_lines_hash_moved_is_stale_as_before(self, repo):
        net = Network()
        net.add_node("n", "claim", source="source.md",
                     source_hash=hash_file(repo / "source.md"))
        net.nodes["n"].metadata["pinned_sha"] = _head(repo)
        net.nodes["n"].metadata["pinned_lines"] = "3-4"
        _write(repo / "source.md", ["new a", "new b"] + _lines(10))
        _commit(repo)
        results, upgraded, bumped = check_stale(net, db_dir=repo, git_aware=True)
        # Not fresh at the pinned numbers: nothing stored, the whole file decides.
        assert [r["reason"] for r in results] == ["content_changed"]
        assert "pinned_lines_hash" not in net.nodes["n"].metadata
        assert bumped == 0

    def test_git_path_bumps_sha_and_backfills_lines_hash(self, repo):
        net = Network()
        net.add_node("n", "claim", source="source.md",
                     source_hash=hash_file(repo / "source.md"))
        net.nodes["n"].metadata["pinned_sha"] = _head(repo)
        net.nodes["n"].metadata["pinned_lines"] = "3-4"
        lines = _lines(10)
        lines[7] = "edited"
        _write(repo / "source.md", lines)
        _commit(repo)
        results, upgraded, bumped = check_stale(net, db_dir=repo, git_aware=True)
        assert results == []
        assert bumped == 1
        meta = net.nodes["n"].metadata
        assert meta["pinned_sha"] == _head(repo)
        assert meta["pinned_lines_hash"] == hash_lines(repo / "source.md", 3, 4)


class TestCli:

    def _setup(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        db = str(tmp_path / "reasons.db")
        _write(tmp_path / "log.md", _lines(10))
        run_cli("init", db_path=db)
        run_cli("add", "n", "claim", "--source", "log.md", db_path=db)
        run_cli("hash-sources", db_path=db)
        run_cli("pin-lines", "n", "3", "4", db_path=db)
        return db

    def test_moved_is_reported_and_not_stale(self, tmp_path, monkeypatch):
        db = self._setup(tmp_path, monkeypatch)
        _write(tmp_path / "log.md", ["new a", "new b"] + _lines(10))
        out, err, code = run_cli("check-stale", db_path=db)
        assert code == 0
        assert "MOVED  n" in out
        assert "3-4 -> 5-6" in out
        assert "0 fresh, 1 moved, 0 stale (of 1 checked)" in out

    def test_edit_elsewhere_is_fresh(self, tmp_path, monkeypatch):
        db = self._setup(tmp_path, monkeypatch)
        lines = _lines(10)
        lines[7] = "edited"
        _write(tmp_path / "log.md", lines)
        out, err, code = run_cli("check-stale", db_path=db)
        assert code == 0
        assert "All 1 nodes with sources are fresh." in out

    def test_edit_inside_is_stale(self, tmp_path, monkeypatch):
        db = self._setup(tmp_path, monkeypatch)
        lines = _lines(10)
        lines[2] = "edited"
        _write(tmp_path / "log.md", lines)
        out, err, code = run_cli("check-stale", db_path=db)
        assert code == 1
        assert "STALE  n" in out
        assert "lines: 3-4" in out
        assert "0 fresh, 1 stale (of 1 checked)" in out


def _legacy_pin(repo, start=3, end=4):
    """A node pinned to lines and to the current commit, with no lines hash."""
    net = Network()
    net.add_node("n", "claim", source="source.md",
                 source_hash=hash_file(repo / "source.md"))
    net.nodes["n"].metadata["pinned_sha"] = _head(repo)
    net.nodes["n"].metadata["pinned_lines"] = f"{start}-{end}"
    return net


def _verdict(results):
    if not results:
        return ("fresh",)
    r = results[0]
    return (r["reason"], r.get("new_lines"))


EDITS = {
    "edit elsewhere": lambda: _edit(7, "edited"),
    "edit inside": lambda: _edit(3, "edited"),
    "insert inside": lambda: _lines_with(lambda l: l.insert(3, "inserted")),
    "insert above": lambda: ["new a", "new b"] + _lines(10),
    "append": lambda: _lines(10) + ["appended"],
    "cut and paste below": lambda: _lines(10)[:2] + _lines(10)[4:7]
        + _lines(10)[2:4] + _lines(10)[7:],
    "copy stays in place": lambda: ["line 3", "line 4"] + _lines(10),
}


def _edit(index, text):
    lines = _lines(10)
    lines[index] = text
    return lines


def _lines_with(change):
    lines = _lines(10)
    change(lines)
    return lines


@pytest.mark.parametrize("edit", sorted(EDITS))
def test_git_path_without_lines_hash_agrees_on_fresh_only(tmp_path, edit):
    """--git on a pin with no lines hash stores the pinned text's hash and
    reads the node fresh exactly where the hash path with a lines hash
    reads it fresh; otherwise it stores nothing and the whole file
    decides, as before."""
    verdicts = {}
    stored = None
    for mode in ("hash", "git-legacy"):
        repo = tmp_path / mode
        repo.mkdir()
        _git(repo, "init")
        _git(repo, "config", "user.email", "test@example.com")
        _git(repo, "config", "user.name", "Test")
        _write(repo / "source.md", _lines(10))
        _commit(repo, "init")
        net = _pinned_net(repo) if mode == "hash" else _legacy_pin(repo)
        _write(repo / "source.md", EDITS[edit]())
        _commit(repo)
        verdicts[mode] = _verdict(_check(net, repo, git_aware=(mode != "hash")))
        if mode == "git-legacy":
            stored = net.nodes["n"].metadata.get("pinned_lines_hash")
    if verdicts["hash"] == ("fresh",):
        assert verdicts["git-legacy"] == ("fresh",)
        assert stored == hashlib.sha256(b"line 3\nline 4").hexdigest()
    else:
        assert verdicts["git-legacy"] == ("content_changed", None)
        assert stored is None


def test_git_path_pin_numbered_after_its_commit_stores_nothing(repo):
    """A pin whose numbers refer to a file newer than pinned_sha (pin-lines
    run on an already pinned node under an earlier version)."""
    net = Network()
    net.add_node("n", "claim about line 3 and 4", source="source.md",
                 source_hash=hash_file(repo / "source.md"))
    net.nodes["n"].metadata["pinned_sha"] = _head(repo)
    _write(repo / "source.md", ["new a", "new b"] + _lines(10))
    _commit(repo, "top")
    net.nodes["n"].metadata["pinned_lines"] = "5-6"  # now "line 3", "line 4"
    results, upgraded, bumped = check_stale(net, db_dir=repo, git_aware=True)
    assert _verdict(results) == ("content_changed", None)
    assert "pinned_lines_hash" not in net.nodes["n"].metadata
    assert bumped == 0


def test_git_path_final_newline_added_is_fresh(repo):
    (repo / "source.md").write_text("\n".join(_lines(4)))  # no final newline
    _commit(repo)
    net = _legacy_pin(repo, 3, 4)
    (repo / "source.md").write_text("\n".join(_lines(4)) + "\n")
    _commit(repo)
    assert _check(net, repo, git_aware=True) == []


class TestPinOutsideFile:

    def test_pin_past_the_end_is_refused(self, repo):
        net = Network()
        net.add_node("n", "claim", source="source.md")
        with pytest.raises(ValueError, match="10 lines"):
            pin_lines(net, "n", 12, 13, db_dir=repo)
        assert "pinned_lines" not in net.nodes["n"].metadata

    def test_cli_refuses_pin_past_the_end(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        db = str(tmp_path / "reasons.db")
        _write(tmp_path / "log.md", _lines(10))
        run_cli("init", db_path=db)
        run_cli("add", "n", "claim", "--source", "log.md", db_path=db)
        out, err, code = run_cli("pin-lines", "n", "10", "11", db_path=db)
        assert code == 1
        assert "outside" in err

    @pytest.mark.parametrize("git_aware", [False, True], ids=["hash", "git"])
    def test_existing_pin_past_the_end_is_stale_on_any_edit(self, repo, git_aware):
        net = _legacy_pin(repo, 12, 13)
        _check(net, repo, git_aware, upgrade_hashes=True)
        assert "pinned_lines_hash" not in net.nodes["n"].metadata
        _write(repo / "source.md", _edit(0, "edited"))
        _commit(repo)
        assert _verdict(_check(net, repo, git_aware)) == ("content_changed", None)

    def test_short_slice_lines_hash_is_not_fresh(self, repo):
        net = _legacy_pin(repo, 12, 13)
        net.nodes["n"].metadata["pinned_lines_hash"] = hashlib.sha256(b"").hexdigest()
        _write(repo / "source.md", _edit(0, "edited"))
        assert _verdict(_check(net, repo)) == ("content_changed", None)

    def test_trailing_blank_line_removed_is_stale(self, tmp_path):
        (tmp_path / "source.md").write_text("\n".join(_lines(10)) + "\n\n")
        net = Network()
        net.add_node("n", "claim", source="source.md",
                     source_hash=hash_file(tmp_path / "source.md"))
        pin_lines(net, "n", 11, 11, db_dir=tmp_path)
        _write(tmp_path / "source.md", _lines(10))
        assert _verdict(_check(net, tmp_path)) == ("content_changed", None)


class TestBinaryAndUndecodable:

    def _binary(self, edit_line=None):
        lines = [l.encode() for l in _lines(10)]
        lines[6] = b"bin\x00ary"
        if edit_line is not None:
            lines[edit_line] = b"edited"
        return b"\n".join(lines) + b"\n"

    def test_pin_lines_stores_no_lines_hash_for_a_binary_file(self, repo):
        (repo / "source.md").write_bytes(self._binary())
        net = Network()
        net.add_node("n", "claim", source="source.md")
        result = pin_lines(net, "n", 3, 4, db_dir=repo)
        assert "pinned_lines_hash" not in net.nodes["n"].metadata
        assert result["lines_hash"] is False

    @pytest.mark.parametrize("git_aware", [False, True], ids=["hash", "git"])
    def test_binary_file_with_pinned_line_changed_is_stale(self, repo, git_aware):
        (repo / "source.md").write_bytes(self._binary())
        _commit(repo)
        net = _legacy_pin(repo, 3, 4)
        (repo / "source.md").write_bytes(self._binary(edit_line=3))
        _commit(repo)
        assert _verdict(_check(net, repo, git_aware)) == ("content_changed", None)
        assert "pinned_lines_hash" not in net.nodes["n"].metadata

    def test_non_utf8_diff_does_not_crash_git_path(self, repo):
        lines = [l.encode() for l in _lines(10)]
        lines[7] = b"caf\xe9"
        (repo / "source.md").write_bytes(b"\n".join(lines) + b"\n")
        _commit(repo)
        net = _legacy_pin(repo, 3, 4)
        _write(repo / "source.md", _edit(7, "cafe"))
        _commit(repo)
        # The pinned version is not UTF-8, so the whole file decides.
        assert _verdict(_check(net, repo, git_aware=True)) == ("content_changed", None)

    def test_file_lines_changed_since_reads_non_utf8_diff(self, repo):
        sha = _head(repo)
        lines = [l.encode() for l in _lines(10)]
        lines[7] = b"caf\xe9"
        (repo / "source.md").write_bytes(b"\n".join(lines) + b"\n")
        assert not file_lines_changed_since(repo / "source.md", sha, 3, 4)
        assert file_lines_changed_since(repo / "source.md", sha, 7, 8)


class TestMapLinesThroughHunks:
    """(old_start, old_count, new_start, new_count) hunks against lines 3-4."""

    @pytest.mark.parametrize("hunk, expected", [
        ((8, 1, 8, 1), (3, 4)),      # change below
        ((1, 1, 1, 1), (3, 4)),      # change above, same size
        ((0, 0, 1, 2), (5, 6)),      # insertion at the top
        ((2, 0, 3, 1), (4, 5)),      # insertion just above
        ((3, 0, 4, 1), None),        # insertion between 3 and 4
        ((4, 0, 5, 1), (3, 4)),      # insertion just below
        ((1, 2, 1, 0), (1, 2)),      # deletion above
        ((4, 1, 4, 1), None),        # change of line 4
        ((2, 2, 2, 2), None),        # change overlapping line 3
    ])
    def test_hunk(self, hunk, expected):
        assert map_lines_through_hunks([hunk], 3, 4) == expected


class TestPinLinesRehashesFile:

    def test_pin_lines_with_existing_sha_refreshes_file_hash(self, repo):
        net = _legacy_pin(repo, 3, 4)
        _write(repo / "source.md", _edit(3, "edited"))
        pin_lines(net, "n", 3, 4, db_dir=repo)
        assert net.nodes["n"].source_hash == hash_file(repo / "source.md")
        _write(repo / "source.md", _lines(10))  # revert: lines 3-4 differ again
        assert _verdict(_check(net, repo)) == ("content_changed", None)


class TestUnhashableAfterTheFact:

    def test_file_lines_changed_since_on_a_binary_diff_says_changed(self, repo):
        sha = _head(repo)
        lines = [l.encode() for l in _lines(10)]
        lines[7] = b"bin\x00ary"
        (repo / "source.md").write_bytes(b"\n".join(lines) + b"\n")
        assert file_lines_changed_since(repo / "source.md", sha, 3, 4)

    def test_rehash_of_a_file_turned_binary_drops_the_lines_hash(self, repo):
        net = _pinned_net(repo, 3, 4)
        assert net.nodes["n"].metadata["pinned_lines_hash"]
        lines = [l.encode() for l in _lines(10)]
        lines[7] = b"bin\x00ary"
        (repo / "source.md").write_bytes(b"\n".join(lines) + b"\n")
        hash_sources(net, db_dir=repo, force=True)
        assert "pinned_lines_hash" not in net.nodes["n"].metadata
