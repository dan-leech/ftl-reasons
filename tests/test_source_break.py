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
