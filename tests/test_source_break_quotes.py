"""Quotation evidence for check-sources: a quotation breaks a node only when gone.

A quotation in a node's text is recorded as seen when check-sources
--retract (or review-source --accept) finds it in the node's sources. Only a
seen quotation that is no longer found breaks the node; one never found is
reported as unverified and never breaks it.
"""

import os

import pytest

from reasons import api, check_quotes
from reasons.command_scope import cache as command_scope_cache, command_scope
from tests.test_cli import run_cli
from reasons.check_stale import hash_lines
from tests.test_source_break import (
    ANOTHER_FILE, GUIDE, NO_REMOVAL, _commit, _edit, _git, _insert, _keep_root_trusted, _meta,
    _premise, _tv, _write,
)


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

QUOTED = "The guide says «The cache is flushed on every write.»"
NEVER = "The guide says «The cache is never flushed at all.»"


def _broken_ids(result):
    return [v["node_id"] for v in result["broken"]]


class TestQuotations:

    def test_a_quotation_never_found_is_unverified_and_never_breaks(self, repo, db):
        _premise(db, "never", NEVER)
        result = api.check_sources(retract=True, db_path=db)
        assert result["broken"] == []
        assert [u["node_id"] for u in result["unverified"]] == ["never"]
        assert _tv(db, "never") == "IN"
        assert "quotations_seen" not in _meta(db, "never")

    def test_a_seen_quotation_that_is_gone_breaks(self, repo, db):
        _keep_root_trusted(repo, db)
        _premise(db, "cache", QUOTED)
        api.add_node("fast", "Writes are durable", sl="cache", db_path=db)
        api.check_sources(retract=True, db_path=db)
        assert _meta(db, "cache")["quotations_seen"] == ["The cache is flushed on every write."]
        _edit(repo, 7, "The cache is flushed on every second write.")
        result = api.check_sources(retract=True, db_path=db)
        assert _broken_ids(result) == ["cache"]
        assert (_tv(db, "cache"), _tv(db, "fast")) == ("OUT", "OUT")
        [evidence] = _meta(db, "cache")["source_break"]["evidence"]
        assert evidence["kind"] == "quotation_missing"
        assert evidence["quote"] == "The cache is flushed on every write."

    def test_report_mode_records_nothing(self, repo, db):
        _premise(db, "cache", QUOTED)
        api.check_sources(db_path=db)
        assert "quotations_seen" not in _meta(db, "cache")
        _edit(repo, 7, "The cache is flushed on every second write.")
        assert api.check_sources(retract=True, db_path=db)["broken"] == []

    def test_a_seen_quotation_that_moved_does_not_break(self, repo, db):
        _premise(db, "cache", QUOTED)
        api.check_sources(retract=True, db_path=db)
        _insert(repo, 1, "Title")
        _commit(repo)
        assert api.check_sources(retract=True, db_path=db)["broken"] == []

    def test_accept_takes_the_quotations_as_they_stand(self, repo, db):
        _keep_root_trusted(repo, db)
        _premise(db, "cache", QUOTED)
        api.check_sources(retract=True, db_path=db)
        _edit(repo, 7, "The cache is flushed on every second write.")
        api.check_sources(retract=True, db_path=db)
        result = api.review_source("cache", accept=True, reviewer="alice", db_path=db)
        assert result["restored"] is True
        assert _meta(db, "cache")["quotations_seen"] == []
        result = api.check_sources(retract=True, db_path=db)
        assert result["broken"] == [] and _tv(db, "cache") == "IN"
        assert [u["node_id"] for u in result["unverified"]] == ["cache"]

    def test_explain_gives_the_quotation_that_is_gone(self, repo, db):
        _keep_root_trusted(repo, db)
        _premise(db, "cache", QUOTED)
        api.check_sources(retract=True, db_path=db)
        _edit(repo, 7, "The cache is flushed on every second write.")
        api.check_sources(retract=True, db_path=db)
        out, _, _ = run_cli("explain", "cache", db_path=db)
        assert 'quotation not found in guide.md: "The cache is flushed on every write."' in out


QUOTE = "The cache is flushed on every write."


class TestRecordFromData:

    def test_record_quotes_records_the_quotations_found_now(self, repo, db):
        _premise(db, "cache", QUOTED)
        _premise(db, "never", NEVER)
        out, _, code = run_cli("record-quotes", "cache", db_path=db)
        assert code == 0
        assert _meta(db, "cache")["quotations_seen"] == [QUOTE]
        assert f'reasons record-quotes cache --was-seen --quote "{QUOTE}"' in out
        out, _, code = run_cli("record-quotes", "never", db_path=db)
        assert code == 0 and "never found" in out
        assert _meta(db, "never").get("quotations_seen", []) == []

    def test_record_quotes_takes_the_record_from_data(self, repo, db):
        _premise(db, "cache", QUOTED)
        _, _, code = run_cli("record-quotes", "cache", "--quote", QUOTE, db_path=db)
        assert code == 0
        assert _meta(db, "cache")["quotations_seen"] == [QUOTE]

    def test_a_quote_from_data_must_be_in_the_node_text(self, repo, db):
        _premise(db, "cache", QUOTED)
        _, err, code = run_cli("record-quotes", "cache", "--quote", "Something else entirely",
                               db_path=db)
        assert code == 1 and "not a quotation in the text" in err

    def test_accept_prints_the_record_for_the_data(self, repo, db):
        _keep_root_trusted(repo, db)
        _premise(db, "cache", QUOTED + " and «Reads never flush the cache.»")
        api.check_sources(retract=True, db_path=db)
        _edit(repo, 7, "The cache is flushed on every second write.")
        api.check_sources(retract=True, db_path=db)
        out, _, code = run_cli("review-source", "cache", "--accept", "--by", "alice",
                               db_path=db)
        assert code == 0
        assert 'new record: reasons record-quotes cache --was-seen ' \
            '--quote "Reads never flush the cache."' in out


class TestRebuiltStoreWithAQuotation:

    def _build(self, repo, name, record_args):
        db = str(repo / name)
        api.init_db(db_path=db)
        api.add_node("cache", QUOTED, source="guide.md", db_path=db)
        api.add_node("fast", "Writes are durable", sl="cache", db_path=db)
        api.hash_sources(db_path=db)
        if record_args:
            _, err, code = run_cli(*record_args, db_path=db)
            assert code == 0, err
        return db

    @staticmethod
    def _record_args(out):
        import shlex
        line = [x for x in out.splitlines() if "reasons record-quotes" in x][0]
        return shlex.split(line.split("reasons ", 1)[1])

    def test_a_record_from_data_breaks_at_a_later_commit(self, repo):
        # Commit A: the quotation is found and recorded; the record is kept in data.
        db_a = self._build(repo, "a.db", None)
        out, _, _ = run_cli("record-quotes", "cache", db_path=db_a)
        record_args = self._record_args(out)

        # Commit B: the quoted line changes. A fresh build with the record from A.
        _edit(repo, 7, "The cache is flushed on every second write.")
        _commit(repo, "second write")
        db_b = self._build(repo, "b.db", record_args)
        out, _, code = run_cli("check-sources", "--retract", db_path=db_b)
        assert code == 3
        assert (_tv(db_b, "cache"), _tv(db_b, "fast")) == ("OUT", "OUT")
        assert _meta(db_b, "cache")["source_break"]["evidence"][0]["kind"] == \
            "quotation_missing"

        # Without the record, the same build breaks nothing: the quotation was never seen.
        db_n = self._build(repo, "n.db", None)
        assert api.check_sources(retract=True, db_path=db_n)["broken"] == []

        # Review accepts; the new record (no quotation found) is printed for the data.
        out, err, code = run_cli("review-source", "cache", "--accept", "--by", "alice",
                                 db_path=db_b)
        assert code == 0, err
        assert (_tv(db_b, "cache"), _tv(db_b, "fast")) == ("IN", "IN")
        new_args = self._record_args(out)
        assert new_args == ["record-quotes", "cache", "--none"]
        db_c = self._build(repo, "c.db", new_args)
        assert api.check_sources(retract=True, db_path=db_c)["broken"] == []


GONE_LINE = "The cache is flushed on every second write."


def _second_quoted_file(repo, db):
    """A second cited file whose recorded quotation stays found, so that the
    store's directory stays trusted when guide.md changes (no hash-sources)."""
    _write(repo / "other.md", ["Other: the log is rotated every night."])
    api.add_node("other", "It says «the log is rotated every night.»", source="other.md",
                 db_path=db)
    run_cli("record-quotes", "other", db_path=db)


class TestBuiltAsAUserDoes:
    """No hash-sources call: add --source, record-quotes, then check."""

    def test_a_gone_quotation_on_a_node_never_hashed_breaks_without_a_crash(self, repo, db):
        _second_quoted_file(repo, db)
        api.add_node("cache", QUOTED, source="guide.md", db_path=db)
        api.add_node("fast", "Writes are durable", sl="cache", db_path=db)
        assert _meta(db, "cache").get("pinned_lines") is None
        _, err, code = run_cli("record-quotes", "cache", db_path=db)
        assert code == 0, err
        _edit(repo, 7, GONE_LINE)
        out, err, code = run_cli("check-sources", "--retract", db_path=db)
        assert code == 3, err
        assert (_tv(db, "cache"), _tv(db, "fast")) == ("OUT", "OUT")

    def test_a_gone_quotation_through_add_source_only(self, repo, db):
        api.add_node("cache", QUOTED, db_path=db)
        api.add_source("cache", "guide.md", db_path=db)
        run_cli("record-quotes", "cache", db_path=db)
        assert _meta(db, "cache")["quotations_seen"] == [QUOTE]
        _edit(repo, 7, GONE_LINE)
        out, err, code = run_cli("check-sources", "--retract", db_path=db)
        assert code == 3, err
        assert _tv(db, "cache") == "OUT"


class TestWasSeen:

    def test_a_given_quotation_not_found_now_is_refused(self, repo, db):
        api.add_node("cache", QUOTED, source="guide.md", db_path=db)
        _edit(repo, 7, GONE_LINE)
        _, err, code = run_cli("record-quotes", "cache", "--quote", QUOTE, db_path=db)
        assert code == 1 and "--was-seen" in err
        assert "quotations_seen" not in _meta(db, "cache")

    def test_with_was_seen_it_is_recorded_and_breaks_at_the_next_check(self, repo, db):
        _second_quoted_file(repo, db)
        api.add_node("cache", QUOTED, source="guide.md", db_path=db)
        _edit(repo, 7, GONE_LINE)
        _, err, code = run_cli("record-quotes", "cache", "--was-seen", "--quote", QUOTE,
                               db_path=db)
        assert code == 0, err
        assert _broken_ids(api.check_sources(db_path=db)) == ["cache"]

    def test_was_seen_is_checked_against_the_pinned_commit(self, repo, db):
        api.add_node("cache", "It says «The cache is flushed on every third write.»",
                     source="guide.md", db_path=db)
        api.pin_lines("cache", 7, 7, db_path=db)
        _, err, code = run_cli("record-quotes", "cache", "--was-seen", "--quote",
                               "The cache is flushed on every third write.", db_path=db)
        assert code == 1 and "not in guide.md at" in err

    def test_a_straight_apostrophe_against_a_curly_one_is_refused(self, repo, db):
        _write(repo / "rule.md", ["The rule: it’s flushed on write, always."])
        _commit(repo)
        api.add_node("n3", 'The rule says "it\'s flushed on write, always"',
                     source="rule.md", db_path=db)
        _, err, code = run_cli("record-quotes", "n3", "--quote",
                               "it's flushed on write, always", db_path=db)
        assert code == 1 and "not found" in err
        assert _tv(db, "n3") == "IN"
        assert api.check_sources(retract=True, db_path=db)["broken"] == []

    def test_the_printed_record_carries_was_seen(self, repo, db):
        api.add_node("cache", QUOTED, source="guide.md", db_path=db)
        out, _, _ = run_cli("record-quotes", "cache", db_path=db)
        assert f'reasons record-quotes cache --was-seen --quote "{QUOTE}"' in out


class TestPinAndQuotationTogether:

    def test_a_drifted_pin_with_its_quotation_found_is_drifted_not_broken(self, repo, db):
        api.add_node("cache", QUOTED, source="guide.md", db_path=db)
        api.pin_lines("cache", 7, 7, lines_hash=hash_lines(repo / "guide.md", 7, 7),
                      db_path=db)
        run_cli("record-quotes", "cache", db_path=db)
        _insert(repo, 1, "Title")
        _commit(repo)
        result = api.check_sources(retract=True, db_path=db)
        assert result["broken"] == []
        assert [d["node_id"] for d in result["drifted"]] == ["cache"]
        assert _tv(db, "cache") == "IN"

    def test_a_fresh_pin_with_its_quotation_gone_is_broken(self, repo, db):
        api.add_node("cache", QUOTED, source="guide.md", db_path=db)
        api.pin_lines("cache", 3, 4, db_path=db)
        run_cli("record-quotes", "cache", db_path=db)
        _edit(repo, 7, GONE_LINE)
        _commit(repo)
        result = api.check_sources(retract=True, db_path=db)
        assert _broken_ids(result) == ["cache"]
        assert [e["kind"] for e in _meta(db, "cache")["source_break"]["evidence"]] == \
            ["quotation_missing"]


class TestTrustByQuotation:

    def test_a_recorded_quotation_found_makes_its_root_trusted(self, repo, db, tmp_path_factory):
        root = tmp_path_factory.mktemp("notes")
        _write(root / "a.md", ["Alpha: the cache is flushed on every write.", "end"])
        _write(root / "b.md", ["Beta: reads never flush the cache at all.", "end"])
        api.add_repo("notes", str(root), db_path=db)
        api.add_node("a", "It says «the cache is flushed on every write.»",
                     source="notes/a.md", db_path=db)
        api.add_node("b", "It says «reads never flush the cache at all.»",
                     source="notes/b.md", db_path=db)
        run_cli("record-quotes", "a", db_path=db)
        run_cli("record-quotes", "b", db_path=db)
        _write(root / "b.md", ["Beta: reads flush the cache now.", "end"])
        result = api.check_sources(retract=True, db_path=db)
        assert _broken_ids(result) == ["b"] and result["unresolved"] == []

    def test_a_store_copied_beside_a_file_of_a_cited_name_breaks_no_quotation(
            self, repo, db, tmp_path_factory):
        api.add_node("cache", QUOTED, source="guide.md", db_path=db)
        run_cli("record-quotes", "cache", db_path=db)
        elsewhere = tmp_path_factory.mktemp("elsewhere")
        _write(elsewhere / "guide.md", ["an unrelated guide"])
        (elsewhere / "reasons.db").write_bytes((repo / "reasons.db").read_bytes())
        result = api.check_sources(retract=True, db_path=str(elsewhere / "reasons.db"))
        assert result["broken"] == [] and result["went_out"] == []
        assert [u["node_id"] for u in result["unresolved"]] == ["cache"]

    def test_an_absent_file_under_a_root_trusted_by_a_quotation_is_unresolved(
            self, repo, db, tmp_path_factory):
        # The root is outside git, so nothing records that b.md was removed;
        # the quotation found in a.md is all that makes the root trusted.
        root = tmp_path_factory.mktemp("notes")
        _write(root / "a.md", ["Alpha: the cache is flushed on every write.", "end"])
        _write(root / "b.md", ["Beta: reads never flush the cache at all.", "end"])
        api.add_repo("notes", str(root), db_path=db)
        api.add_node("a", "It says «the cache is flushed on every write.»",
                     source="notes/a.md", db_path=db)
        api.add_node("b", "It says «reads never flush the cache at all.»",
                     source="notes/b.md", db_path=db)
        api.pin_lines("b", 1, 1, db_path=db)
        run_cli("record-quotes", "a", db_path=db)
        run_cli("record-quotes", "b", db_path=db)
        assert not api.show_node("a", db_path=db)["source_hash"]
        assert "pinned_lines" not in _meta(db, "a")
        (root / "b.md").unlink()
        out, _, code = run_cli("check-sources", "--retract", db_path=db)
        assert code == 4 and "b.md is absent from" in out and NO_REMOVAL in out
        result = api.check_sources(retract=True, db_path=db)
        assert result["broken"] == [] and result["went_out"] == []
        assert [u["node_id"] for u in result["unresolved"]] == ["b"]
        assert result["checked"] == 2
        assert (_tv(db, "a"), _tv(db, "b")) == ("IN", "IN")

    def test_a_file_put_again_at_a_removed_path_is_unresolved_under_a_quotation_trusted_root(
            self, repo, db):
        # A commit removed f.md; the node's file was written there afterwards
        # and never committed. Only the quotation found in other.md makes the
        # store's directory trusted.
        _write(repo / "f.md", ["old content"])
        _commit(repo, "a file")
        _git(repo, "rm", "-q", "f.md")
        _commit(repo, "removed long ago")
        _second_quoted_file(repo, db)
        _write(repo / "f.md", ["Line one of the new file.", "line two"])
        api.add_node("n", "It says «Line one of the new file.»", source="f.md", db_path=db)
        api.pin_lines("n", 1, 1, lines_hash=hash_lines(repo / "f.md", 1, 1), db_path=db)
        run_cli("record-quotes", "n", db_path=db)
        assert _meta(db, "n")["quotations_seen"] == ["Line one of the new file."]
        assert "pinned_sha" not in _meta(db, "n")
        assert not api.show_node("other", db_path=db)["source_hash"]
        (repo / "f.md").unlink()
        out, _, code = run_cli("check-sources", "--retract", db_path=db)
        assert code == 4 and "f.md is absent from" in out and ANOTHER_FILE in out
        result = api.check_sources(retract=True, db_path=db)
        assert result["broken"] == [] and result["went_out"] == []
        assert [u["node_id"] for u in result["unresolved"]] == ["n"]
        assert (_tv(db, "n"), _tv(db, "other")) == ("IN", "IN")

    def test_a_node_never_read_whose_quoted_file_a_commit_removed_is_unresolved(
            self, repo, db):
        # Nothing of the file was recorded for the node but its quotation, so
        # no removed file can be shown to be the node's.
        _second_quoted_file(repo, db)
        api.add_node("cache", QUOTED, source="guide.md", db_path=db)
        run_cli("record-quotes", "cache", db_path=db)
        assert not api.show_node("cache", db_path=db)["source_hash"]
        _git(repo, "rm", "-q", "guide.md")
        _commit(repo, "remove the guide")
        out, err, code = run_cli("check-sources", "--retract", db_path=db)
        assert code == 4, err
        assert "guide.md is absent from" in out and ANOTHER_FILE in out
        assert (_tv(db, "cache"), _tv(db, "other")) == ("IN", "IN")


class TestIndexesKeptAcrossCalls:
    """Within one command or batch (a command scope) check_quotes keeps a
    file's index and serves it only for the text it was built from;
    nothing is kept outside a scope."""

    @pytest.fixture
    def built(self, monkeypatch):
        counts = []
        index = check_quotes._FileIndex

        class Counting(index):
            def __init__(self, raw):
                counts.append(1)
                super().__init__(raw)
        monkeypatch.setattr(check_quotes, "_FileIndex", Counting)
        return counts

    def test_an_unchanged_file_is_indexed_once_in_a_scope(self, repo, db, built):
        _premise(db, "cache", QUOTED)
        _premise(db, "reads", "The guide says «Reads never flush the cache.»")
        with command_scope():
            assert api.record_quotes("cache", db_path=db)["quotations_seen"] == [QUOTE]
            assert api.record_quotes("reads", db_path=db)["quotations_seen"] == \
                ["Reads never flush the cache."]
        assert len(built) == 1

    def test_a_batch_keeps_the_index_and_drops_it_at_its_end(self, repo, db, built, tmp_path):
        _premise(db, "cache", QUOTED)
        _premise(db, "reads", "The guide says «Reads never flush the cache.»")
        steps = tmp_path / "steps.jsonl"
        steps.write_text('["record-quotes", "cache"]\n["record-quotes", "reads"]\n')
        _, _, code = run_cli("batch", str(steps), db_path=db)
        assert code == 0 and len(built) == 1
        _, _, code = run_cli("batch", str(steps), db_path=db)
        assert code == 0 and len(built) == 2
        assert command_scope_cache("quotation_indexes") is None

    def test_nothing_is_kept_outside_a_scope(self, repo, db, built):
        _premise(db, "cache", QUOTED)
        api.record_quotes("cache", db_path=db)
        api.record_quotes("cache", db_path=db)
        assert len(built) == 2

    def test_a_file_rewritten_with_its_size_and_time_kept_is_read_again(self, repo, db, built):
        _premise(db, "cache", QUOTED)
        with command_scope():
            found = api.check_quotes(node_id="cache", db_path=db)
            assert found["nodes"][0]["quotations"][0]["status"] == "FOUND"
            path = repo / "guide.md"
            before = os.stat(path)
            path.write_text(path.read_text().replace("on every write.", "on every wrote."))
            os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
            after = os.stat(path)
            assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)
            gone = api.check_quotes(node_id="cache", db_path=db)
            assert gone["nodes"][0]["quotations"][0]["status"] == "MISSING"
        assert len(built) == 2


def test_one_nodes_extra_sources_are_its_entry_of_the_whole_read(repo, db):
    _premise(db, "cache", QUOTED)
    _premise(db, "never", NEVER)
    _premise(db, "bare", "No source added")
    api.add_source("cache", "other.md", label="second", db_path=db)
    api.add_source("cache", "third.md", db_path=db)
    api.add_source("never", "other.md", db_path=db)
    whole = api._extra_sources(db)
    for nid in ("cache", "never", "bare", "absent"):
        assert api._extra_sources(db, nid) == ({nid: whole[nid]} if nid in whole else {})
    assert len(whole["cache"]) == 3
