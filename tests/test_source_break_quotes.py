"""Quotation evidence for check-sources: a quotation breaks a node only when gone.

A quotation in a node's text is recorded as seen when check-sources
--retract (or review-source --accept) finds it in the node's sources. Only a
seen quotation that is no longer found breaks the node; one never found is
reported as unverified and never breaks it.
"""

import pytest

from reasons import api
from tests.test_cli import run_cli
from tests.test_source_break import (
    GUIDE, _commit, _edit, _git, _insert, _meta, _premise, _tv, _write,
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
        assert f'reasons record-quotes cache --quote "{QUOTE}"' in out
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
        _premise(db, "cache", QUOTED + " and «Reads never flush the cache.»")
        api.check_sources(retract=True, db_path=db)
        _edit(repo, 7, "The cache is flushed on every second write.")
        api.check_sources(retract=True, db_path=db)
        out, _, code = run_cli("review-source", "cache", "--accept", "--by", "alice",
                               db_path=db)
        assert code == 0
        assert 'new record: reasons record-quotes cache --quote "Reads never flush the cache."' \
            in out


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
        assert code == 0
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
