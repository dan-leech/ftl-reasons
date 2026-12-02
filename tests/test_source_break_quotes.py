"""Quotation evidence for check-sources: a quotation breaks a node only when gone.

A quotation in a node's text is recorded as seen when check-sources
--retract (or review-source --accept) finds it in the node's sources. Only a
seen quotation that is no longer found breaks the node; one never found is
reported as unverified and never breaks it.
"""

from reasons import api
from tests.test_cli import run_cli
from tests.test_source_break import (  # noqa: F401  (fixtures)
    _commit, _edit, _insert, _meta, _premise, _tv, db, repo,
)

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
