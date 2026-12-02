"""Tests for check-quotes: quotations in belief text checked against source files."""

import json
import sys
from io import StringIO
from unittest.mock import patch

import pytest

from reasons import api
from reasons.check_quotes import (
    CollapsedText,
    extract_quotations,
    parse_line_range,
    split_pieces,
    split_source_lines,
)
from reasons.cli import main


GUIDE = """Guide

The parser accepts only strict
mode input.
Unknown keys are rejected with an error.

Cache
The cache is flushed on every write and never on read.
"""

RU = """Заголовок

Система хранит только проверенные утверждения.
"""


@pytest.fixture
def workdir(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "guide.md").write_text(GUIDE)
    (tmp_path / "docs" / "ru.md").write_text(RU, encoding="utf-8")
    return tmp_path


@pytest.fixture
def db_path(workdir):
    path = str(workdir / "reasons.db")
    api.init_db(db_path=path)
    return path


def run_cli(*args, db_path=None):
    argv = ["reasons"]
    if db_path:
        argv += ["--db", db_path]
    argv += list(args)
    stdout, stderr = StringIO(), StringIO()
    with patch.object(sys, "argv", argv), \
         patch.object(sys, "stdout", stdout), \
         patch.object(sys, "stderr", stderr):
        try:
            main()
        except SystemExit as e:
            return stdout.getvalue(), stderr.getvalue(), e.code
    return stdout.getvalue(), stderr.getvalue(), 0


def _quotes(result, node_id):
    for node in result["nodes"]:
        if node["node_id"] == node_id:
            return node["quotations"]
    raise AssertionError(f"{node_id} not in result")


class TestExtractQuotations:

    def test_three_kinds_of_marks(self):
        text = 'A «first quotation here», a “second quotation here” and "third quotation here".'
        assert extract_quotations(text) == [
            "first quotation here",
            "second quotation here",
            "third quotation here",
        ]

    def test_short_quotations_skipped(self):
        assert extract_quotations('the "short" one') == []
        assert extract_quotations('the "short" one', min_length=5) == ["short"]

    def test_whitespace_collapsed(self):
        text = "«spread   over\n  two lines»"
        assert extract_quotations(text) == ["spread over two lines"]

    def test_nested_quotation_is_part_of_outer(self):
        text = "He wrote «the mode “strict” is the only one» in the guide."
        assert extract_quotations(text) == ["the mode “strict” is the only one"]

    def test_nested_guillemets(self):
        text = "«outer text «inner text» more outer»"
        assert extract_quotations(text) == ["outer text «inner text» more outer"]

    def test_straight_quotes_inside_guillemets(self):
        text = '«the key "mode" selects the parser»'
        assert extract_quotations(text) == ['the key "mode" selects the parser']

    def test_unbalanced_inner_mark_closed_by_outer(self):
        text = "«a 5“ screen is the smallest one» and more"
        assert extract_quotations(text) == ["a 5“ screen is the smallest one"]

    def test_unclosed_mark_ignored(self):
        text = "an «unclosed mark and then “a closed quotation here”"
        assert extract_quotations(text) == ["a closed quotation here"]

    def test_cyrillic(self):
        text = "В документе: «Система хранит только проверенные утверждения»."
        assert extract_quotations(text) == ["Система хранит только проверенные утверждения"]


class TestStrayStraightQuotes:
    """A stray straight quote must not shift the pairing of other quotations."""

    def test_inch_mark_before_typographic_and_straight_quotations(self):
        text = ('A 12" ruler is used. «The cache is flushed on every write» and '
                '"The parser accepts only strict mode input".')
        assert extract_quotations(text) == [
            "The cache is flushed on every write",
            "The parser accepts only strict mode input",
        ]

    def test_inch_mark_between_quotations(self):
        text = ('"The parser accepts only strict mode input" on a 12" screen, '
                '«The cache is flushed on every write».')
        assert extract_quotations(text) == [
            "The parser accepts only strict mode input",
            "The cache is flushed on every write",
        ]

    def test_dangling_straight_quote_at_end(self):
        text = '«The cache is flushed on every write» and then a dangling "'
        assert extract_quotations(text) == ["The cache is flushed on every write"]

    def test_dangling_straight_quote_at_start(self):
        text = '" stray mark, then “The cache is flushed on every write” here.'
        assert extract_quotations(text) == ["The cache is flushed on every write"]

    def test_code_assignment_is_not_an_opening(self):
        text = 'Set mode="strict" and read «The cache is flushed on every write».'
        assert extract_quotations(text, min_length=3) == [
            "strict", "The cache is flushed on every write",
        ]

    def test_straight_span_cannot_swallow_typographic_quotation(self):
        text = 'He said "first, «The cache is flushed on every write», last" twice.'
        assert extract_quotations(text) == ["The cache is flushed on every write"]

    def test_straight_quotes_inside_typographic_quotation_kept(self):
        text = 'A 12" ruler; «the key "mode" selects the parser» here.'
        assert extract_quotations(text) == ['the key "mode" selects the parser']

    def test_two_straight_quotations(self):
        text = 'Both "first quotation here" and "second quotation here" stand.'
        assert extract_quotations(text) == ["first quotation here", "second quotation here"]


class TestSplitPieces:

    @pytest.mark.parametrize("quote", [
        "the cache is flushed ... on every write",
        "the cache is flushed...on every write",
        "the cache is flushed … on every write",
        "the cache is flushed…on every write",
        "the cache is flushed [...] on every write",
        "the cache is flushed (…) on every write",
    ])
    def test_ellipsis_forms(self, quote):
        assert split_pieces(quote, min_length=5) == ["the cache is flushed", "on every write"]

    def test_short_pieces_dropped(self):
        assert split_pieces("and ... the cache is flushed") == ["the cache is flushed"]

    def test_no_ellipsis(self):
        assert split_pieces("one whole quotation") == ["one whole quotation"]


class TestHelpers:

    def test_parse_line_range(self):
        assert parse_line_range("3-8") == (3, 8)
        assert parse_line_range("5") == (5, 5)
        assert parse_line_range("") is None
        assert parse_line_range("8-3") is None
        assert parse_line_range("x") is None

    def test_split_source_lines(self):
        assert split_source_lines("docs/a.md:12") == ("docs/a.md", (12, 12))
        assert split_source_lines("docs/a.md:3-9") == ("docs/a.md", (3, 9))
        assert split_source_lines("docs/a.md") == ("docs/a.md", None)
        assert split_source_lines("repo:docs/a.md") == ("repo:docs/a.md", None)

    def test_collapsed_text_line_numbers(self):
        index = CollapsedText("one\n\ntwo   three\nfour\n")
        assert index.text == "one two three four"
        assert index.find_line("one") == 1
        assert index.find_line("three four") == 3
        assert index.find_line("four") == 4
        assert index.find_line("five") is None

    def test_word_boundary_at_both_ends(self):
        index = CollapsedText("Wrong data is recalculated later.")
        assert index.find_line("ong data is recalculated later") is None
        assert index.find_line("Wrong data is recalculated late") is None
        assert index.find_line("Wrong data is recalculated later") == 1
        assert index.find_line("data is recalculated later.") == 1

    def test_boundary_does_not_apply_to_punctuation_ends(self):
        index = CollapsedText("x(a, b) is the call.")
        assert index.find_line("(a, b) is the call") == 1

    def test_collapsed_text_first_line_offset(self):
        index = CollapsedText("alpha\nbeta", first_line=10)
        assert index.find_line("beta") == 11


class TestCheckQuotesApi:

    def test_quotation_found_with_line(self, db_path):
        api.add_node("a", "The guide says «The parser accepts only strict mode input».",
                     source="docs/guide.md", db_path=db_path)
        result = api.check_quotes(db_path=db_path)
        [q] = _quotes(result, "a")
        assert q["status"] == "FOUND"
        assert q["line"] == 3
        assert q["pinned_lines"] is None
        assert result["counts"]["FOUND"] == 1

    def test_changed_letter_is_missing(self, db_path):
        api.add_node("a", "The guide says «The parser accepts only strict mode inpat».",
                     source="docs/guide.md", db_path=db_path)
        [q] = _quotes(api.check_quotes(db_path=db_path), "a")
        assert q["status"] == "MISSING"
        assert q["line"] is None

    def test_case_is_significant(self, db_path):
        api.add_node("a", "«the parser accepts only strict mode input»",
                     source="docs/guide.md", db_path=db_path)
        [q] = _quotes(api.check_quotes(db_path=db_path), "a")
        assert q["status"] == "MISSING"

    def test_pieces_around_ellipsis_found(self, db_path):
        api.add_node("a", "«The cache is flushed … never on read»",
                     source="docs/guide.md", db_path=db_path)
        [q] = _quotes(api.check_quotes(db_path=db_path), "a")
        assert q["status"] == "FOUND"
        assert [p["status"] for p in q["pieces"]] == ["FOUND", "FOUND"]
        assert q["line"] == 8

    def test_pieces_in_reverse_order_are_missing(self, db_path):
        api.add_node("a", "«Unknown keys are rejected with an error ... "
                     "The parser accepts only strict mode input»",
                     source="docs/guide.md", db_path=db_path)
        [q] = _quotes(api.check_quotes(db_path=db_path), "a")
        assert q["status"] == "MISSING"
        assert q["line"] is None
        assert [p["status"] for p in q["pieces"]] == ["FOUND", "MISSING"]

    def test_pieces_in_order_within_pinned_lines(self, db_path):
        api.add_node("a", "«The parser accepts only strict ... Unknown keys are rejected»",
                     source="docs/guide.md:3-5", db_path=db_path)
        [q] = _quotes(api.check_quotes(db_path=db_path), "a")
        assert q["status"] == "FOUND"
        assert [p["line"] for p in q["pieces"]] == [3, 5]

    def test_pieces_in_order_only_across_the_pin(self, db_path):
        api.add_node("a", "«The parser accepts only strict ... The cache is flushed»",
                     source="docs/guide.md:3-5", db_path=db_path)
        [q] = _quotes(api.check_quotes(db_path=db_path), "a")
        assert q["status"] == "FOUND ELSEWHERE"
        assert [p["line"] for p in q["pieces"]] == [3, 8]

    def test_inside_word_is_missing(self, workdir, db_path):
        (workdir / "docs" / "word.md").write_text("Wrong data is recalculated later.\n")
        api.add_node("a", "«ong data is recalculated later»", source="docs/word.md", db_path=db_path)
        [q] = _quotes(api.check_quotes(db_path=db_path), "a")
        assert q["status"] == "MISSING"

    def test_stray_inch_mark_end_to_end(self, db_path):
        api.add_node("a", 'A 12" ruler is used. «The cache is flushed on every write» and '
                     '"The parser accepts only strict mode input".',
                     source="docs/guide.md", db_path=db_path)
        result = api.check_quotes(db_path=db_path)
        assert [(q["quote"], q["status"]) for q in _quotes(result, "a")] == [
            ("The cache is flushed on every write", "FOUND"),
            ("The parser accepts only strict mode input", "FOUND"),
        ]

    def test_visible_to_filters_nodes(self, db_path):
        api.add_node("open", "«The cache is flushed on every write»",
                     source="docs/guide.md", db_path=db_path)
        api.add_node("tagged", "«The parser accepts only strict mode input»",
                     source="docs/guide.md", access_tags=["restricted"], db_path=db_path)
        ids = [n["node_id"] for n in api.check_quotes(visible_to=[], db_path=db_path)["nodes"]]
        assert ids == ["open"]
        ids = [n["node_id"] for n in api.check_quotes(visible_to=["restricted"], db_path=db_path)["nodes"]]
        assert ids == ["open", "tagged"]
        with pytest.raises(PermissionError):
            api.check_quotes(node_id="tagged", visible_to=[], db_path=db_path)

    def test_one_piece_missing_makes_quotation_missing(self, db_path):
        api.add_node("a", '"The cache is flushed ... always on read"',
                     source="docs/guide.md", db_path=db_path)
        [q] = _quotes(api.check_quotes(db_path=db_path), "a")
        assert q["status"] == "MISSING"
        assert [p["status"] for p in q["pieces"]] == ["FOUND", "MISSING"]

    def test_nested_quotation_checked_as_whole(self, workdir, db_path):
        (workdir / "docs" / "nested.md").write_text('The key "mode" selects\nthe parser to use.\n')
        api.add_node("a", 'Doc: «The key "mode" selects the parser to use»',
                     source="docs/nested.md", db_path=db_path)
        [q] = _quotes(api.check_quotes(db_path=db_path), "a")
        assert q["quote"] == 'The key "mode" selects the parser to use'
        assert q["status"] == "FOUND"
        assert q["line"] == 1

    def test_cyrillic_quotation(self, db_path):
        api.add_node("a", "Документ: «Система хранит только проверенные утверждения».",
                     source="docs/ru.md", db_path=db_path)
        api.add_node("b", "Документ: «Система хранит только проверенные утверждении».",
                     source="docs/ru.md", db_path=db_path)
        result = api.check_quotes(db_path=db_path)
        [qa] = _quotes(result, "a")
        [qb] = _quotes(result, "b")
        assert (qa["status"], qa["line"]) == ("FOUND", 3)
        assert qb["status"] == "MISSING"

    def test_pinned_lines_hold_quotation(self, db_path):
        api.add_node("a", "«Unknown keys are rejected with an error»",
                     source="docs/guide.md", db_path=db_path)
        api.set_metadata("a", "pinned_lines", "4-5", db_path=db_path)
        [q] = _quotes(api.check_quotes(db_path=db_path), "a")
        assert q["status"] == "FOUND"
        assert q["pinned_lines"] == "4-5"
        assert q["line"] == 5

    def test_pinned_lines_no_longer_hold_quotation(self, db_path):
        api.add_node("a", "«The cache is flushed on every write»",
                     source="docs/guide.md", db_path=db_path)
        api.set_metadata("a", "pinned_lines", "1-5", db_path=db_path)
        [q] = _quotes(api.check_quotes(db_path=db_path), "a")
        assert q["status"] == "FOUND ELSEWHERE"
        assert q["line"] == 8
        assert q["pinned_lines"] == "1-5"

    def test_line_suffix_on_source(self, db_path):
        api.add_node("a", "«The cache is flushed on every write»",
                     source="docs/guide.md:1-3", db_path=db_path)
        api.add_node("b", "«The cache is flushed on every write»",
                     source="docs/guide.md:8", db_path=db_path)
        result = api.check_quotes(db_path=db_path)
        assert _quotes(result, "a")[0]["status"] == "FOUND ELSEWHERE"
        assert _quotes(result, "b")[0]["status"] == "FOUND"

    def test_source_added_with_add_source(self, workdir, db_path):
        (workdir / "docs" / "other.md").write_text("A sentence only the other file holds.\n")
        api.add_node("a", "«A sentence only the other file holds»",
                     source="docs/guide.md", db_path=db_path)
        api.add_source("a", "docs/other.md", db_path=db_path)
        result = api.check_quotes(db_path=db_path)
        [q] = _quotes(result, "a")
        assert q["status"] == "FOUND"
        assert q["source"] == "docs/other.md"
        assert result["nodes"][0]["sources"] == ["docs/guide.md", "docs/other.md"]

    def test_registered_repo_source(self, tmp_path, workdir, db_path):
        repo = tmp_path / "elsewhere" / "project"
        repo.mkdir(parents=True)
        (repo / "notes.md").write_text("Registered repos resolve their sources.\n")
        api.add_repo("project", str(repo), db_path=db_path)
        api.add_node("a", "«Registered repos resolve their sources»",
                     source="project/notes.md", db_path=db_path)
        [q] = _quotes(api.check_quotes(db_path=db_path), "a")
        assert q["status"] == "FOUND"

    def test_unresolved_source(self, db_path):
        api.add_node("a", "«A quotation long enough to check»",
                     source="nowhere/missing.md", db_path=db_path)
        api.add_node("b", "«A quotation with no source at all»", db_path=db_path)
        result = api.check_quotes(db_path=db_path)
        [qa] = _quotes(result, "a")
        [qb] = _quotes(result, "b")
        assert qa["status"] == "UNRESOLVED"
        assert qb["status"] == "UNRESOLVED"
        assert result["nodes"][0]["unresolved_sources"] == ["nowhere/missing.md"]
        assert result["counts"]["UNRESOLVED"] == 2

    def test_nodes_without_quotations_not_listed(self, db_path):
        api.add_node("a", "No quotation here.", source="docs/guide.md", db_path=db_path)
        result = api.check_quotes(db_path=db_path)
        assert result["nodes"] == []
        assert result["nodes_checked"] == 1

    def test_out_nodes_skipped_by_default(self, db_path):
        api.add_node("a", "«The cache is flushed on every write»",
                     source="docs/guide.md", db_path=db_path)
        api.retract_node("a", db_path=db_path)
        assert api.check_quotes(db_path=db_path)["nodes"] == []
        result = api.check_quotes(include_out=True, db_path=db_path)
        assert _quotes(result, "a")[0]["status"] == "FOUND"

    def test_single_node(self, db_path):
        api.add_node("a", "«The cache is flushed on every write»",
                     source="docs/guide.md", db_path=db_path)
        api.add_node("b", "«Not a sentence of the guide at all»",
                     source="docs/guide.md", db_path=db_path)
        api.retract_node("a", db_path=db_path)
        result = api.check_quotes(node_id="a", db_path=db_path)
        assert [n["node_id"] for n in result["nodes"]] == ["a"]

    def test_unknown_node(self, db_path):
        with pytest.raises(KeyError):
            api.check_quotes(node_id="nope", db_path=db_path)

    def test_no_write_to_database(self, workdir, db_path):
        api.add_node("a", "«The cache is flushed on every write»",
                     source="docs/guide.md", db_path=db_path)
        before = (workdir / "reasons.db").read_bytes()
        api.clear_network_cache()
        api.check_quotes(db_path=db_path)
        assert (workdir / "reasons.db").read_bytes() == before

    def test_pg_not_supported(self):
        with pytest.raises(NotImplementedError):
            api.check_quotes(pg_conninfo="postgresql://x", domain_id="d")


class TestCheckQuotesCli:

    def test_all_found_exits_zero(self, db_path):
        api.add_node("a", "«The cache is flushed on every write»",
                     source="docs/guide.md", db_path=db_path)
        out, err, code = run_cli("check-quotes", db_path=db_path)
        assert code == 0
        assert "FOUND" in out
        assert "docs/guide.md line 8" in out
        assert "1 quotation(s) in 1 node(s): 1 found, 0 found elsewhere, 0 missing, 0 unresolved" in out

    def test_missing_exits_one(self, db_path):
        api.add_node("a", "«The cache is flushed on every reed»",
                     source="docs/guide.md", db_path=db_path)
        out, err, code = run_cli("check-quotes", db_path=db_path)
        assert code == 1
        assert "MISSING" in out

    def test_unresolved_alone_exits_zero_unless_strict(self, db_path):
        api.add_node("a", "«A quotation long enough to check»",
                     source="nowhere/missing.md", db_path=db_path)
        out, err, code = run_cli("check-quotes", db_path=db_path)
        assert code == 0
        assert "UNRESOLVED" in out
        out, err, code = run_cli("check-quotes", "--strict", db_path=db_path)
        assert code == 1

    def test_found_elsewhere_exits_zero(self, db_path):
        api.add_node("a", "«The cache is flushed on every write»",
                     source="docs/guide.md:1-2", db_path=db_path)
        out, err, code = run_cli("check-quotes", db_path=db_path)
        assert code == 0
        assert "FOUND ELSEWHERE" in out
        assert "(pinned 1-2)" in out

    def test_json_format(self, db_path):
        api.add_node("a", "«The cache is flushed on every write» and «Not in the guide anywhere»",
                     source="docs/guide.md", db_path=db_path)
        out, err, code = run_cli("check-quotes", "--format", "json", db_path=db_path)
        assert code == 1
        data = json.loads(out)
        assert data["counts"] == {"FOUND": 1, "FOUND ELSEWHERE": 0, "MISSING": 1, "UNRESOLVED": 0}
        assert [q["status"] for q in data["nodes"][0]["quotations"]] == ["FOUND", "MISSING"]

    def test_min_length(self, db_path):
        api.add_node("a", "The «cache» word", source="docs/guide.md", db_path=db_path)
        out, err, code = run_cli("check-quotes", db_path=db_path)
        assert "No quotations of at least 12 characters" in out
        out, err, code = run_cli("check-quotes", "--min-length", "3", db_path=db_path)
        assert "1 found" in out

    def test_all_and_node_flags(self, db_path):
        api.add_node("a", "«The cache is flushed on every write»",
                     source="docs/guide.md", db_path=db_path)
        api.retract_node("a", db_path=db_path)
        out, _, _ = run_cli("check-quotes", db_path=db_path)
        assert "No quotations" in out
        out, _, _ = run_cli("check-quotes", "--all", db_path=db_path)
        assert "a [OUT]" in out
        out, _, _ = run_cli("check-quotes", "--node", "a", db_path=db_path)
        assert "a [OUT]" in out

    def test_unknown_node_errors(self, db_path):
        out, err, code = run_cli("check-quotes", "--node", "nope", db_path=db_path)
        assert code == 1
        assert "not found" in err

    def test_visible_to_flag(self, db_path):
        api.add_node("tagged", "«The parser accepts only strict mode input»",
                     source="docs/guide.md", access_tags=["restricted"], db_path=db_path)
        out, err, code = run_cli("check-quotes", "--visible-to", "public", db_path=db_path)
        assert code == 0
        assert "tagged" not in out
        out, err, code = run_cli("check-quotes", "--visible-to", "restricted", db_path=db_path)
        assert "tagged [IN]" in out
        out, err, code = run_cli("check-quotes", "--node", "tagged", "--visible-to", "public",
                                 db_path=db_path)
        assert code == 1
        assert "Error" in err

    def test_pg_refused(self, db_path):
        out, err, code = run_cli("--pg", "postgresql://x", "--domain-id", "d",
                                 "check-quotes", db_path=db_path)
        assert code == 1
        assert "not supported with --pg" in err
