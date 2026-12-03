"""search says when its matches hold only some terms of the query."""

import pytest

from reasons import api
from tests.test_cli import run_cli
from tests.test_search_some_terms import (
    KEYWORDS, PAIR, PAIR_RANKED, PIPE, SEEDS, all_terms_directly, generated,
    make_store, search,
)


NOTE = 'no node matches all terms of {}; matched on some of them'


@pytest.fixture
def pair(tmp_path):
    return make_store(tmp_path, PAIR)


class TestRelaxedList:

    def test_appended_when_the_matches_are_the_some_terms_ones(self, pair):
        relaxed = []
        search("fox owl", db_path=pair, relaxed=relaxed)
        assert relaxed == ["fox owl"]

    @pytest.mark.parametrize("query", ["owl perch", "owl", "fox", "zebra",
                                       "zebra quartz", "", "*"])
    def test_not_appended_otherwise(self, pair, query):
        relaxed = []
        search(query, db_path=pair, relaxed=relaxed)
        assert relaxed == []

    def test_not_appended_without_the_any_term_mode(self, pair):
        # without the mode, three terms are matched on a subset: "fox" alone
        relaxed = []
        result = api.search("fox owl zebra", db_path=pair, format="names-only",
                            relaxed=relaxed)
        assert result == "n9"
        assert relaxed == []
        result = api.search("fox owl", db_path=pair, relaxed=relaxed)
        assert result == "No results found."
        assert relaxed == []

    def test_not_appended_for_the_substring_fallback(self, tmp_path):
        db = make_store(tmp_path, [("s1", "a waterproof tarpaulin sheet")])
        relaxed = []
        result = search("proof tarp", db_path=db, format="names-only",
                            relaxed=relaxed)
        assert result == "s1"
        assert relaxed == []

    def test_not_appended_for_a_regex_search(self, pair):
        relaxed = []
        search("fox|owl", db_path=pair, regex=True, relaxed=relaxed)
        assert relaxed == []

    @pytest.mark.parametrize("seed", SEEDS)
    def test_names_exactly_the_relaxed_queries_of_a_generated_store(self, tmp_path, seed):
        db, held, queries = generated(tmp_path, seed)
        for terms in queries:
            query = " ".join(terms)
            where = f"seed {seed}, query {query!r}"
            some = {nid for nid, words in held.items() if set(terms) & words}
            expected = ([query] if len(terms) > 1 and some
                        and not all_terms_directly(db, terms) else [])
            relaxed = []
            search(query, db_path=db, format="names-only", relaxed=relaxed)
            assert relaxed == expected, where

    @pytest.mark.parametrize("fmt", ["markdown", "json", "minimal", "compact",
                                     "names-only"])
    def test_the_result_is_the_same_with_and_without_the_list(self, pair, fmt):
        plain = search("fox owl", db_path=pair, format=fmt)
        with_list = search("fox owl", db_path=pair, format=fmt, relaxed=[])
        assert with_list == plain
        assert "no node matches" not in plain


class TestFilters:

    def test_not_appended_when_the_namespace_holds_none_of_its_matches(self, tmp_path):
        db = make_store(tmp_path, PAIR + [("shed:t1", "hammer nail plank")])
        relaxed = []
        result = search("fox owl", db_path=db, namespace="shed", relaxed=relaxed)
        assert result == "No results found."
        assert relaxed == []
        relaxed = []
        result = search("fox owl|hammer", db_path=db, namespace="shed",
                            format="names-only", relaxed=relaxed)
        assert result == "shed:t1"
        assert relaxed == []

    def test_not_appended_for_matches_the_reader_may_not_see(self, tmp_path):
        db = make_store(tmp_path, [("open", "wren nest twig")])
        api.add_node("kept", "fox den dawn", access_tags=["secret"], db_path=db)
        relaxed = []
        result = search("fox owl", db_path=db, visible_to=["public"],
                            relaxed=relaxed)
        assert result == "No results found."
        assert relaxed == []
        out, err, _ = run_cli("search", "fox owl", "--visible-to", "public", db_path=db)
        assert out == "No results found.\n"
        assert err == ""
        relaxed = []
        search("fox owl", db_path=db, visible_to=["secret"], relaxed=relaxed)
        assert relaxed == ["fox owl"]

    def test_appended_before_limit_and_offset(self, pair):
        relaxed = []
        result = search("fox owl", db_path=pair, format="names-only",
                            limit=1, offset=1, relaxed=relaxed)
        assert result == PAIR_RANKED[1]
        assert relaxed == ["fox owl"]


class TestNoteOnStderr:

    @pytest.mark.parametrize("fmt", ["markdown", "json", "minimal", "names-only"])
    def test_printed_in_every_format_and_stdout_unchanged(self, pair, fmt):
        out, err, code = run_cli("search", "fox owl", "--format", fmt, db_path=pair)
        assert code == 0
        assert err == NOTE.format('"fox owl"') + "\n"
        assert out == search("fox owl", db_path=pair, format=fmt) + "\n"

    @pytest.mark.parametrize("query", ["owl perch", "owl", "zebra", "zebra quartz",
                                       "", "*"])
    def test_not_printed_otherwise(self, pair, query):
        out, err, code = run_cli("search", query, db_path=pair)
        assert code == 0
        assert err == ""

    def test_not_printed_for_the_substring_fallback(self, tmp_path):
        db = make_store(tmp_path, [("s1", "a waterproof tarpaulin sheet")])
        out, err, _ = run_cli("search", "proof tarp", "--format", "names-only",
                              db_path=db)
        assert out == "s1\n"
        assert err == ""

    def test_keywords_are_named_as_typed(self, tmp_path):
        db = make_store(tmp_path, KEYWORDS)
        out, err, _ = run_cli("search", "NEAR chisel", "--format", "names-only",
                              db_path=db)
        assert sorted(out.splitlines()) == ["k1", "k2"]
        assert err == NOTE.format('"NEAR chisel"') + "\n"


class TestPipeForm:

    @pytest.fixture
    def bench(self, tmp_path):
        return make_store(tmp_path, PIPE)

    def test_the_relaxed_alternative_is_named(self, bench):
        relaxed = []
        search("fox owl | hammer", db_path=bench, relaxed=relaxed)
        assert relaxed == ["fox owl"]
        out, err, _ = run_cli("search", "fox owl | hammer", db_path=bench)
        assert err == NOTE.format('"fox owl"') + "\n"

    def test_two_relaxed_alternatives_on_one_line(self, bench):
        relaxed = []
        search("hammer fox|owl|mist nail", db_path=bench, relaxed=relaxed)
        assert relaxed == ["hammer fox", "mist nail"]
        out, err, _ = run_cli("search", "hammer fox|owl|mist nail", db_path=bench)
        assert err == NOTE.format('"hammer fox", "mist nail"') + "\n"

    def test_an_alternative_with_an_all_terms_match_is_not_named(self, bench):
        relaxed = []
        search("owl perch|hammer", db_path=bench, relaxed=relaxed)
        assert relaxed == []
        out, err, _ = run_cli("search", "owl perch|hammer", db_path=bench)
        assert err == ""


class TestOutNodes:

    def test_both_notes_on_stderr(self, tmp_path):
        db = make_store(tmp_path, PAIR, out=["n9", "n1"])
        out, err, _ = run_cli("search", "fox owl", "--format", "names-only", db_path=db)
        assert out.splitlines() == ["n2", "n3"]
        assert err.splitlines() == [NOTE.format('"fox owl"'),
                                    "2 matching nodes are OUT; add --show-out"]
        out, err, _ = run_cli("search", "fox owl", "--format", "names-only",
                              "--show-out", db_path=db)
        assert out.splitlines() == PAIR_RANKED
        assert err.splitlines() == [NOTE.format('"fox owl"')]

    def test_every_some_terms_match_out(self, tmp_path):
        db = make_store(tmp_path, PAIR, out=PAIR_RANKED)
        out, err, _ = run_cli("search", "fox owl", db_path=db)
        assert out == "No results found.\n"
        assert err.splitlines() == [NOTE.format('"fox owl"'),
                                    "4 matching nodes are OUT; add --show-out"]
        shown = search("fox owl", db_path=db, include_out=True,
                           format="names-only")
        assert shown.splitlines() == PAIR_RANKED

    def test_an_out_node_holding_all_terms_is_not_noted(self, tmp_path):
        db = make_store(tmp_path, PAIR + [("b1", "fox owl meadow")], out=["b1"])
        relaxed = []
        result = search("fox owl", db_path=db, relaxed=relaxed)
        assert result == "No results found."
        assert relaxed == []
        out, err, _ = run_cli("search", "fox owl", db_path=db)
        assert err == "1 matching node is OUT; add --show-out\n"
