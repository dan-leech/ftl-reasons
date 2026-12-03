"""search ranks the nodes that hold some terms where no node holds them all."""

import json
import random
import sqlite3

import pytest

from reasons import api
from tests.test_cli import run_cli


def search(query, **kwargs):
    """api.search as the search command calls it."""
    return api.search(query, partial_match="any-term", **kwargs)


def index_search(query, db):
    """The index search in the mode the search command asks for."""
    return api._fts_search(query, db, partial_match="any-term")


def make_store(tmp_path, nodes, out=(), name="store.db"):
    db = str(tmp_path / name)
    api.init_db(db_path=db)
    for nid, text in nodes:
        api.add_node(nid, text, db_path=db)
    for nid in out:
        api.retract_node(nid, db_path=db)
    return db


def all_terms_directly(db, terms):
    """The all-terms query, written out here and run on the index itself."""
    conn = sqlite3.connect(db)
    try:
        rows = conn.execute(
            "SELECT id FROM nodes_fts WHERE nodes_fts MATCH ? ORDER BY rank LIMIT 200",
            (" ".join(f'"{t}"' for t in terms),),
        ).fetchall()
    finally:
        conn.close()
    return [row[0] for row in rows]


# One node holds "fox", three hold "owl", none holds both. Every text has
# three words, so a node's rank depends on its terms alone: the rarer "fox"
# ranks first and the three "owl" nodes tie. The ids run against that order,
# and the tied nodes are added in descending id order.
PAIR = [
    ("n9", "fox den dawn"),
    ("n3", "owl perch dusk"),
    ("n2", "owl branch night"),
    ("n1", "owl barn moon"),
    ("n4", "wren nest twig"),
    ("n5", "otter bank reed"),
    ("n6", "badger sett root"),
    ("n7", "heron pond mist"),
    ("n8", "stoat wall moss"),
]
PAIR_RANKED = ["n9", "n1", "n2", "n3"]


@pytest.fixture
def pair(tmp_path):
    return make_store(tmp_path, PAIR)


class TestTwoTerms:

    def test_a_node_for_each_term_both_returned_by_rank(self, pair):
        assert all_terms_directly(pair, ["fox", "owl"]) == []
        assert index_search("fox owl", pair) == PAIR_RANKED

    def test_ties_in_rank_come_in_id_order(self, pair):
        # the three "owl" nodes were added as n3, n2, n1
        assert index_search("fox owl", pair)[1:] == ["n1", "n2", "n3"]

    def test_the_limit_holds_for_the_some_terms_query(self, pair):
        conn = sqlite3.connect(pair)
        try:
            best_two = api._fts_query(conn, ["fox", "owl"], limit=2, any_term=True)
        finally:
            conn.close()
        assert best_two == PAIR_RANKED[:2]

    def test_search_prints_the_nodes_not_no_results(self, pair):
        out, err, code = run_cli("search", "fox owl", "--format", "names-only",
                                 db_path=pair)
        assert code == 0
        assert "No results found." not in out
        assert out.splitlines() == PAIR_RANKED

    def test_an_unknown_mode_is_an_error(self, pair):
        with pytest.raises(ValueError, match="partial_match"):
            api.search("fox owl", db_path=pair, partial_match="some")

    def test_one_term_is_not_relaxed(self, pair):
        assert index_search("fox", pair) == ["n9"]
        assert index_search("zebra", pair) == []

    def test_all_terms_match_is_returned_alone(self, pair):
        # "owl" alone is held by three nodes; "owl perch" by one
        assert index_search("owl perch", pair) == ["n3"]


class TestTwoHundredMatches:
    """The index returns at most 200 matches, on some terms as on all."""

    @pytest.fixture
    def meadow(self, tmp_path):
        # 205 short nodes hold "mist"; one long node, in a namespace, holds it too
        nodes = [(f"m{i:03d}", f"mist over field {i}") for i in range(205)]
        nodes.append(("glen:far", "a long text that names the mist once among many other "
                      "words such as river stone bridge lantern orchard harbour"))
        return make_store(tmp_path, nodes)

    def test_some_terms_return_two_hundred_of_more(self, meadow):
        assert all_terms_directly(meadow, ["mist", "owl"]) == []
        found = index_search("mist owl", meadow)
        assert len(found) == 200
        assert len(set(found)) == 200

    def test_the_cap_comes_before_the_filters(self, meadow):
        # the long node ranks after the 205 short ones and is cut before the
        # namespace is looked at; nothing passes the filter, so nothing is noted
        relaxed = []
        result = search("mist owl", db_path=meadow, namespace="glen", relaxed=relaxed)
        assert result == "No results found."
        assert relaxed == []
        out, err, _ = run_cli("search", "mist owl", "-n", "glen", db_path=meadow)
        assert out == "No results found.\n"
        assert err == ""


SENTENCE = ("grey heron wades slowly across shallow marsh hunting small "
            "silver fish daily")

# Six words in every text. "zz" holds four words of the sentence that no
# other node holds, "yy" two such words, and five nodes hold "small" alone.
SENTENCE_NODES = [
    ("aa", "small pebble moss lichen fern bark"),
    ("ab", "small pebble moss lichen fern stone"),
    ("ac", "small pebble moss lichen bark stone"),
    ("ad", "small pebble moss fern bark stone"),
    ("ae", "small pebble lichen fern bark stone"),
    ("yy", "grey shallow pebble moss reed bank"),
    ("zz", "heron marsh silver fish reed bank"),
    ("f1", "pebble moss lichen fern bark stone"),
    ("f2", "moss lichen fern bark stone reed"),
    ("f3", "lichen fern bark stone reed bank"),
    ("f4", "pebble lichen bark stone reed bank"),
    ("f5", "pebble moss fern stone reed bank"),
    ("f6", "pebble moss lichen bark reed bank"),
]
SENTENCE_RANKED = ["zz", "yy", "aa", "ab", "ac", "ad", "ae"]


class TestSentence:

    @pytest.fixture
    def marsh(self, tmp_path):
        return make_store(tmp_path, SENTENCE_NODES)

    def test_the_sentence_has_twelve_terms_and_no_node_a_third_more(self, marsh):
        words = SENTENCE.split()
        assert len(words) >= 12
        assert not [w for w in words if w in api._STOP_WORDS or len(w) < 2]
        for _, text in SENTENCE_NODES:
            assert len(set(text.split()) & set(words)) <= len(words) // 3

    def test_nodes_sharing_the_most_of_the_rarer_words_first(self, marsh):
        assert index_search(SENTENCE, marsh) == SENTENCE_RANKED

    def test_search_prints_them(self, marsh):
        out, err, code = run_cli("search", SENTENCE, "--format", "names-only",
                                 db_path=marsh)
        assert out.splitlines() == SENTENCE_RANKED

    def test_a_long_query_runs_two_queries(self, marsh):
        from unittest.mock import patch
        calls = []
        real = api._fts_query

        def counting(conn, terms, *args, **kwargs):
            calls.append(list(terms))
            return real(conn, terms, *args, **kwargs)

        with patch("reasons.api._fts_query", side_effect=counting):
            index_search(SENTENCE, marsh)
        assert calls == [SENTENCE.split(), SENTENCE.split()]


WORDS = ["fox", "owl", "wren", "heron", "otter", "badger", "red", "blue",
         "green", "amber", "hammer", "chisel", "anvil", "rain", "frost", "mist"]
ABSENT = ["zebra", "quartz"]
SEEDS = [0, 1, 2, 3, 4, 5]


def generated(tmp_path, seed, longest=3):
    """A store of 25 nodes of three to seven words and 80 queries of one to
    three (or to `longest`) words."""
    rng = random.Random(seed)
    nodes = [(f"n{i:02d}", " ".join(rng.sample(WORDS, rng.randint(3, 7))))
             for i in range(25)]
    queries = [rng.sample(WORDS + ABSENT, rng.randint(1, longest)) for _ in range(80)]
    held = {nid: set(text.split()) for nid, text in nodes}
    return make_store(tmp_path, nodes), held, queries


class TestGeneratedStore:

    @pytest.mark.parametrize("seed", SEEDS)
    def test_all_terms_match_is_the_result_set_and_order(self, tmp_path, seed):
        db, held, queries = generated(tmp_path, seed)
        told_apart = 0
        for terms in queries:
            where = f"seed {seed}, query {' '.join(terms)!r}"
            direct = all_terms_directly(db, terms)
            holders = {nid for nid, words in held.items() if set(terms) <= words}
            assert set(direct) == holders, where
            if not direct:
                continue
            assert index_search(" ".join(terms), db) == direct, where
            some = {nid for nid, words in held.items() if set(terms) & words}
            told_apart += len(terms) > 1 and some != holders
        # queries whose some-terms result would differ from the all-terms one
        assert told_apart >= 10, f"seed {seed}: {told_apart} telling queries"

    @pytest.mark.parametrize("seed", SEEDS)
    def test_without_one_the_nodes_holding_any_term(self, tmp_path, seed):
        db, held, queries = generated(tmp_path, seed)
        relaxed_queries = 0
        for terms in queries:
            where = f"seed {seed}, query {' '.join(terms)!r}"
            if len(terms) < 2 or all_terms_directly(db, terms):
                continue
            some = {nid for nid, words in held.items() if set(terms) & words}
            got = index_search(" ".join(terms), db)
            assert len(got) == len(set(got)), where
            assert set(got) == some, where
            assert got == index_search(" ".join(terms), db), where
            relaxed_queries += bool(some)
        assert relaxed_queries >= 10, f"seed {seed}: {relaxed_queries} relaxed queries"


class TestNoTermMatches:

    @pytest.fixture
    def shed(self, tmp_path):
        return make_store(tmp_path, [
            ("s1", "a waterproof tarpaulin sheet"),
            ("s2", "a rake with bent tines"),
        ])

    def test_nothing_from_the_function(self, shed):
        assert index_search("zebra quartz", shed) == []
        assert index_search("proof tarp", shed) == []

    def test_search_goes_on_to_the_substring_fallback(self, shed):
        # neither "proof" nor "tarp" is a word of the index; the text holds the string
        assert search("proof tarp", db_path=shed, format="names-only") == "s1"
        assert search("zebra quartz", db_path=shed) == "No results found."


# The pair store and two nodes on "hammer": t2 names it three times.
PIPE = PAIR + [("t1", "hammer nail plank"), ("t2", "hammer hammer hammer")]


class TestPipeForm:

    @pytest.fixture
    def bench(self, tmp_path):
        return make_store(tmp_path, PIPE)

    def test_an_alternative_of_several_words_is_relaxed(self, bench):
        assert index_search("hammer", bench) == ["t2", "t1"]
        result = search("fox owl|hammer", db_path=bench, format="names-only")
        # best position first; at equal position the earlier alternative
        assert result.splitlines() == ["n9", "t2", "n1", "t1", "n2", "n3"]

    def test_an_alternative_with_an_all_terms_match_is_not(self, bench):
        result = search("owl perch|hammer", db_path=bench, format="names-only")
        assert result.splitlines() == ["n3", "t2", "t1"]


class TestOutNodes:

    def _show_out(self, db, query):
        shown = search(query, db_path=db, include_out=True, format="json")
        if shown == "No results found.":
            return []
        return [r["id"] for r in json.loads(shown) if r["match"]]

    def _out_among(self, db, ids):
        nodes = {n["id"]: n for n in api.list_nodes(db_path=db)["nodes"]}
        return sorted(i for i in ids if nodes[i]["truth_value"] == "OUT")

    def test_hidden_count_is_what_show_out_returns_when_relaxed(self, tmp_path):
        db = make_store(tmp_path, PAIR, out=["n9", "n1"])
        assert self._show_out(db, "fox owl") == PAIR_RANKED
        hidden = []
        result = search("fox owl", db_path=db, format="names-only",
                            out_hidden=hidden)
        assert result.splitlines() == ["n2", "n3"]
        assert sorted(hidden) == ["n1", "n9"]
        assert sorted(hidden) == self._out_among(db, self._show_out(db, "fox owl"))

    def test_an_out_node_holding_all_terms_keeps_the_query_strict(self, tmp_path):
        db = make_store(tmp_path, PAIR + [("b1", "fox owl meadow")], out=["b1"])
        assert self._show_out(db, "fox owl") == ["b1"]
        hidden = []
        result = search("fox owl", db_path=db, out_hidden=hidden)
        assert result == "No results found."
        assert hidden == ["b1"]
        out, err, _ = run_cli("search", "fox owl", db_path=db)
        assert out == "No results found.\n"
        assert err == "1 matching node is OUT; add --show-out\n"

    def test_so_does_one_outside_the_namespace_or_out_of_sight(self, tmp_path):
        db = make_store(tmp_path, PAIR + [("shed:n1", "owl loft beam")])
        api.add_node("b1", "fox owl meadow", access_tags=["secret"], db_path=db)
        in_shed = search("fox owl", db_path=db, namespace="shed")
        assert in_shed == "No results found."
        in_sight = search("fox owl", db_path=db, visible_to=["public"])
        assert in_sight == "No results found."


KEYWORDS = [
    ("k1", "anvil near forge"),
    ("k2", "chisel rack"),
    ("k3", "salt and pepper"),
    ("k4", "now or never"),
    ("k5", "not today"),
    ("k6", "rain-gauge on the fence"),
    ("k7", "rain fills the gauge"),
    ("k8", "frost"),
]


class TestKeywordsAndHyphens:

    @pytest.fixture
    def forge(self, tmp_path):
        return make_store(tmp_path, KEYWORDS)

    def test_the_query_itself_raises_no_syntax_error(self, forge):
        terms = ["NEAR", "AND", "OR", "NOT", "rain-gauge"]
        conn = sqlite3.connect(forge)
        try:
            assert api._fts_query(conn, terms) == []
            assert sorted(api._fts_query(conn, terms, any_term=True)) == [
                "k1", "k3", "k4", "k5", "k6"]
        finally:
            conn.close()

    @pytest.mark.parametrize("query, expected", [
        ("anvil NEAR forge", ["k1"]),
        ("NEAR(anvil forge)", ["k1"]),
        ("AND chisel", ["k2"]),
        ("OR", ["k4"]),
        ("NOT", ["k5"]),
        ("rain-gauge", ["k6"]),
    ])
    def test_keywords_are_words_where_all_terms_match(self, forge, query, expected):
        assert index_search(query, forge) == expected

    @pytest.mark.parametrize("query, expected", [
        ("NEAR chisel", ["k1", "k2"]),
        ("AND OR NOT", ["k3", "k4", "k5"]),
        ("frost NOT rain", ["k6", "k7", "k8"]),
        ("rain-gauge chisel", ["k2", "k6"]),
        ("NEAR rain-gauge", ["k1", "k6"]),
    ])
    def test_keywords_are_words_where_some_terms_match(self, forge, query, expected):
        assert sorted(index_search(query, forge)) == expected

    def test_a_hyphenated_word_stays_a_phrase_when_relaxed(self, forge):
        # k7 holds "rain" and "gauge" apart
        assert "k7" not in index_search("rain-gauge chisel", forge)

    def test_search_prints_keyword_queries(self, forge):
        out, err, code = run_cli("search", "NEAR chisel", "--format", "names-only",
                                 db_path=forge)
        assert code == 0
        assert sorted(out.splitlines()) == ["k1", "k2"]
