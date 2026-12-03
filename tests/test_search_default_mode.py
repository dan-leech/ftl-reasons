"""Without a mode, search and its callers match as before the any-term mode.

Nothing here names a mode. The values are what the functions returned
before the mode was added, and `reference_search` is a copy of the index
search as it then was, with its query written out.
"""

import importlib
import re
import sqlite3
import sys
import types
from contextlib import contextmanager
from itertools import combinations
from unittest.mock import patch

import pytest

import reasons
from reasons import api
from reasons.ask import NO_BELIEFS_MSG, ask
from reasons.repair import repair_beliefs, repair_smuggled_beliefs
from tests.test_search_some_terms import (
    KEYWORDS, PAIR, PIPE, SEEDS, SENTENCE, SENTENCE_NODES, generated, make_store,
)


def reference_search(query, db):
    """The index search before the any-term mode: all terms, then subsets."""
    conn = sqlite3.connect(db)

    def all_terms(terms):
        rows = conn.execute(
            "SELECT id FROM nodes_fts WHERE nodes_fts MATCH ? ORDER BY rank LIMIT 200",
            (" ".join(f'"{t}"' for t in terms),),
        ).fetchall()
        return [row[0] for row in rows]

    try:
        raw_terms = re.findall(r'\w+(?:-\w+)*', query)
        terms = [t for t in raw_terms if t.lower() not in api._STOP_WORDS and len(t) > 1]
        if not terms:
            terms = [t for t in raw_terms if len(t) > 1]
        if not terms:
            return []

        results = all_terms(terms)

        if not results and len(terms) > 2:
            min_terms = max(1, len(terms) // 2)
            budget = 50
            for n in range(len(terms) - 1, min_terms - 1, -1):
                for combo in combinations(terms, n):
                    budget -= 1
                    if budget < 0:
                        return results
                    results = all_terms(list(combo))
                    if results:
                        return results

        return results
    finally:
        conn.close()


MCP_MODULES = ("mcp", "mcp.server", "mcp.server.fastmcp", "reasons.mcp_server")
# An attribute the stand-in's modules carry, and the module imported under them.
STAND_IN_MARK = "stands_in_for_the_mcp_package"


class StandInServer:
    """Stands in for FastMCP: a tool is the function it decorates."""

    def __init__(self, name):
        self.name = name

    def tool(self, *args, **kwargs):
        return lambda function: function


@contextmanager
def mcp_server_under_a_stand_in():
    """reasons.mcp_server, imported anew with a stand-in for mcp.server.fastmcp.

    The mcp package is not among the test dependencies. What sys.modules and
    the reasons package held under these names is put back on leaving.
    """
    held = {name: sys.modules.get(name) for name in MCP_MODULES}
    had_attribute = "mcp_server" in vars(reasons)
    attribute = vars(reasons).get("mcp_server")

    package = types.ModuleType("mcp")
    server = types.ModuleType("mcp.server")
    fastmcp = types.ModuleType("mcp.server.fastmcp")
    package.__path__ = []
    server.__path__ = []
    package.server = server
    server.fastmcp = fastmcp
    fastmcp.FastMCP = StandInServer
    for module in (package, server, fastmcp):
        setattr(module, STAND_IN_MARK, True)
    sys.modules.update({"mcp": package, "mcp.server": server,
                        "mcp.server.fastmcp": fastmcp})
    sys.modules.pop("reasons.mcp_server", None)
    try:
        imported = importlib.import_module("reasons.mcp_server")
        setattr(imported, STAND_IN_MARK, True)
        yield imported
    finally:
        for name, module in held.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module
        if had_attribute:
            reasons.mcp_server = attribute
        elif "mcp_server" in vars(reasons):
            del reasons.mcp_server


def stand_ins_left():
    """Where a module of the stand-in is still found."""
    left = [name for name in MCP_MODULES
            if getattr(sys.modules.get(name), STAND_IN_MARK, False)]
    if getattr(vars(reasons).get("mcp_server"), STAND_IN_MARK, False):
        left.append("reasons: mcp_server")
    return left


@contextmanager
def under_the_mcp_names(placed):
    """For the duration, sys.modules and the reasons package hold under the
    MCP names the modules of `placed` and nothing else; what they held
    before is put back on leaving, whatever was done in between.
    """
    held = {name: sys.modules.pop(name, None) for name in MCP_MODULES}
    had_attribute = "mcp_server" in vars(reasons)
    attribute = vars(reasons).get("mcp_server")
    if had_attribute:
        del reasons.mcp_server
    sys.modules.update(placed)
    if "reasons.mcp_server" in placed:
        reasons.mcp_server = placed["reasons.mcp_server"]
    try:
        yield
    finally:
        for name, module in held.items():
            sys.modules.pop(name, None)
            if module is not None:
                sys.modules[name] = module
        if "mcp_server" in vars(reasons):
            del reasons.mcp_server
        if had_attribute:
            reasons.mcp_server = attribute


@pytest.fixture
def pair(tmp_path):
    return make_store(tmp_path, PAIR)


@pytest.fixture
def marsh(tmp_path):
    return make_store(tmp_path, SENTENCE_NODES)


class TestIndexSearch:

    def test_two_terms_no_node_holds_together_return_nothing(self, pair):
        assert api._fts_search("fox owl", pair) == []
        assert api.search("fox owl", db_path=pair) == "No results found."

    def test_a_sentence_no_node_holds_half_of_returns_nothing(self, marsh):
        assert api._fts_search(SENTENCE, marsh) == []
        assert api.search(SENTENCE, db_path=marsh) == "No results found."

    def test_three_terms_are_matched_on_the_first_subset_that_matches(self, pair):
        # no pair of the three is held together; of the single terms, "fox" is tried first
        assert api._fts_search("fox owl zebra", pair) == ["n9"]
        assert sorted(api._fts_search("zebra owl fox", pair)) == ["n1", "n2", "n3"]

    def test_subsets_stop_at_half_the_terms(self, pair):
        # four terms: pairs are tried, single terms are not
        assert api._fts_search("fox owl zebra quartz", pair) == []
        assert api._fts_search("fox den zebra quartz", pair) == ["n9"]

    def test_subsets_stop_after_fifty_queries(self, tmp_path):
        words = SENTENCE.split()
        # twelve subsets of eleven words, then subsets of ten: the first of
        # them leaves out the last two words, the sixty-sixth the first two
        early = make_store(tmp_path, [("e1", " ".join(words[:10]))], name="early.db")
        late = make_store(tmp_path, [("l1", " ".join(words[2:]))], name="late.db")
        assert api._fts_search(SENTENCE, early) == ["e1"]
        assert api._fts_search(SENTENCE, late) == []

    def test_keywords_alone_are_matched_on_a_subset(self, tmp_path):
        forge = make_store(tmp_path, KEYWORDS)
        assert api._fts_search("AND OR NOT", forge) == ["k3"]

    def test_a_pipe_alternative_of_two_terms_returns_nothing(self, tmp_path):
        bench = make_store(tmp_path, PIPE)
        result = api.search("fox owl|hammer", db_path=bench, format="names-only")
        assert result.splitlines() == ["t2", "t1"]

    @pytest.mark.parametrize("seed", SEEDS)
    def test_equals_the_reference_on_a_generated_store(self, tmp_path, seed):
        db, held, queries = generated(tmp_path, seed, longest=6)
        by_subset = told_apart = 0
        for terms in queries:
            query = " ".join(terms)
            where = f"seed {seed}, query {query!r}"
            expected = reference_search(query, db)
            assert api._fts_search(query, db) == expected, where
            holders = {nid for nid, words in held.items() if set(terms) <= words}
            some = {nid for nid, words in held.items() if set(terms) & words}
            by_subset += bool(expected) and not holders
            told_apart += len(terms) > 1 and not holders and set(expected) != some
        # queries answered by a subset, and queries the any-term mode answers otherwise
        assert by_subset >= 10, f"seed {seed}: {by_subset} queries matched on a subset"
        assert told_apart >= 10, f"seed {seed}: {told_apart} telling queries"


class TestCallersThatHandResultsToAModel:

    def _reply(self, stdout):
        return type("R", (), {"returncode": 0, "stdout": stdout, "stderr": ""})()

    def _store_with_a_derived_node(self, tmp_path):
        db = make_store(tmp_path, SENTENCE_NODES)
        api.add_node("dd", "the bank is wet", sl="f1,f2", db_path=db)
        return db, api.export_network(db_path=db)["nodes"]

    def test_ask_without_synthesis_finds_nothing_for_two_terms(self, pair):
        assert ask("fox owl", db_path=pair, no_synth=True) == "No results found."

    def test_ask_without_synthesis_finds_nothing_for_the_sentence(self, marsh):
        assert ask(SENTENCE, db_path=marsh, no_synth=True) == "No results found."

    def test_ask_simple_finds_nothing_and_calls_no_model(self, pair):
        with patch("reasons.ask.invoke_model") as model:
            answer = ask("fox owl", db_path=pair, simple=True)
        assert answer == NO_BELIEFS_MSG
        assert model.call_count == 0

    def test_ask_hands_the_model_no_beliefs_for_two_terms(self, pair):
        prompts = []

        def model(prompt, model="claude", timeout=300):
            prompts.append(prompt)
            return "Nothing is known of that."

        with patch("reasons.ask.invoke_model", side_effect=model):
            answer = ask("fox owl", db_path=pair)
        assert answer == "Nothing is known of that."
        assert len(prompts) == 1
        assert "No results found." in prompts[0]
        assert "fox den dawn" not in prompts[0]
        assert "owl perch dusk" not in prompts[0]

    def test_ask_tool_search_finds_nothing_for_two_terms(self, pair):
        prompts = []
        replies = ['{"tool": "search_beliefs", "query": "fox owl"}',
                   "Nothing is known of that."]

        def model(prompt, model="claude", timeout=300):
            prompts.append(prompt)
            return replies[len(prompts) - 1]

        with patch("reasons.ask.invoke_model", side_effect=model):
            answer = ask("wren", db_path=pair)
        assert answer == "Nothing is known of that."
        assert len(prompts) == 2
        assert "wren nest twig" in prompts[0]
        assert ('### Tool call: search_beliefs("fox owl")\n\nNo results found.'
                in prompts[1])
        assert "fox den dawn" not in prompts[1]
        assert "owl perch dusk" not in prompts[1]

    def test_repair_smuggled_has_no_candidates_for_a_sentence_long_claim(self, tmp_path):
        db, nodes = self._store_with_a_derived_node(tmp_path)
        review = [{"id": "dd", "valid": False, "comment": "assumes more than it cites"}]
        # one reply only: the claim. A second model call would find none.
        with patch("reasons.llm.shutil.which", return_value="/usr/bin/claude"), \
             patch("reasons.llm.subprocess.run",
                   side_effect=[self._reply(SENTENCE)]) as model:
            repairs = repair_smuggled_beliefs(review, nodes, db_path=db, dry_run=True)
        assert repairs[0]["status"] == "no_candidates"
        assert repairs[0]["smuggled_claim"] == SENTENCE
        assert model.call_count == 1

    def test_repair_has_no_candidates_for_a_sentence_long_claim(self, tmp_path):
        db, nodes = self._store_with_a_derived_node(tmp_path)
        review = [{"id": "dd", "valid": False, "comment": "assumes more than it cites"}]
        triage = self._reply('{"pattern": "search_and_link", "rationale": "a premise is missing"}')
        with patch("reasons.llm.shutil.which", return_value="/usr/bin/claude"), \
             patch("reasons.llm.subprocess.run",
                   side_effect=[triage, self._reply(SENTENCE)]) as model:
            results = repair_beliefs(review, nodes, db_path=db, dry_run=True)
        assert results[0]["status"] == "no_candidates"
        assert results[0]["smuggled_claim"] == SENTENCE
        assert model.call_count == 2

    def test_mcp_search_under_a_stand_in_finds_nothing_for_two_terms(self, pair):
        with mcp_server_under_a_stand_in() as mcp_server:
            assert isinstance(mcp_server.mcp, StandInServer)
            mcp_server._db = pair
            assert mcp_server.search("fox owl") == "No results found."
            assert mcp_server.search("fox owl", output_format="names-only") == (
                "No results found.")
            assert mcp_server.search("fox", output_format="names-only") == "n9"
        assert stand_ins_left() == []

    def test_the_stand_in_leaves_nothing_where_nothing_was(self):
        # The names are emptied here first, so what is found under them
        # afterwards is what the stand-in left: no test run before this one
        # and no installed mcp package can put anything there.
        with under_the_mcp_names({}):
            with mcp_server_under_a_stand_in() as mcp_server:
                assert sys.modules["reasons.mcp_server"] is mcp_server
                assert reasons.mcp_server is mcp_server
                assert sys.modules["mcp.server.fastmcp"].FastMCP is StandInServer
                assert stand_ins_left() == [*MCP_MODULES, "reasons: mcp_server"]
            assert [name for name in MCP_MODULES if name in sys.modules] == []
            assert "mcp_server" not in vars(reasons)
            assert stand_ins_left() == []

    def test_the_stand_in_puts_back_what_was_there(self):
        placed = {name: types.ModuleType(name) for name in MCP_MODULES}
        with under_the_mcp_names(placed):
            with mcp_server_under_a_stand_in() as mcp_server:
                assert sys.modules["mcp"] is not placed["mcp"]
                assert mcp_server is not placed["reasons.mcp_server"]
            for name in MCP_MODULES:
                assert sys.modules.get(name) is placed[name], name
            assert vars(reasons).get("mcp_server") is placed["reasons.mcp_server"]
            assert stand_ins_left() == []

    def test_mcp_search_finds_nothing_for_two_terms(self, pair):
        # the module reasons.mcp_server imports; absent without the mcp extra
        pytest.importorskip("mcp.server.fastmcp")
        from reasons import mcp_server
        mcp_server._db = pair
        try:
            assert mcp_server.search("fox owl") == "No results found."
        finally:
            mcp_server._db = None
