"""lookup ranks id matches first; search and lookup say when OUT matches were left out."""

import json

import pytest

from reasons import api
from tests.test_cli import run_cli


@pytest.fixture
def db(tmp_path):
    db = str(tmp_path / "test.db")
    api.init_db(db_path=db)
    # Twenty-five nodes whose text mentions the code, sorted before the target.
    for i in range(25):
        api.add_node(f"aaa-note-{i:02d}", f"Note {i} refers to d4 in passing", db_path=db)
    api.add_node("reg-d4", "The fourth register entry", db_path=db)
    api.add_node("reg-d40", "The fortieth register entry", db_path=db)
    api.add_node("Reg-D4-Detail", "Detail of the fourth entry", db_path=db)
    return db


class TestLookupIdFirst:

    def test_part_of_id_comes_first(self, db):
        out = api.lookup("D4", db_path=db, format="names-only")
        ids = out.splitlines()
        assert ids[:2] == ["Reg-D4-Detail", "reg-d4"]
        assert "reg-d40" not in ids[:2]

    def test_exact_id_comes_before_part_matches(self, db):
        out = api.lookup("reg-d4", db_path=db, format="names-only")
        ids = out.splitlines()
        assert ids[0] == "reg-d4"
        assert ids[1] == "Reg-D4-Detail"

    def test_case_insensitive_id(self, db):
        out = api.lookup("REG-D4", db_path=db)
        assert out.splitlines()[2] == "### reg-d4 [IN]"

    def test_exact_case_wins_over_case_insensitive(self, tmp_path):
        db = str(tmp_path / "t.db")
        api.init_db(db_path=db)
        api.add_node("Alpha", "first", db_path=db)
        api.add_node("alpha", "second", db_path=db)
        out = api.lookup("alpha", db_path=db, format="names-only")
        assert out.splitlines() == ["alpha", "Alpha"]

    def test_text_matches_follow_in_their_old_order(self, db):
        out = api.lookup("D4", db_path=db, format="names-only")
        ids = out.splitlines()
        rest = ids[2:]
        assert rest == sorted(rest)
        assert len(ids) == 20

    def test_out_id_match_stays_hidden(self, db):
        api.retract_node("reg-d4", db_path=db)
        out = api.lookup("reg-d4", db_path=db, format="names-only")
        assert "reg-d4" not in out.splitlines()


@pytest.fixture
def mixed(tmp_path):
    db = str(tmp_path / "mixed.db")
    api.init_db(db_path=db)
    api.add_node("cache-in", "Cache entries expire after an hour", db_path=db)
    api.add_node("cache-out-1", "Cache entries never expire", db_path=db)
    api.add_node("cache-out-2", "Cache entries expire on restart", db_path=db)
    api.add_node("unrelated-out", "Something else entirely", db_path=db)
    for nid in ("cache-out-1", "cache-out-2", "unrelated-out"):
        api.retract_node(nid, db_path=db)
    return db


HINT = "2 matching nodes are OUT; add --show-out"


class TestHiddenOutNote:

    @pytest.mark.parametrize("fmt", ["markdown", "json", "minimal", "names-only"])
    def test_search_notes_hidden_out_in_every_format(self, mixed, fmt):
        out, err, code = run_cli("search", "cache", "--format", fmt, db_path=mixed)
        assert code == 0
        assert HINT in err
        assert "cache-out-1" not in out

    @pytest.mark.parametrize("fmt", ["full", "names-only"])
    def test_lookup_notes_hidden_out_in_every_format(self, mixed, fmt):
        out, err, code = run_cli("lookup", "cache", "--format", fmt, db_path=mixed)
        assert code == 0
        assert HINT in err
        assert "cache-out-1" not in out

    def test_note_when_every_match_is_out(self, mixed):
        out, err, code = run_cli("search", "never", db_path=mixed)
        assert out.strip() == "No results found."
        assert "1 matching node is OUT; add --show-out" in err

    def test_stdout_unchanged(self, mixed):
        out, err, _ = run_cli("search", "cache", "--format", "json", db_path=mixed)
        expected = api.search("cache", format="json", db_path=mixed)
        assert out == expected + "\n"
        json.loads(out)

    def test_no_note_with_show_out(self, mixed):
        out, err, _ = run_cli("search", "cache", "--show-out", db_path=mixed)
        assert "OUT; add --show-out" not in err
        assert "cache-out-1" in out

    def test_no_note_when_nothing_out_matched(self, mixed):
        out, err, _ = run_cli("lookup", "hour", db_path=mixed)
        assert err == ""

    def test_invisible_out_nodes_are_not_counted(self, tmp_path):
        db = str(tmp_path / "acl.db")
        api.init_db(db_path=db)
        api.add_node("open-in", "shared fact", db_path=db)
        api.add_node("secret-out", "shared fact hidden", access_tags=["secret"],
                     db_path=db)
        api.retract_node("secret-out", db_path=db)
        out, err, _ = run_cli("search", "shared", "--visible-to", "public", db_path=db)
        assert "OUT" not in err
        out, err, _ = run_cli("lookup", "shared", "--visible-to", "public", db_path=db)
        assert "OUT" not in err

    def test_api_reports_hidden_ids(self, mixed):
        hidden = []
        api.search("cache", db_path=mixed, out_hidden=hidden)
        assert sorted(hidden) == ["cache-out-1", "cache-out-2"]
        hidden = []
        api.lookup("cache", db_path=mixed, out_hidden=hidden)
        assert sorted(hidden) == ["cache-out-1", "cache-out-2"]


class TestColonSeparatedParts:

    def test_namespaced_id_is_named_by_its_parts(self, tmp_path):
        db = str(tmp_path / "ns.db")
        api.init_db(db_path=db)
        api.add_node("aaa-note", "reg-d4 is cited here", db_path=db)
        api.add_node("ns:reg-d4", "The entry", db_path=db)
        out = api.lookup("reg-d4", db_path=db, format="names-only")
        assert out.splitlines()[0] == "ns:reg-d4"
        out = api.lookup("ns", db_path=db, format="names-only")
        assert out.splitlines()[0] == "ns:reg-d4"


class TestHiddenCountMatchesShowOut:
    """The count is the number of OUT nodes the query returns with --show-out."""

    def _out_ids_with_show_out(self, db, query):
        out = api.lookup(query, db_path=db, include_out=True, format="names-only")
        nodes = {n["id"]: n for n in api.list_nodes(db_path=db)["nodes"]}
        return sorted(i for i in out.splitlines()
                      if i in nodes and nodes[i]["truth_value"] == "OUT")

    @pytest.mark.parametrize("query", ["cache", "never zzz yyy", "expire restart zzz",
                                       "cache-out-1"])
    def test_lookup_count_equals_show_out(self, mixed, query):
        hidden = []
        api.lookup(query, db_path=mixed, out_hidden=hidden)
        assert sorted(hidden) == self._out_ids_with_show_out(mixed, query)

    def test_relaxed_terms_count_the_out_match(self, mixed):
        out, err, _ = run_cli("lookup", "never zzz yyy", db_path=mixed)
        assert "1 matching node is OUT; add --show-out" in err

    @pytest.mark.parametrize("query", ["", "-", "*", "x"])
    def test_lookup_empty_query_prints_no_count(self, mixed, query):
        out, err, _ = run_cli("lookup", query, db_path=mixed)
        assert err == ""

    @pytest.mark.parametrize("query", ["", "-", "*"])
    def test_search_empty_query_prints_no_count(self, mixed, query):
        out, err, _ = run_cli("search", query, db_path=mixed)
        assert "add --show-out" not in err

    def test_search_count_equals_show_out(self, mixed):
        hidden = []
        api.search("cache", db_path=mixed, out_hidden=hidden)
        shown = api.search("cache", db_path=mixed, include_out=True,
                           format="names-only").split()
        assert sorted(hidden) == sorted(i for i in shown if "out" in i)
