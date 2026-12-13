"""Tests for the PostgreSQL-native storage backend."""

import json

import pytest

from tests.conftest import skip_no_pg

pytestmark = [pytest.mark.pg, skip_no_pg]


class TestAddNode:

    def test_add_premise(self, pg_api):
        result = pg_api.add_node("a", "Alpha premise")
        assert result["node_id"] == "a"
        assert result["truth_value"] == "IN"
        assert result["type"] == "premise"

    def test_add_derived_in(self, pg_api):
        pg_api.add_node("a", "Alpha premise")
        result = pg_api.add_node("b", "Beta derived", sl="a")
        assert result["truth_value"] == "IN"
        assert result["type"] == "derived"

    def test_add_derived_out(self, pg_api):
        pg_api.add_node("a", "Alpha premise")
        pg_api.retract_node("a")
        result = pg_api.add_node("b", "Beta derived", sl="a")
        assert result["truth_value"] == "OUT"

    def test_add_with_outlist(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.add_node("blocker", "Blocker node")
        result = pg_api.add_node("c", "C unless blocker", sl="a", unless="blocker")
        assert result["truth_value"] == "OUT"

    def test_add_with_outlist_out(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.add_node("blocker", "Blocker node")
        pg_api.retract_node("blocker")
        result = pg_api.add_node("c", "C unless blocker", sl="a", unless="blocker")
        assert result["truth_value"] == "IN"

    def test_add_duplicate_raises(self, pg_api):
        pg_api.add_node("a", "Alpha")
        with pytest.raises(Exception):
            pg_api.add_node("a", "Alpha again")

    def test_add_with_access_tags(self, pg_api):
        pg_api.add_node("a", "Alpha", access_tags=["billing", "aws"])
        result = pg_api.show_node("a")
        assert result["metadata"]["access_tags"] == ["aws", "billing"]

    def test_access_tag_inheritance(self, pg_api):
        pg_api.add_node("a", "Alpha", access_tags=["billing"])
        pg_api.add_node("b", "Beta", access_tags=["aws"])
        pg_api.add_node("c", "Gamma derived", sl="a,b")
        result = pg_api.show_node("c")
        assert set(result["metadata"]["access_tags"]) == {"aws", "billing"}


class TestRefIntegrity:

    def test_add_node_phantom_antecedent(self, pg_api):
        with pytest.raises(KeyError, match="ghost"):
            pg_api.add_node("b", "Derived B", sl="ghost")

    def test_add_node_phantom_outlist(self, pg_api):
        pg_api.add_node("a", "Alpha")
        with pytest.raises(KeyError, match="ghost"):
            pg_api.add_node("b", "Derived B", sl="a", unless="ghost")

    def test_add_justification_phantom_antecedent(self, pg_api):
        pg_api.add_node("a", "Alpha")
        with pytest.raises(KeyError, match="ghost"):
            pg_api.add_justification("a", sl="ghost")

    def test_add_justification_phantom_outlist(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.add_node("b", "Beta")
        with pytest.raises(KeyError, match="ghost"):
            pg_api.add_justification("b", sl="a", unless="ghost")

    def test_add_node_multiple_missing(self, pg_api):
        with pytest.raises(KeyError, match="x.*y|y.*x"):
            pg_api.add_node("b", "Derived B", sl="x,y")

    def test_add_node_valid_refs(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.add_node("b", "Beta")
        result = pg_api.add_node("c", "Derived C", sl="a,b")
        assert result["truth_value"] == "IN"

    def test_add_node_premise_no_validation(self, pg_api):
        result = pg_api.add_node("a", "Alpha premise")
        assert result["truth_value"] == "IN"


class TestRetractNode:

    def test_retract_premise(self, pg_api):
        pg_api.add_node("a", "Alpha")
        result = pg_api.retract_node("a")
        assert "a" in result["changed"]
        assert "a" in result["went_out"]
        status = pg_api.show_node("a")
        assert status["truth_value"] == "OUT"

    def test_retract_already_out(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.retract_node("a")
        result = pg_api.retract_node("a")
        assert result["changed"] == []

    def test_retract_cascade(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.add_node("b", "Beta", sl="a")
        pg_api.add_node("c", "Gamma", sl="b")
        result = pg_api.retract_node("a")
        assert "a" in result["went_out"]
        assert "b" in result["went_out"]
        assert "c" in result["went_out"]

    def test_retract_with_reason(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.retract_node("a", reason="obsolete")
        result = pg_api.show_node("a")
        assert result["metadata"].get("retract_reason") == "obsolete"

    def test_retract_not_found(self, pg_api):
        with pytest.raises(KeyError):
            pg_api.retract_node("nonexistent")


class TestAssertNode:

    def test_assert_restores(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.retract_node("a")
        result = pg_api.assert_node("a")
        assert "a" in result["changed"]
        assert "a" in result["went_in"]
        status = pg_api.show_node("a")
        assert status["truth_value"] == "IN"

    def test_assert_already_in(self, pg_api):
        pg_api.add_node("a", "Alpha")
        result = pg_api.assert_node("a")
        assert result["changed"] == []

    def test_assert_restores_cascade(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.add_node("b", "Beta", sl="a")
        pg_api.add_node("c", "Gamma", sl="b")
        pg_api.retract_node("a")
        result = pg_api.assert_node("a")
        assert "a" in result["went_in"]
        assert "b" in result["went_in"]
        assert "c" in result["went_in"]


class TestPropagation:

    def test_diamond_dependency(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.add_node("b", "Beta", sl="a")
        pg_api.add_node("c", "Gamma", sl="a")
        pg_api.add_node("d", "Delta", sl="b,c")
        result = pg_api.retract_node("a")
        assert set(result["went_out"]) == {"a", "b", "c", "d"}

    def test_diamond_restoration(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.add_node("b", "Beta", sl="a")
        pg_api.add_node("c", "Gamma", sl="a")
        pg_api.add_node("d", "Delta", sl="b,c")
        pg_api.retract_node("a")
        result = pg_api.assert_node("a")
        assert "b" in result["went_in"]
        assert "c" in result["went_in"]
        assert "d" in result["went_in"]

    def test_outlist_blocks(self, pg_api):
        pg_api.add_node("x", "X premise")
        pg_api.add_node("y", "Y blocker")
        pg_api.add_node("z", "Z unless Y", sl="x", unless="y")
        status = pg_api.show_node("z")
        assert status["truth_value"] == "OUT"

    def test_outlist_unblocks(self, pg_api):
        pg_api.add_node("x", "X premise")
        pg_api.add_node("y", "Y blocker")
        pg_api.add_node("z", "Z unless Y", sl="x", unless="y")
        pg_api.retract_node("y")
        status = pg_api.show_node("z")
        assert status["truth_value"] == "IN"

    def test_outlist_reblocks(self, pg_api):
        pg_api.add_node("x", "X premise")
        pg_api.add_node("y", "Y blocker")
        pg_api.add_node("z", "Z unless Y", sl="x", unless="y")
        pg_api.retract_node("y")
        pg_api.assert_node("y")
        status = pg_api.show_node("z")
        assert status["truth_value"] == "OUT"

    def test_multiple_justifications(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.add_node("b", "Beta")
        pg_api.add_node("c", "Gamma", sl="a")
        pg_api.add_justification("c", sl="b")
        pg_api.retract_node("a")
        status = pg_api.show_node("c")
        assert status["truth_value"] == "IN"

    def test_retracted_pin_skipped(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.add_node("b", "Beta", sl="a")
        pg_api.retract_node("b")
        pg_api.retract_node("a")
        pg_api.assert_node("a")
        status = pg_api.show_node("b")
        assert status["truth_value"] == "OUT"


class TestGetStatus:

    def test_empty(self, pg_api):
        result = pg_api.get_status()
        assert result["nodes"] == []
        assert result["total"] == 0

    def test_with_nodes(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.add_node("b", "Beta")
        pg_api.retract_node("b")
        result = pg_api.get_status()
        assert result["total"] == 2
        assert result["in_count"] == 1

    def test_visible_to_filter(self, pg_api):
        pg_api.add_node("a", "Alpha", access_tags=["secret"])
        pg_api.add_node("b", "Beta")
        result = pg_api.get_status(visible_to=["public"])
        assert len(result["nodes"]) == 1
        assert result["nodes"][0]["id"] == "b"


class TestShowNode:

    def test_show_premise(self, pg_api):
        pg_api.add_node("a", "Alpha")
        result = pg_api.show_node("a")
        assert result["id"] == "a"
        assert result["truth_value"] == "IN"
        assert result["justifications"] == []

    def test_show_derived(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.add_node("b", "Beta", sl="a", label="test")
        result = pg_api.show_node("b")
        assert len(result["justifications"]) == 1
        assert result["justifications"][0]["antecedents"] == ["a"]
        assert result["justifications"][0]["label"] == "test"

    def test_show_dependents(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.add_node("b", "Beta", sl="a")
        result = pg_api.show_node("a")
        assert "b" in result["dependents"]

    def test_show_not_found(self, pg_api):
        with pytest.raises(KeyError):
            pg_api.show_node("nonexistent")

    def test_show_access_denied(self, pg_api):
        pg_api.add_node("a", "Alpha", access_tags=["secret"])
        with pytest.raises(PermissionError):
            pg_api.show_node("a", visible_to=["public"])


class TestSearch:

    def test_search_by_text(self, pg_api):
        pg_api.add_node("a", "Propagation uses breadth-first search")
        pg_api.add_node("b", "Retraction cascades through dependents")
        result = pg_api.search("propagation")
        assert "propagation" in result.lower() or "a" in result

    def test_search_by_id(self, pg_api):
        pg_api.add_node("prop-bfs", "Propagation uses BFS")
        result = pg_api.search("prop-bfs")
        assert "prop-bfs" in result

    def test_search_no_results(self, pg_api):
        pg_api.add_node("a", "Alpha")
        result = pg_api.search("zzzznonexistent")
        assert "No results" in result

    def test_search_compact_format(self, pg_api):
        pg_api.add_node("a", "Alpha belief")
        result = pg_api.search("alpha", format="compact")
        assert "[IN] a" in result

    def test_search_json_format(self, pg_api):
        pg_api.add_node("a", "Alpha belief")
        result = pg_api.search("alpha", format="json")
        data = json.loads(result)
        assert any(d["id"] == "a" for d in data)

    def test_search_with_neighbors(self, pg_api):
        pg_api.add_node("a", "Alpha premise")
        pg_api.add_node("b", "Beta depends on alpha", sl="a")
        result = pg_api.search("beta", format="compact")
        assert "b" in result
        assert "a" in result

    def test_search_dict_format(self, pg_api):
        pg_api.add_node("a", "Alpha belief")
        pg_api.add_node("b", "Beta derived", sl="a")
        result = pg_api.search("alpha", format="dict")
        assert isinstance(result, dict)
        assert result["count"] == 1
        assert result["results"][0]["id"] == "a"
        assert result["results"][0]["truth_value"] == "IN"
        assert len(result["neighbors"]) >= 1

    def test_search_dict_no_results(self, pg_api):
        pg_api.add_node("a", "Alpha")
        result = pg_api.search("zzzznonexistent", format="dict")
        assert result == {"results": [], "count": 0}


class TestListNodes:

    def test_list_all(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.add_node("b", "Beta")
        result = pg_api.list_nodes()
        assert result["count"] == 2

    def test_list_by_status(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.add_node("b", "Beta")
        pg_api.retract_node("b")
        result = pg_api.list_nodes(status="IN")
        assert result["count"] == 1
        assert result["nodes"][0]["id"] == "a"

    def test_list_premises_only(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.add_node("b", "Beta", sl="a")
        result = pg_api.list_nodes(premises_only=True)
        assert result["count"] == 1
        assert result["nodes"][0]["id"] == "a"

    def test_list_has_dependents(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.add_node("b", "Beta", sl="a")
        pg_api.add_node("c", "Gamma")
        result = pg_api.list_nodes(has_dependents=True)
        assert result["count"] == 1
        assert result["nodes"][0]["id"] == "a"

    def test_list_by_namespace(self, pg_api):
        pg_api.add_node("ns1:a", "Alpha")
        pg_api.add_node("ns2:b", "Beta")
        result = pg_api.list_nodes(namespace="ns1")
        assert result["count"] == 1
        assert result["nodes"][0]["id"] == "ns1:a"


class TestListGated:

    def test_no_gates(self, pg_api):
        pg_api.add_node("a", "Alpha")
        result = pg_api.list_gated()
        assert result["blockers"] == {}
        assert result["gated_count"] == 0

    def test_active_gate(self, pg_api):
        pg_api.add_node("premise", "Supporting premise")
        pg_api.add_node("blocker", "Defect premise")
        pg_api.add_node("gated", "Conclusion unless blocker", sl="premise", unless="blocker")
        result = pg_api.list_gated()
        assert result["blocker_count"] == 1
        assert result["gated_count"] == 1
        assert "blocker" in result["blockers"]
        assert result["blockers"]["blocker"]["gated"][0]["id"] == "gated"

    def test_satisfied_gate(self, pg_api):
        pg_api.add_node("premise", "Supporting premise")
        pg_api.add_node("blocker", "Defect premise")
        pg_api.add_node("gated", "Conclusion unless blocker", sl="premise", unless="blocker")
        pg_api.retract_node("blocker")
        result = pg_api.list_gated()
        assert result["blockers"] == {}

    def test_multiple_gated_per_blocker(self, pg_api):
        pg_api.add_node("premise", "Supporting premise")
        pg_api.add_node("blocker", "Defect")
        pg_api.add_node("g1", "Gated 1", sl="premise", unless="blocker")
        pg_api.add_node("g2", "Gated 2", sl="premise", unless="blocker")
        result = pg_api.list_gated()
        assert result["blocker_count"] == 1
        assert result["gated_count"] == 2

    def test_blocker_text_included(self, pg_api):
        pg_api.add_node("premise", "Supporting premise")
        pg_api.add_node("bug-123", "Null check missing")
        pg_api.add_node("gated", "X is safe", sl="premise", unless="bug-123")
        result = pg_api.list_gated()
        assert result["blockers"]["bug-123"]["text"] == "Null check missing"


class TestGetLog:

    def test_log_after_add(self, pg_api):
        pg_api.add_node("a", "Alpha")
        result = pg_api.get_log()
        assert len(result["entries"]) >= 1
        assert result["entries"][-1]["action"] == "add"

    def test_log_last(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.add_node("b", "Beta")
        pg_api.retract_node("a")
        result = pg_api.get_log(last=1)
        assert len(result["entries"]) == 1


class TestAddJustification:

    def test_add_justification_changes_truth(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.add_node("b", "Beta")
        pg_api.retract_node("b")
        result = pg_api.add_justification("b", sl="a")
        assert result["old_truth_value"] == "OUT"
        assert result["new_truth_value"] == "IN"

    def test_add_justification_not_found(self, pg_api):
        with pytest.raises(KeyError):
            pg_api.add_justification("nonexistent", sl="a")


class TestNogood:

    def test_add_nogood_active(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.add_node("b", "Beta")
        result = pg_api.add_nogood(["a", "b"])
        assert result["backtracked_to"] is not None
        # One of a or b should be retracted
        a = pg_api.show_node("a")
        b = pg_api.show_node("b")
        assert a["truth_value"] == "OUT" or b["truth_value"] == "OUT"

    def test_add_nogood_inactive(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.add_node("b", "Beta")
        pg_api.retract_node("b")
        result = pg_api.add_nogood(["a", "b"])
        assert result["backtracked_to"] is None
        assert result["changed"] == []

    def test_add_nogood_not_found(self, pg_api):
        with pytest.raises(KeyError):
            pg_api.add_nogood(["nonexistent"])


class TestFindCulprits:

    def test_find_culprits(self, pg_api):
        pg_api.add_node("premise-a", "Alpha", source="code.py")
        pg_api.add_node("premise-b", "Beta")
        pg_api.add_node("derived", "Gamma", sl="premise-a,premise-b")
        result = pg_api.find_culprits(["premise-a", "premise-b"])
        assert len(result["culprits"]) >= 1
        # premise-b should be less entrenched (no source)
        assert result["culprits"][0]["premise"] == "premise-b"


class TestExplainNode:

    def test_explain_premise(self, pg_api):
        pg_api.add_node("a", "Alpha")
        result = pg_api.explain_node("a")
        assert result["steps"][0]["reason"] == "premise"

    def test_explain_derived_in(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.add_node("b", "Beta", sl="a", label="test")
        result = pg_api.explain_node("b")
        assert result["steps"][0]["truth_value"] == "IN"
        assert "SL" in result["steps"][0]["reason"]
        assert result["steps"][0]["antecedents"] == ["a"]

    def test_explain_derived_out(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.add_node("b", "Beta", sl="a")
        pg_api.retract_node("a")
        result = pg_api.explain_node("b")
        assert result["steps"][0]["truth_value"] == "OUT"
        assert "a" in result["steps"][0]["failed_antecedents"]


class TestTraceAssumptions:

    def test_trace_premise(self, pg_api):
        pg_api.add_node("a", "Alpha")
        result = pg_api.trace_assumptions("a")
        assert result["premises"] == ["a"]

    def test_trace_chain(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.add_node("b", "Beta", sl="a")
        pg_api.add_node("c", "Gamma", sl="b")
        result = pg_api.trace_assumptions("c")
        assert "a" in result["premises"]

    def test_trace_diamond(self, pg_api):
        pg_api.add_node("p1", "Premise 1")
        pg_api.add_node("p2", "Premise 2")
        pg_api.add_node("d1", "Derived 1", sl="p1")
        pg_api.add_node("d2", "Derived 2", sl="p2")
        pg_api.add_node("top", "Top", sl="d1,d2")
        result = pg_api.trace_assumptions("top")
        assert set(result["premises"]) == {"p1", "p2"}


class TestMultiTenancy:

    def test_projects_isolated(self, pg_api):
        import os
        import uuid
        from reasons.pg import PgApi

        pg_api.add_node("shared-id", "Project 1 data")

        project2 = str(uuid.uuid4())
        api2 = PgApi(os.environ["DATABASE_URL"], project2)
        api2.init_db()

        try:
            result = api2.get_status()
            assert result["total"] == 0

            api2.add_node("shared-id", "Project 2 data")
            p1 = pg_api.show_node("shared-id")
            p2 = api2.show_node("shared-id")
            assert p1["text"] == "Project 1 data"
            assert p2["text"] == "Project 2 data"
        finally:
            with api2.conn.cursor() as cur:
                for table in ("rms_propagation_log", "rms_justifications",
                              "rms_nogoods", "rms_network_meta", "rms_nodes"):
                    cur.execute(f"DELETE FROM {table} WHERE domain_id = %s", (project2,))
            api2.conn.commit()
            api2.close()


class TestWhatIf:

    def test_what_if_retract_cascade(self, pg_api):
        pg_api.add_node("a", "Premise A")
        pg_api.add_node("b", "Derived B", sl="a")
        pg_api.add_node("c", "Derived C", sl="b")
        result = pg_api.what_if_retract("a")
        assert result["already_out"] is False
        assert result["total_affected"] == 2
        ids = [r["id"] for r in result["retracted"]]
        assert "b" in ids
        assert "c" in ids
        assert result["retracted"][0]["depth"] == 1  # b
        assert result["retracted"][1]["depth"] == 2  # c

    def test_what_if_retract_already_out(self, pg_api):
        pg_api.add_node("a", "Premise A")
        pg_api.retract_node("a")
        result = pg_api.what_if_retract("a")
        assert result["already_out"] is True
        assert result["total_affected"] == 0

    def test_what_if_retract_not_found(self, pg_api):
        with pytest.raises(KeyError):
            pg_api.what_if_retract("missing")

    def test_what_if_retract_no_mutation(self, pg_api):
        pg_api.add_node("a", "Premise A")
        pg_api.add_node("b", "Derived B", sl="a")
        pg_api.what_if_retract("a")
        status = pg_api.get_status()
        assert status["in_count"] == 2

    def test_what_if_assert_restores(self, pg_api):
        pg_api.add_node("a", "Premise A")
        pg_api.add_node("b", "Derived B", sl="a")
        pg_api.retract_node("a")
        result = pg_api.what_if_assert("a")
        assert result["already_in"] is False
        assert result["total_affected"] == 1
        assert result["restored"][0]["id"] == "b"
        assert result["restored"][0]["depth"] == 1

    def test_what_if_assert_already_in(self, pg_api):
        pg_api.add_node("a", "Premise A")
        result = pg_api.what_if_assert("a")
        assert result["already_in"] is True
        assert result["total_affected"] == 0

    def test_what_if_assert_not_found(self, pg_api):
        with pytest.raises(KeyError):
            pg_api.what_if_assert("missing")

    def test_what_if_assert_no_mutation(self, pg_api):
        pg_api.add_node("a", "Premise A")
        pg_api.add_node("b", "Derived B", sl="a")
        pg_api.retract_node("a")
        pg_api.what_if_assert("a")
        status = pg_api.get_status()
        assert status["in_count"] == 0

    def test_what_if_retract_dependents_field(self, pg_api):
        pg_api.add_node("a", "Premise A")
        pg_api.add_node("b", "Derived B", sl="a")
        pg_api.add_node("c", "Derived C", sl="b")
        result = pg_api.what_if_retract("a")
        b_info = next(r for r in result["retracted"] if r["id"] == "b")
        assert b_info["dependents"] == 1  # c depends on b

    def test_what_if_retract_with_outlist_restoration(self, pg_api):
        pg_api.add_node("premise", "Supporting premise")
        pg_api.add_node("blocker", "Blocker node")
        pg_api.add_node("gated", "Gated belief", sl="premise", unless="blocker")
        # gated is OUT because blocker is IN
        status = pg_api.show_node("gated")
        assert status["truth_value"] == "OUT"
        result = pg_api.what_if_retract("blocker")
        assert len(result["restored"]) == 1
        assert result["restored"][0]["id"] == "gated"
        assert result["restored"][0]["depth"] == 1
        # Verify no mutation
        status = pg_api.show_node("gated")
        assert status["truth_value"] == "OUT"


class TestChallenge:

    def test_challenge_premise(self, pg_api):
        pg_api.add_node("a", "Alpha premise")
        result = pg_api.challenge("a", "Alpha is wrong")
        assert result["challenge_id"] == "challenge-a"
        assert result["target_id"] == "a"
        assert "a" in result["changed"]
        status = pg_api.show_node("a")
        assert status["truth_value"] == "OUT"

    def test_challenge_derived(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.add_node("b", "Beta", sl="a")
        result = pg_api.challenge("b", "Beta is wrong")
        assert "b" in result["changed"]
        status = pg_api.show_node("b")
        assert status["truth_value"] == "OUT"

    def test_challenge_already_out(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.retract_node("a")
        result = pg_api.challenge("a", "Alpha is wrong")
        assert result["challenge_id"] == "challenge-a"
        # Target was already OUT, no change
        assert "a" not in result["changed"]

    def test_challenge_custom_id(self, pg_api):
        pg_api.add_node("a", "Alpha")
        result = pg_api.challenge("a", "Alpha is wrong", challenge_id="my-challenge")
        assert result["challenge_id"] == "my-challenge"
        status = pg_api.show_node("my-challenge")
        assert status["truth_value"] == "IN"

    def test_challenge_auto_id_collision(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.add_node("challenge-a", "Existing node")
        result = pg_api.challenge("a", "Alpha is wrong")
        assert result["challenge_id"] == "challenge-a-2"

    def test_challenge_not_found(self, pg_api):
        with pytest.raises(KeyError):
            pg_api.challenge("nonexistent", "reason")

    def test_challenge_source(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.challenge("a", "Alpha is wrong")
        challenge = pg_api.show_node("challenge-a")
        assert challenge["source"] == "challenge"

    def test_challenge_metadata(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.challenge("a", "Alpha is wrong")
        # Challenge node has challenge_target metadata
        challenge = pg_api.show_node("challenge-a")
        assert challenge["metadata"]["challenge_target"] == "a"
        # Target has challenges list in metadata
        target = pg_api.show_node("a")
        assert "challenge-a" in target["metadata"]["challenges"]

    def test_challenge_cascade(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.add_node("b", "Beta", sl="a")
        pg_api.add_node("c", "Gamma", sl="b")
        result = pg_api.challenge("a", "Alpha is wrong")
        assert "a" in result["changed"]
        assert "b" in result["changed"]
        assert "c" in result["changed"]


class TestDefend:

    def test_defend_restores_target(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.challenge("a", "Alpha is wrong")
        assert pg_api.show_node("a")["truth_value"] == "OUT"
        result = pg_api.defend("a", "challenge-a", "Alpha is right")
        assert result["defense_id"] == "defense-challenge-a"
        assert pg_api.show_node("challenge-a")["truth_value"] == "OUT"
        assert pg_api.show_node("a")["truth_value"] == "IN"

    def test_defend_cascade(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.add_node("b", "Beta", sl="a")
        pg_api.challenge("a", "Alpha is wrong")
        assert pg_api.show_node("b")["truth_value"] == "OUT"
        pg_api.defend("a", "challenge-a", "Alpha is right")
        assert pg_api.show_node("a")["truth_value"] == "IN"
        assert pg_api.show_node("b")["truth_value"] == "IN"

    def test_defend_metadata(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.challenge("a", "Alpha is wrong")
        pg_api.defend("a", "challenge-a", "Alpha is right")
        defense = pg_api.show_node("defense-challenge-a")
        assert defense["metadata"]["defense_target"] == "challenge-a"
        assert defense["metadata"]["defends"] == "a"

    def test_defend_not_found(self, pg_api):
        pg_api.add_node("a", "Alpha")
        with pytest.raises(KeyError):
            pg_api.defend("a", "nonexistent", "reason")
        with pytest.raises(KeyError):
            pg_api.defend("nonexistent", "a", "reason")

    def test_defend_custom_id(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.challenge("a", "Alpha is wrong")
        result = pg_api.defend("a", "challenge-a", "Alpha is right", defense_id="my-defense")
        assert result["defense_id"] == "my-defense"
        assert pg_api.show_node("my-defense")["truth_value"] == "IN"

    def test_defend_duplicate_id_raises(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.add_node("existing", "Existing node")
        pg_api.challenge("a", "Alpha is wrong")
        with pytest.raises(ValueError, match="Defense node"):
            pg_api.defend("a", "challenge-a", "reason", defense_id="existing")

    def test_defend_multiple_challenges(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.challenge("a", "First challenge")
        pg_api.challenge("a", "Second challenge")
        assert pg_api.show_node("a")["truth_value"] == "OUT"
        # Defend against only the first challenge
        pg_api.defend("a", "challenge-a", "First defense")
        # Target should stay OUT because second challenge remains
        assert pg_api.show_node("challenge-a")["truth_value"] == "OUT"
        assert pg_api.show_node("challenge-a-2")["truth_value"] == "IN"
        assert pg_api.show_node("a")["truth_value"] == "OUT"
        # Defend against the second challenge too
        pg_api.defend("a", "challenge-a-2", "Second defense")
        assert pg_api.show_node("a")["truth_value"] == "IN"


class TestCompact:

    def test_compact_empty(self, pg_api):
        result = pg_api.compact()
        assert "0 nodes tracked" in result
        assert "Belief State Summary" in result
        assert "Token count:" in result

    def test_compact_in_nodes(self, pg_api):
        pg_api.add_node("a", "Alpha premise")
        pg_api.add_node("b", "Beta premise")
        pg_api.add_node("c", "Gamma derived", sl="a")
        result = pg_api.compact()
        assert "3 nodes tracked" in result
        assert "## IN (active)" in result
        assert "a" in result
        assert "b" in result
        assert "c" in result

    def test_compact_out_nodes(self, pg_api):
        pg_api.add_node("a", "Alpha premise")
        pg_api.retract_node("a", reason="obsolete")
        result = pg_api.compact(include_out=True)
        assert "## OUT (retracted)" in result
        assert "obsolete" in result

    def test_compact_default_excludes_out_nodes(self, pg_api):
        pg_api.add_node("active", "Active belief")
        pg_api.add_node("retracted", "Retracted belief")
        pg_api.retract_node("retracted", reason="obsolete")
        result = pg_api.compact()
        assert "active" in result
        assert "retracted" not in result
        assert "OUT (retracted)" not in result

    def test_compact_budget(self, pg_api):
        for i in range(20):
            pg_api.add_node(f"node-{i:02d}", f"This is belief number {i} with some text")
        result_small = pg_api.compact(budget=50)
        result_large = pg_api.compact(budget=5000)
        assert len(result_small) < len(result_large)
        assert "omitted" in result_small or "Token count:" in result_small

    def test_compact_visible_to(self, pg_api):
        pg_api.add_node("public", "Public belief")
        pg_api.add_node("secret", "Secret belief", access_tags=["admin"])
        result = pg_api.compact(visible_to=["user"])
        assert "public" in result
        assert "secret" not in result

    def test_compact_nogoods(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.add_node("b", "Beta")
        pg_api.add_nogood(["a", "b"])
        result = pg_api.compact(budget=5000, include_out=True)
        assert "## Nogoods" in result
        assert "nogood-a-b" in result

    def test_compact_default_hides_nogood_with_out_node(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.add_node("b", "Beta")
        # Recording the nogood retracts one of its nodes.
        pg_api.add_nogood(["a", "b"])
        result = pg_api.compact(budget=5000)
        assert "0 nogoods" in result
        assert "Nogoods" not in result
        assert "nogood-a-b" not in result

    def test_compact_nogoods_filtered_by_visible_to(self, pg_api):
        pg_api.add_node("public", "Public belief")
        pg_api.add_node("secret", "Secret belief", access_tags=["admin"])
        pg_api.add_nogood(["public", "secret"])
        # Recording the nogood retracts one of its nodes, so OUT nodes are
        # included to keep both visible to a reader with access.
        # Nogood references a secret node — should be hidden from non-admin
        result = pg_api.compact(budget=5000, visible_to=["user"], include_out=True)
        assert "Nogoods" not in result
        assert "nogood-public-secret" not in result
        # Admin can see the nogood
        result_admin = pg_api.compact(budget=5000, visible_to=["admin"],
                                      include_out=True)
        assert "## Nogoods" in result_admin
        assert "nogood-public-secret" in result_admin

    def test_compact_dependent_count_sorting(self, pg_api):
        pg_api.add_node("root", "Root node")
        pg_api.add_node("d1", "Dep 1", sl="root")
        pg_api.add_node("d2", "Dep 2", sl="root")
        pg_api.add_node("d3", "Dep 3", sl="root")
        pg_api.add_node("leaf", "Leaf node")
        result = pg_api.compact(budget=5000)
        # root has 3 dependents, should appear before leaf (0 dependents)
        root_pos = result.index("root")
        leaf_pos = result.index("leaf")
        assert root_pos < leaf_pos

    def test_compact_summary_nodes(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.add_node("b", "Beta")
        # Create a summary node that covers a and b
        pg_api.add_node("summary", "Summary of a and b", sl="a,b")
        # Manually set summarizes metadata
        with pg_api.conn.cursor() as cur:
            cur.execute(
                "UPDATE rms_nodes SET metadata = %s WHERE id = %s AND domain_id = %s",
                (json.dumps({"summarizes": ["a", "b"]}), "summary", pg_api.domain_id),
            )
        pg_api.conn.commit()
        result = pg_api.compact(budget=5000)
        assert "[summary]" in result
        assert "hidden by summaries" in result


class TestExportNetwork:

    def test_export_empty(self, pg_api):
        result = pg_api.export_network()
        assert result["nodes"] == {}
        assert result["nogoods"] == []

    def test_export_premises(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.add_node("b", "Beta")
        result = pg_api.export_network()
        assert "a" in result["nodes"]
        assert "b" in result["nodes"]
        assert result["nodes"]["a"]["text"] == "Alpha"
        assert result["nodes"]["a"]["truth_value"] == "IN"
        assert result["nodes"]["a"]["justifications"] == []

    def test_export_with_justifications(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.add_node("b", "Beta", sl="a")
        result = pg_api.export_network()
        justs = result["nodes"]["b"]["justifications"]
        assert len(justs) == 1
        assert justs[0]["type"] == "SL"
        assert justs[0]["antecedents"] == ["a"]

    def test_export_with_outlist(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.add_node("blocker", "Blocker")
        pg_api.retract_node("blocker")
        pg_api.add_node("c", "Gated", sl="a", unless="blocker")
        result = pg_api.export_network()
        justs = result["nodes"]["c"]["justifications"]
        assert justs[0]["outlist"] == ["blocker"]

    def test_export_with_nogoods(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.add_node("b", "Beta")
        pg_api.add_nogood(["a", "b"])
        result = pg_api.export_network()
        assert len(result["nogoods"]) == 1
        assert set(result["nogoods"][0]["nodes"]) == {"a", "b"}

    def test_export_source_fields(self, pg_api):
        pg_api.add_node("a", "Alpha", source="test.py", source_url="https://example.com")
        result = pg_api.export_network()
        assert result["nodes"]["a"]["source"] == "test.py"
        assert result["nodes"]["a"]["source_url"] == "https://example.com"

    def test_export_filters_private_metadata(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.retract_node("a", reason="test")
        result = pg_api.export_network()
        assert "_retracted" not in result["nodes"]["a"]["metadata"]

    def test_export_visible_to(self, pg_api):
        pg_api.add_node("a", "Alpha", access_tags=["billing"])
        pg_api.add_node("b", "Beta", access_tags=["ops"])
        result = pg_api.export_network(visible_to=["billing"])
        assert "a" in result["nodes"]
        assert "b" not in result["nodes"]


class TestRemoveJustification:

    def test_remove_one_of_two(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.add_node("b", "Beta")
        pg_api.add_node("c", "Gamma", sl="a")
        pg_api.add_justification("c", sl="b")
        result = pg_api.remove_justification("c", 0)
        assert result["remaining"] == 1
        assert result["removed"]["antecedents"] == ["a"]

    def test_remove_last_raises(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.add_node("c", "Gamma", sl="a")
        with pytest.raises(ValueError, match="only one justification"):
            pg_api.remove_justification("c", 0)

    def test_remove_premise_raises(self, pg_api):
        pg_api.add_node("a", "Alpha")
        with pytest.raises(ValueError, match="premise"):
            pg_api.remove_justification("a", 0)

    def test_remove_invalid_index(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.add_node("b", "Beta")
        pg_api.add_node("c", "Gamma", sl="a")
        pg_api.add_justification("c", sl="b")
        with pytest.raises(IndexError):
            pg_api.remove_justification("c", 5)

    def test_remove_not_found(self, pg_api):
        with pytest.raises(KeyError):
            pg_api.remove_justification("nonexistent", 0)

    def test_remove_causes_truth_change(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.add_node("b", "Beta")
        pg_api.retract_node("b")
        pg_api.add_node("c", "Gamma", sl="a")
        pg_api.add_justification("c", sl="b")
        # c is IN via first justification (a is IN)
        result = pg_api.remove_justification("c", 0)
        # Now only justification is sl=b, but b is OUT → c goes OUT
        assert result["old_truth_value"] == "IN"
        assert result["new_truth_value"] == "OUT"

    def test_remove_propagates(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.add_node("b", "Beta")
        pg_api.add_node("c", "Gamma", sl="a")
        pg_api.add_justification("c", sl="b")
        pg_api.add_node("d", "Delta", sl="c")
        pg_api.retract_node("b")
        # Remove first justification (sl=a), leaving only sl=b (b is OUT)
        result = pg_api.remove_justification("c", 0)
        assert result["new_truth_value"] == "OUT"
        assert "d" in result["changed"]


class TestConvertToPremise:

    def test_convert_derived_to_premise(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.add_node("b", "Beta", sl="a")
        result = pg_api.convert_to_premise("b")
        assert result["old_justifications"] == 1
        assert result["truth_value"] == "IN"
        node = pg_api.show_node("b")
        assert node["justifications"] == []

    def test_convert_out_to_in(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.add_node("b", "Beta", sl="a")
        pg_api.retract_node("a")
        assert pg_api.show_node("b")["truth_value"] == "OUT"
        result = pg_api.convert_to_premise("b")
        assert result["truth_value"] == "IN"
        assert "b" in result["changed"]

    def test_convert_propagates(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.add_node("b", "Beta", sl="a")
        pg_api.add_node("c", "Gamma", sl="b")
        pg_api.retract_node("a")
        assert pg_api.show_node("c")["truth_value"] == "OUT"
        result = pg_api.convert_to_premise("b")
        assert "c" in result["changed"]
        assert pg_api.show_node("c")["truth_value"] == "IN"

    def test_convert_not_found(self, pg_api):
        with pytest.raises(KeyError):
            pg_api.convert_to_premise("nonexistent")

    def test_convert_premise_noop(self, pg_api):
        pg_api.add_node("a", "Alpha")
        result = pg_api.convert_to_premise("a")
        assert result["old_justifications"] == 0
        assert result["truth_value"] == "IN"


class TestGetBeliefSet:

    def test_empty(self, pg_api):
        result = pg_api.get_belief_set()
        assert result == []

    def test_all_in(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.add_node("b", "Beta")
        assert set(pg_api.get_belief_set()) == {"a", "b"}

    def test_mixed(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.add_node("b", "Beta")
        pg_api.retract_node("b")
        result = pg_api.get_belief_set()
        assert result == ["a"]


class TestPropagate:

    def test_no_changes(self, pg_api):
        pg_api.add_node("a", "Alpha")
        result = pg_api.propagate()
        assert result["changed"] == []

    def test_fixes_stale_truth(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.add_node("b", "Beta", sl="a")
        with pg_api.conn.cursor() as cur:
            cur.execute(
                "UPDATE rms_nodes SET truth_value = 'OUT' "
                "WHERE id = 'b' AND domain_id = %s",
                (pg_api.domain_id,),
            )
        pg_api.conn.commit()
        result = pg_api.propagate()
        assert "b" in result["changed"]
        assert pg_api.show_node("b")["truth_value"] == "IN"

    def test_cascade(self, pg_api):
        pg_api.add_node("a", "Alpha")
        pg_api.add_node("b", "Beta", sl="a")
        pg_api.add_node("c", "Gamma", sl="b")
        with pg_api.conn.cursor() as cur:
            cur.execute(
                "UPDATE rms_nodes SET truth_value = 'OUT' "
                "WHERE id IN ('b', 'c') AND domain_id = %s",
                (pg_api.domain_id,),
            )
        pg_api.conn.commit()
        result = pg_api.propagate()
        assert set(result["changed"]) >= {"b", "c"}

    def test_empty_network(self, pg_api):
        result = pg_api.propagate()
        assert result["changed"] == []


class TestSupersede:

    def test_makes_old_out(self, pg_api):
        pg_api.add_node("old", "Old belief")
        pg_api.add_node("new", "New belief")
        result = pg_api.supersede("old", "new")
        assert result["old_id"] == "old"
        assert result["new_id"] == "new"
        assert "old" in result["changed"]
        assert pg_api.show_node("old")["truth_value"] == "OUT"

    def test_metadata(self, pg_api):
        pg_api.add_node("old", "Old belief")
        pg_api.add_node("new", "New belief")
        pg_api.supersede("old", "new")
        old = pg_api.show_node("old")
        new = pg_api.show_node("new")
        assert old["metadata"]["superseded_by"] == "new"
        assert "old" in new["metadata"]["supersedes"]

    def test_reversible(self, pg_api):
        pg_api.add_node("old", "Old")
        pg_api.add_node("new", "New")
        pg_api.supersede("old", "new")
        assert pg_api.show_node("old")["truth_value"] == "OUT"
        pg_api.retract_node("new")
        assert pg_api.show_node("old")["truth_value"] == "IN"

    def test_cascade(self, pg_api):
        pg_api.add_node("old", "Old")
        pg_api.add_node("dep", "Depends on old", sl="old")
        pg_api.add_node("new", "New")
        result = pg_api.supersede("old", "new")
        assert "dep" in result["changed"]
        assert pg_api.show_node("dep")["truth_value"] == "OUT"

    def test_not_found(self, pg_api):
        pg_api.add_node("a", "Alpha")
        with pytest.raises(KeyError):
            pg_api.supersede("a", "missing")
        with pytest.raises(KeyError):
            pg_api.supersede("missing", "a")


class TestSummarize:

    def test_create_summary(self, pg_api):
        pg_api.add_node("a", "Premise A")
        pg_api.add_node("b", "Premise B")
        result = pg_api.summarize("s", "Summary of A and B", over=["a", "b"])
        assert result["summary_id"] == "s"
        assert result["truth_value"] == "IN"
        assert result["over"] == ["a", "b"]

    def test_metadata(self, pg_api):
        pg_api.add_node("a", "A")
        pg_api.add_node("b", "B")
        pg_api.summarize("s", "Summary", over=["a", "b"])
        summary = pg_api.show_node("s")
        assert summary["metadata"]["summarizes"] == ["a", "b"]
        a = pg_api.show_node("a")
        assert "s" in a["metadata"]["summarized_by"]

    def test_out_when_antecedent_out(self, pg_api):
        pg_api.add_node("a", "A")
        pg_api.add_node("b", "B")
        pg_api.summarize("s", "Summary", over=["a", "b"])
        pg_api.retract_node("a")
        assert pg_api.show_node("s")["truth_value"] == "OUT"

    def test_duplicate_raises(self, pg_api):
        pg_api.add_node("a", "A")
        pg_api.summarize("s", "Summary", over=["a"])
        with pytest.raises(ValueError):
            pg_api.summarize("s", "Dup", over=["a"])

    def test_missing_node_raises(self, pg_api):
        pg_api.add_node("a", "A")
        with pytest.raises(KeyError):
            pg_api.summarize("s", "Summary", over=["a", "missing"])


class TestTraceAccessTags:

    def test_premise_returns_own_tags(self, pg_api):
        pg_api.add_node("a", "A", access_tags=["finance"])
        result = pg_api.trace_access_tags("a")
        assert result["access_tags"] == ["finance"]

    def test_no_tags_returns_empty(self, pg_api):
        pg_api.add_node("a", "A")
        result = pg_api.trace_access_tags("a")
        assert result["access_tags"] == []

    def test_chain_collects_all(self, pg_api):
        pg_api.add_node("a", "A", access_tags=["finance"])
        pg_api.add_node("b", "B", sl="a", access_tags=["hr"])
        pg_api.add_node("c", "C", sl="b")
        result = pg_api.trace_access_tags("c")
        assert result["access_tags"] == ["finance", "hr"]

    def test_not_found(self, pg_api):
        with pytest.raises(KeyError):
            pg_api.trace_access_tags("missing")

    def test_visible_to_denied(self, pg_api):
        pg_api.add_node("a", "A", access_tags=["finance"])
        with pytest.raises(PermissionError):
            pg_api.trace_access_tags("a", visible_to=["hr"])


class TestEnsureNamespace:

    def test_creates_active_node(self, pg_api):
        result = pg_api.ensure_namespace("agent1")
        assert result["namespace"] == "agent1"
        assert result["active_node"] == "agent1:active"
        assert result["created"] is True
        node = pg_api.show_node("agent1:active")
        assert node["truth_value"] == "IN"
        meta = node["metadata"]
        assert meta["agent"] == "agent1"
        assert meta["role"] == "agent_premise"

    def test_idempotent(self, pg_api):
        pg_api.ensure_namespace("agent1")
        result = pg_api.ensure_namespace("agent1")
        assert result["created"] is False
        assert result["active_node"] == "agent1:active"

    def test_multiple_namespaces(self, pg_api):
        pg_api.ensure_namespace("alice")
        pg_api.ensure_namespace("bob")
        n1 = pg_api.show_node("alice:active")
        n2 = pg_api.show_node("bob:active")
        assert n1["truth_value"] == "IN"
        assert n2["truth_value"] == "IN"


class TestListNamespaces:

    def test_empty(self, pg_api):
        result = pg_api.list_namespaces()
        assert result["namespaces"] == []

    def test_with_counts(self, pg_api):
        pg_api.add_node("a", "A", namespace="ns1")
        pg_api.add_node("b", "B", namespace="ns1")
        pg_api.add_node("c", "C", namespace="ns2")
        result = pg_api.list_namespaces()
        ns_map = {ns["namespace"]: ns for ns in result["namespaces"]}
        assert "ns1" in ns_map
        assert "ns2" in ns_map
        assert ns_map["ns1"]["total_beliefs"] == 2
        assert ns_map["ns1"]["in_beliefs"] == 2
        assert ns_map["ns1"]["active"] is True
        assert ns_map["ns2"]["total_beliefs"] == 1

    def test_inactive_namespace(self, pg_api):
        pg_api.add_node("a", "A", namespace="ns1")
        pg_api.retract_node("ns1:active")
        result = pg_api.list_namespaces()
        ns = result["namespaces"][0]
        assert ns["active"] is False
        assert ns["in_beliefs"] == 0


class TestNamespaceAddNode:

    def test_prefixes_node_id(self, pg_api):
        result = pg_api.add_node("belief1", "A belief", namespace="agent1")
        assert result["node_id"] == "agent1:belief1"

    def test_auto_creates_premise(self, pg_api):
        pg_api.add_node("belief1", "A belief", namespace="agent1")
        node = pg_api.show_node("agent1:active")
        assert node["truth_value"] == "IN"
        assert node["metadata"]["role"] == "agent_premise"

    def test_cascade_on_retract(self, pg_api):
        pg_api.add_node("belief1", "A belief", namespace="agent1")
        assert pg_api.show_node("agent1:belief1")["truth_value"] == "IN"
        pg_api.retract_node("agent1:active")
        assert pg_api.show_node("agent1:belief1")["truth_value"] == "OUT"

    def test_no_double_prefix(self, pg_api):
        result = pg_api.add_node("agent1:belief1", "Already prefixed", namespace="agent1")
        assert result["node_id"] == "agent1:belief1"

    def test_resolves_antecedent_ids(self, pg_api):
        pg_api.add_node("premise", "P", namespace="agent1")
        result = pg_api.add_node("derived", "D", sl="premise", namespace="agent1")
        assert result["node_id"] == "agent1:derived"
        assert result["truth_value"] == "IN"
        info = pg_api.explain_node("agent1:derived")
        antecedents = info["steps"][0].get("antecedents", [])
        assert "agent1:premise" in antecedents
        assert "agent1:active" in antecedents


class TestNamespaceAddJustification:

    def test_prefixes_ids(self, pg_api):
        pg_api.add_node("a", "A", namespace="ns1")
        pg_api.add_node("b", "B", namespace="ns1")
        result = pg_api.add_justification("b", sl="a", namespace="ns1")
        assert result["node_id"] == "ns1:b"

    def test_works_with_namespaced_nodes(self, pg_api):
        pg_api.add_node("a", "A", namespace="ns1")
        pg_api.add_node("b", "B", namespace="ns1")
        pg_api.retract_node("ns1:b")
        assert pg_api.show_node("ns1:b")["truth_value"] == "OUT"
        pg_api.assert_node("ns1:b")
        result = pg_api.add_justification("b", sl="a", namespace="ns1")
        assert result["new_truth_value"] == "IN"


class TestPropagationFollowsTheDefinition:
    """A node with no justification is IN unless retracted; a derived node
    is IN where some justification has all antecedents IN and every outlist
    node OUT. The same minimal cases as in tests/test_network.py."""

    def test_node_changed_earlier_in_a_pass_is_evaluated_again(self, pg_api):
        """x is reached from p before a is restored (a is two hops from p)."""
        pg_api.add_node("p", "P")
        pg_api.add_node("q", "Q")
        pg_api.add_node("b", "B", sl="p")
        pg_api.add_node("a", "A", sl="b")
        pg_api.add_node("x", "X", sl="a")
        pg_api.add_justification("x", sl="q", unless="p")
        pg_api.retract_node("p")
        pg_api.assert_node("p")
        assert pg_api.show_node("a")["truth_value"] == "IN"
        assert pg_api.show_node("x")["truth_value"] == "IN"

    def test_justification_added_to_a_retracted_node_ends_the_retraction(self, pg_api):
        pg_api.add_node("p", "P")
        pg_api.add_node("d", "D", sl="p")
        pg_api.retract_node("d")
        pg_api.add_justification("d", sl="p")
        pg_api.retract_node("p")
        assert pg_api.show_node("d")["truth_value"] == "OUT"

    def test_assert_leaves_a_derived_node_to_its_justifications(self, pg_api):
        pg_api.add_node("p", "P")
        pg_api.add_node("d", "D", sl="p")
        pg_api.retract_node("p")
        pg_api.assert_node("d")
        assert pg_api.show_node("d")["truth_value"] == "OUT"
        pg_api.propagate()
        assert pg_api.show_node("d")["truth_value"] == "OUT"


class TestSupportTakenWithoutAValueChange:
    """The two edits after which Network settles a node with lost_support:
    the node keeps its value, but may now be held only by a cycle through
    itself. The same cases as TestFoundedSupport in tests/test_network.py."""

    def test_removing_the_ground_justification_takes_the_cycle_out(self, pg_api):
        """ground; a: (ground) or (b); b: (a); remove (ground) from a."""
        pg_api.add_node("ground", "G")
        pg_api.add_node("a", "A", sl="ground")
        pg_api.add_node("b", "B", sl="a")
        pg_api.add_justification("a", sl="b")
        result = pg_api.remove_justification("a", 0)
        assert result["new_truth_value"] == "OUT"
        assert sorted(result["changed"]) == ["a", "b"]
        assert pg_api.show_node("b")["truth_value"] == "OUT"

    def test_premise_given_a_justification_through_itself_goes_out(self, pg_api):
        """p premise; q: (p); give p the justification (q)."""
        pg_api.add_node("p", "P")
        pg_api.add_node("q", "Q", sl="p")
        result = pg_api.add_justification("p", sl="q")
        assert result["new_truth_value"] == "OUT"
        assert pg_api.show_node("q")["truth_value"] == "OUT"


class TestFoundedSupportOverStoredNodes:
    """A cycle through antecedents never holds itself IN, also when its
    nodes are read from the domain only as the propagation asks for them.
    Each sequence runs on PostgreSQL and on the SQLite store, which must
    give the same values after every step."""

    @staticmethod
    def _both(pg_api, tmp_path, steps):
        from reasons import api as sqlite_api

        db_path = tmp_path / "reasons.db"
        if not db_path.exists():
            sqlite_api.init_db(db_path=str(db_path))
        db_path = str(db_path)
        for method, args, kwargs in steps:
            getattr(pg_api, method)(*args, **kwargs)
            getattr(sqlite_api, method)(*args, **kwargs, db_path=db_path)
            ids = [n["id"] for n in pg_api.list_nodes()["nodes"]]
            pg = {n: pg_api.show_node(n)["truth_value"] for n in ids}
            lite = {n: sqlite_api.show_node(n, db_path=db_path)["truth_value"] for n in ids}
            assert pg == lite, f"after {method}{args}: postgresql {pg}, sqlite {lite}"
        return db_path

    def test_cycle_goes_out_with_its_ground(self, pg_api, tmp_path):
        """ground; dec-a: (ground) or (ev-b); ev-b: (dec-a); retract ground."""
        from reasons import api as sqlite_api

        db_path = self._both(pg_api, tmp_path, [
            ("add_node", ("ground", "G"), {}),
            ("add_node", ("dec-a", "A"), {"sl": "ground"}),
            ("add_node", ("ev-b", "B"), {"sl": "dec-a"}),
            ("add_justification", ("dec-a",), {"sl": "ev-b"}),
        ])
        for what_if in (pg_api.what_if_retract("ground"),
                        sqlite_api.what_if_retract("ground", db_path=db_path)):
            assert [c["id"] for c in what_if["retracted"]] == ["dec-a", "ev-b"]
            assert what_if["total_affected"] == 2
        self._both(pg_api, tmp_path, [("retract_node", ("ground",), {})])
        assert pg_api.show_node("dec-a")["truth_value"] == "OUT"
        assert pg_api.show_node("ev-b")["truth_value"] == "OUT"

    def test_assert_of_a_derived_node_on_the_cycle(self, pg_api, tmp_path):
        """With the ground retracted, asserting dec-a ends its retraction
        and leaves it to its justifications, which the cycle alone does
        not satisfy; asserting the ground brings both back."""
        self._both(pg_api, tmp_path, [
            ("add_node", ("ground", "G"), {}),
            ("add_node", ("dec-a", "A"), {"sl": "ground"}),
            ("add_node", ("ev-b", "B"), {"sl": "dec-a"}),
            ("add_justification", ("dec-a",), {"sl": "ev-b"}),
            ("retract_node", ("ground",), {}),
            ("retract_node", ("dec-a",), {}),
            ("assert_node", ("dec-a",), {}),
        ])
        node = pg_api.show_node("dec-a")
        assert (node["truth_value"], node["retracted_at"]) == ("OUT", "")
        assert "_retracted" not in node["metadata"]
        self._both(pg_api, tmp_path, [("assert_node", ("ground",), {})])
        assert pg_api.show_node("ev-b")["truth_value"] == "IN"

    def test_node_resting_on_a_cycle_above_it(self, pg_api, tmp_path):
        """g1, g2; c1: (g2) or (c2); c2: (c1); x: (g1) or (c1). Retracting
        g1 leaves x IN through the cycle, which g2 grounds; retracting g2
        takes the cycle and x OUT."""
        self._both(pg_api, tmp_path, [
            ("add_node", ("g1", "G1"), {}),
            ("add_node", ("g2", "G2"), {}),
            ("add_node", ("c1", "C1"), {"sl": "g2"}),
            ("add_node", ("c2", "C2"), {"sl": "c1"}),
            ("add_justification", ("c1",), {"sl": "c2"}),
            ("add_node", ("x", "X"), {"sl": "g1"}),
            ("add_justification", ("x",), {"sl": "c1"}),
            ("retract_node", ("g1",), {}),
            ("retract_node", ("g2",), {}),
            ("assert_node", ("g2",), {}),
        ])
        assert pg_api.show_node("x")["truth_value"] == "IN"

    def test_founded_check_reads_the_ancestry_not_the_domain(self, pg_api):
        """The check of dec-a reads the nodes dec-a rests on through
        antecedents, not the unrelated nodes of the domain."""
        pg_api.add_node("ground", "G")
        pg_api.add_node("dec-a", "A", sl="ground")
        pg_api.add_node("ev-b", "B", sl="dec-a")
        pg_api.add_justification("dec-a", sl="ev-b")
        for i in range(20):
            pg_api.add_node(f"other-{i}", "O")
        with pg_api._locked() as cur:
            net = pg_api._network(cur, lock=False)
            assert sorted(net.retract("ground")) == ["dec-a", "ev-b", "ground"]
            reach = net._cycle_reach_ids
            assert set(reach._known) == {"dec-a", "ev-b", "ground"}
            assert reach._members == {"dec-a", "ev-b"}
            assert not net.nodes.complete
            assert set(net.nodes.loaded) == {"dec-a", "ev-b", "ground"}
        pg_api.conn.rollback()


class TestNewNodeLabelsWhatNamedIt:
    """A node created by import, challenge, summarize or ensure_namespace is
    labelled as Network._insert_node labels it: from OUT where it names
    itself, and the nodes that named its id before it existed are labelled
    again. Each case runs on PostgreSQL and on the SQLite store."""

    @staticmethod
    def _both(pg_api, tmp_path, nodes, operation):
        """Import nodes into both stores, run operation(store, db_path) on
        each (db_path None for PostgreSQL) and return both results and the
        values each store holds."""
        from reasons import api as sqlite_api

        db_path = str(tmp_path / "reasons.db")
        sqlite_api.init_db(db_path=db_path)
        export = tmp_path / "export.json"
        export.write_text(json.dumps({"nodes": nodes, "nogoods": []}))
        sqlite_api.import_json(str(export), db_path=db_path)
        pg_api.import_json({"nodes": nodes, "nogoods": []})
        results = (operation(pg_api, None), operation(sqlite_api, db_path))
        ids = [n["id"] for n in pg_api.list_nodes()["nodes"]]
        pg = {n: pg_api.show_node(n)["truth_value"] for n in ids}
        lite = {n: sqlite_api.show_node(n, db_path=db_path)["truth_value"] for n in ids}
        assert pg == lite
        return results, pg

    @staticmethod
    def _derived(*antecedents, outlist=(), value="IN"):
        return {"text": "t", "truth_value": value, "justifications": [
            {"type": "SL", "antecedents": list(antecedents), "outlist": list(outlist)}]}

    def test_node_naming_itself_as_antecedent_is_out(self, pg_api, tmp_path):
        """a: (a), exported IN as a version that let it hold itself IN
        would; b: (a)."""
        nodes = {"a": self._derived("a"), "b": self._derived("a")}
        _, values = self._both(pg_api, tmp_path, nodes, lambda store, db: None)
        assert values == {"a": "OUT", "b": "OUT"}

    def test_challenge_labels_a_node_that_named_its_id(self, pg_api, tmp_path):
        """p, t; x: (p unless challenge-t), imported before challenge-t
        exists; challenge t."""
        nodes = {"p": {"text": "P"}, "t": {"text": "T"},
                 "x": self._derived("p", outlist=["challenge-t"])}

        def challenge(store, db_path):
            kwargs = {} if db_path is None else {"db_path": db_path}
            return store.challenge("t", "why", challenge_id="challenge-t", **kwargs)

        results, values = self._both(pg_api, tmp_path, nodes, challenge)
        assert values == {"p": "IN", "t": "OUT", "x": "OUT", "challenge-t": "IN"}
        for result in results:
            assert sorted(result["changed"]) == ["t", "x"]

    def test_ensure_namespace_labels_a_node_that_named_its_id(self, pg_api, tmp_path):
        nodes = {"ag:x": self._derived("ag:active", value="OUT")}

        def ensure(store, db_path):
            kwargs = {} if db_path is None else {"db_path": db_path}
            return store.ensure_namespace("ag", **kwargs)

        _, values = self._both(pg_api, tmp_path, nodes, ensure)
        assert values == {"ag:active": "IN", "ag:x": "IN"}

    def test_summarize_labels_a_node_that_named_its_id(self, pg_api, tmp_path):
        nodes = {"p": {"text": "P"}, "y": self._derived("s", value="OUT")}

        def summarize(store, db_path):
            kwargs = {} if db_path is None else {"db_path": db_path}
            return store.summarize("s", "S", ["p"], **kwargs)

        results, values = self._both(pg_api, tmp_path, nodes, summarize)
        assert values == {"p": "IN", "s": "IN", "y": "IN"}
        assert [r["truth_value"] for r in results] == ["IN", "IN"]


class TestRetractionMarkKeepsItsTime:
    """The retraction mark and the retraction time are set and cleared
    together, as Network._mark_retracted and _clear_retraction do; export
    and import read a retraction from the two."""

    @staticmethod
    def _marks(pg_api):
        """{id: (marked, has a retraction time)} for every node."""
        with pg_api.conn.cursor() as cur:
            cur.execute("SELECT id, metadata ? '_retracted', retracted_at IS NOT NULL "
                        "FROM rms_nodes WHERE domain_id = %s", (pg_api.domain_id,))
            marks = {nid: (marked, timed) for nid, marked, timed in cur.fetchall()}
        pg_api.conn.commit()
        return marks

    @staticmethod
    def _claim(claim_id, is_out=False, antecedents=None):
        raw = [] if antecedents is None else [
            {"type": "SL", "antecedents": antecedents, "outlist": [], "label": None}]
        return {"id": claim_id, "text": claim_id, "is_out": is_out, "source": "",
                "source_hash": "", "date": "", "metadata": {}, "raw_justifications": raw}

    def test_import_beliefs_retracts_a_stale_claim_with_a_time(self, pg_api):
        pg_api.import_beliefs(
            "## Claims\n\n### p [IN] OBSERVATION\nP\n\n"
            "### d [STALE] DERIVED\nD\n- Depends on: p\n")
        assert self._marks(pg_api) == {"p": (False, False), "d": (True, True)}

    def test_import_agent_marks_out_claims_with_a_time(self, pg_api):
        pg_api.import_agent("ag", [
            self._claim("p"),
            self._claim("d", is_out=True, antecedents=["p"]),
            self._claim("q", is_out=True),
        ], [])
        marks = self._marks(pg_api)
        assert marks["ag:d"] == (True, True)
        assert marks["ag:q"] == (True, True)
        assert marks["ag:p"] == (False, False)

    def test_sync_agent_sets_and_clears_the_time_with_the_mark(self, pg_api):
        claims = lambda out: [self._claim("p"),  # noqa: E731
                              self._claim("d", is_out=out, antecedents=["p"])]
        pg_api.sync_agent("ag", claims(False), [])
        assert self._marks(pg_api)["ag:d"] == (False, False)
        pg_api.sync_agent("ag", claims(True), [])
        assert self._marks(pg_api)["ag:d"] == (True, True)
        pg_api.sync_agent("ag", claims(False), [])
        assert self._marks(pg_api)["ag:d"] == (False, False)
        assert pg_api.show_node("ag:d")["truth_value"] == "IN"
        pg_api.sync_agent("ag", [self._claim("p")], [])  # d removed remotely
        assert self._marks(pg_api)["ag:d"] == (True, True)

    def test_import_json_keeps_the_time_with_the_mark(self, pg_api):
        """q, an export of an earlier version: retracted with no time; d,
        OUT by its justification, not retracted, with a time the export
        carries: it is imported without one."""
        pg_api.import_json({"nodes": {
            "p": {"text": "P"},
            "q": {"text": "Q", "truth_value": "OUT", "retracted": True},
            "d": {"text": "D", "truth_value": "OUT", "retracted": False,
                  "retracted_at": "2026-01-02T03:04:05+00:00",
                  "justifications": [{"type": "SL", "antecedents": ["p"], "outlist": ["e"]}]},
            "e": {"text": "E"},
        }, "nogoods": []})
        assert self._marks(pg_api) == {
            "p": (False, False), "q": (True, True), "d": (False, False), "e": (False, False)}


class TestRetractionMarkInsideMetadata:
    """A node added with the retraction mark among its metadata (an export
    written before 2026-04-18) is labelled on PostgreSQL as on SQLite:
    Network._insert_node takes it OUT with the mark and a time, and the
    imports hand it the mark only where the export records a retraction
    (api._metadata_to_add)."""

    T = "2026-01-02T03:04:05+00:00"

    @staticmethod
    def _sqlite(db):
        from reasons import api
        with api._with_network(db) as net:
            return {nid: (n.truth_value, n.metadata.get("_retracted", False),
                          n.retracted_at, sorted(k for k in n.metadata if k.startswith("_")))
                    for nid, n in net.nodes.items()}

    @staticmethod
    def _pg(pg_api):
        with pg_api.conn.cursor() as cur:
            cur.execute("SELECT id, truth_value, metadata, retracted_at FROM rms_nodes "
                        "WHERE domain_id = %s", (pg_api.domain_id,))
            rows = cur.fetchall()
        pg_api.conn.commit()
        return {nid: (tv, meta.get("_retracted", False),
                      ra.isoformat(timespec="seconds") if ra else "",
                      sorted(k for k in meta if k.startswith("_")))
                for nid, tv, meta, ra in rows}

    @classmethod
    def _same(cls, sqlite, pg):
        """Both stores alike; a time set by the call compares as set."""
        def shown(state):
            return {nid: (tv, mark, ra if ra == cls.T else bool(ra), keys)
                    for nid, (tv, mark, ra, keys) in state.items()}
        assert shown(pg) == shown(sqlite)

    @staticmethod
    def _sqlite_db(tmp_path):
        from reasons import api
        db = str(tmp_path / "r.db")
        api.init_db(db_path=db)
        return db

    def test_import_json_adds_the_mark_only_where_the_export_records_it(self, pg_api, tmp_path):
        """a was held IN with the mark; b and c were retracted (c with a
        time); h rests on b. b is added OUT, not added IN and then
        retracted; a keeps its other private key, as on SQLite."""
        from reasons import api
        data = {"nodes": {
            "a": {"text": "A", "truth_value": "IN", "metadata": {"_retracted": True, "_note": 1}},
            "b": {"text": "B", "truth_value": "OUT", "metadata": {"_retracted": True}},
            "c": {"text": "C", "truth_value": "OUT", "metadata": {"_retracted": True},
                  "retracted_at": self.T},
            "h": {"text": "H", "truth_value": "OUT",
                  "justifications": [{"type": "SL", "antecedents": ["b"], "outlist": []}]},
        }, "nogoods": []}
        path = tmp_path / "export.json"
        path.write_text(json.dumps(data))
        db = self._sqlite_db(tmp_path)
        api.import_json(str(path), db_path=db)
        pg_api.import_json(data)
        self._same(self._sqlite(db), self._pg(pg_api))
        assert self._pg(pg_api)["b"][:2] == ("OUT", True)

        def log_of(entries, nid):
            return [(e["action"], e["value"]) for e in entries if e["target"] == nid]
        assert log_of(pg_api.get_log()["entries"], "b") == \
            log_of(api.get_log(db_path=db)["entries"], "b") == [("add", "OUT")]

    @staticmethod
    def _claims():
        def claim(cid, meta=None, ants=None):
            raw = [] if ants is None else [
                {"type": "SL", "antecedents": ants, "outlist": [], "label": None}]
            return {"id": cid, "text": cid.upper(), "is_out": False, "source": "",
                    "source_hash": "", "date": "", "metadata": meta or {},
                    "raw_justifications": raw}
        return [claim("p"), claim("q", {"_retracted": True}), claim("d", ants=["q"])]

    def test_import_agent_adds_a_claim_carrying_the_mark_retracted(self, pg_api, tmp_path):
        from reasons import api
        from reasons.import_agent import _import_claims
        db = self._sqlite_db(tmp_path)
        with api._with_network(db, write=True) as net:
            _import_claims(net, "ag", self._claims(), "", [])
        pg_api.import_agent("ag", self._claims(), [])
        self._same(self._sqlite(db), self._pg(pg_api))
        assert self._pg(pg_api)["ag:d"][0] == "OUT"

    def test_sync_agent_adds_a_claim_carrying_the_mark_retracted(self, pg_api, tmp_path):
        from reasons import api
        from reasons.import_agent import _sync_claims
        db = self._sqlite_db(tmp_path)
        with api._with_network(db, write=True) as net:
            _sync_claims(net, "ag", self._claims(), "", [])
        pg_api.sync_agent("ag", self._claims(), [])
        self._same(self._sqlite(db), self._pg(pg_api))
        assert self._pg(pg_api)["ag:q"][:2] == ("OUT", True)


class TestRetractedNodeUnderJustificationEdits:
    """A retracted node is OUT until a new reason or an assert ends the
    retraction; editing its justifications never leaves it IN and marked."""

    def test_added_justification_ends_the_retraction(self, pg_api):
        pg_api.add_node("p", "P")
        pg_api.add_node("d", "D", sl="p")
        pg_api.retract_node("d")
        result = pg_api.add_justification("d", sl="p")
        assert result["new_truth_value"] == "IN"
        node = pg_api.show_node("d")
        assert "_retracted" not in node["metadata"]
        assert node["retracted_at"] == ""
        pg_api.retract_node("p")
        assert pg_api.show_node("d")["truth_value"] == "OUT"
        pg_api.assert_node("p")
        assert pg_api.show_node("d")["truth_value"] == "IN"

    def test_removed_justification_keeps_the_retraction(self, pg_api):
        pg_api.add_node("p", "P")
        pg_api.add_node("q", "Q")
        pg_api.add_node("d", "D", sl="p")
        pg_api.add_justification("d", sl="q")
        pg_api.retract_node("d")
        result = pg_api.remove_justification("d", 0)
        assert result["new_truth_value"] == "OUT"
        node = pg_api.show_node("d")
        assert node["truth_value"] == "OUT"
        assert node["metadata"].get("_retracted") is True
        pg_api.assert_node("d")
        assert pg_api.show_node("d")["truth_value"] == "IN"

    def test_supersede_keeps_a_retracted_premise_out(self, pg_api):
        pg_api.add_node("old", "Old")
        pg_api.add_node("new", "New")
        pg_api.retract_node("new")
        pg_api.retract_node("old")
        pg_api.supersede("old", "new")
        assert pg_api.show_node("old")["truth_value"] == "OUT"

    def test_convert_to_premise_ends_the_retraction(self, pg_api):
        pg_api.add_node("p", "P")
        pg_api.add_node("d", "D", sl="p")
        pg_api.retract_node("d")
        result = pg_api.convert_to_premise("d")
        assert result["truth_value"] == "IN"
        node = pg_api.show_node("d")
        assert node["truth_value"] == "IN"
        assert "_retracted" not in node["metadata"]

    def test_marked_node_stored_in_is_read_as_not_retracted(self, pg_api):
        """A node stored IN with the retraction mark (left by an earlier
        version) is read as not retracted, as the SQLite store loads it: it
        keeps its value and follows its justifications from then on."""
        pg_api.add_node("p", "P")
        pg_api.add_node("d", "D", sl="p")
        pg_api.add_node("e", "E", sl="d")
        with pg_api.conn.cursor() as cur:
            cur.execute(
                "UPDATE rms_nodes SET metadata = metadata || '{\"_retracted\": true}', "
                "retracted_at = now() WHERE id = 'd' AND domain_id = %s",
                (pg_api.domain_id,),
            )
        pg_api.conn.commit()
        assert pg_api.propagate()["changed"] == []
        node = pg_api.show_node("d")
        assert node["truth_value"] == "IN"
        assert "_retracted" not in node["metadata"]
        pg_api.retract_node("p")
        assert pg_api.show_node("d")["truth_value"] == "OUT"
        assert pg_api.show_node("e")["truth_value"] == "OUT"


class TestAssertDerivedNode:
    """assert ends a retraction; a derived node then follows its
    justifications instead of being forced IN."""

    def test_assert_derived_node_with_failing_justification_stays_out(self, pg_api):
        pg_api.add_node("p", "P")
        pg_api.add_node("d", "D", sl="p")
        pg_api.retract_node("p")
        result = pg_api.assert_node("d")
        assert result["changed"] == []
        assert result["truth_value"] == "OUT"
        assert pg_api.show_node("d")["truth_value"] == "OUT"
        assert pg_api.propagate()["changed"] == []
        pg_api.assert_node("p")
        assert pg_api.show_node("d")["truth_value"] == "IN"

    def test_assert_retracted_derived_node_clears_the_retraction(self, pg_api):
        pg_api.add_node("p", "P")
        pg_api.add_node("d", "D", sl="p")
        pg_api.retract_node("p")
        pg_api.retract_node("d")
        pg_api.assert_node("d")
        node = pg_api.show_node("d")
        assert "_retracted" not in node["metadata"]
        assert node["retracted_at"] == ""
        assert node["truth_value"] == "OUT"
        pg_api.assert_node("p")
        assert pg_api.show_node("d")["truth_value"] == "IN"

    def test_what_if_assert_simulates_the_same_assert(self, pg_api):
        """d: p, e: d. Retract p: asserting d leaves it OUT, so the
        simulation restores nothing."""
        pg_api.add_node("p", "P")
        pg_api.add_node("d", "D", sl="p")
        pg_api.add_node("e", "E", sl="d")
        pg_api.retract_node("p")
        result = pg_api.what_if_assert("d")
        assert result["restored"] == []
        assert result["total_affected"] == 0


class TestRefusals:
    """The refusals of the in-memory network's commands."""

    def test_add_node_refuses_its_own_outlist(self, pg_api):
        pg_api.add_node("p", "P")
        with pytest.raises(ValueError, match="own justification"):
            pg_api.add_node("a", "A", sl="p", unless="a")

    def test_add_justification_refuses_its_own_outlist(self, pg_api):
        pg_api.add_node("p", "P")
        pg_api.add_node("a", "A", sl="p")
        with pytest.raises(ValueError, match="own justification"):
            pg_api.add_justification("a", sl="p", unless="a")
        pg_api.conn.rollback()
        assert len(pg_api.show_node("a")["justifications"]) == 1

    def test_supersede_refuses_a_node_superseding_itself(self, pg_api):
        pg_api.add_node("a", "A")
        with pytest.raises(ValueError, match="itself"):
            pg_api.supersede("a", "a")


class TestCyclesThroughAnOutlist:
    """A cycle through an outlist keeps a consistent labelling where one
    exists; one with none is left OUT, marked and reported."""

    def _cycle(self, pg_api, b_unless_a):
        """p; a: (p unless b); b: (p unless a) or b: (a)."""
        pg_api.add_node("p", "P")
        pg_api.add_node("a", "A", sl="p")
        if b_unless_a:
            pg_api.add_node("b", "B", sl="p", unless="a")
        else:
            pg_api.add_node("b", "B", sl="a")
        pg_api.add_justification("a", sl="p", unless="b")
        return pg_api.remove_justification("a", 0)

    def test_even_cycle_keeps_a_consistent_labelling(self, pg_api):
        result = self._cycle(pg_api, b_unless_a=True)
        assert "unsettled" not in result
        values = lambda: (pg_api.show_node("a")["truth_value"],  # noqa: E731
                          pg_api.show_node("b")["truth_value"])
        assert values() == ("IN", "OUT")
        pg_api.retract_node("a")
        assert values() == ("OUT", "IN")
        result = pg_api.assert_node("a")
        assert values() == ("OUT", "IN")
        assert "unsettled" not in result

    def test_odd_cycle_is_left_out_and_reported(self, pg_api):
        result = self._cycle(pg_api, b_unless_a=False)
        assert result["unsettled"] == [["a", "b"]]
        for nid in ("a", "b"):
            node = pg_api.show_node(nid)
            assert node["truth_value"] == "OUT"
            assert node["metadata"].get("_unsettled") is True
        assert any(e["action"] == "warn" and "no consistent founded value for a, b" in e["value"]
                   for e in pg_api.get_log()["entries"])
        result = pg_api.convert_to_premise("b")
        assert "unsettled" not in result
        assert pg_api.show_node("a")["truth_value"] == "OUT"
        assert pg_api.show_node("b")["truth_value"] == "IN"
        assert "_unsettled" not in pg_api.show_node("a")["metadata"]

    def test_challenge_defend_cycle_reaches_its_one_labelling(self, pg_api):
        pg_api.add_node("n0", "t")
        pg_api.challenge("n0", "why", challenge_id="c1")
        pg_api.add_node("n2", "t")
        pg_api.defend("n0", "c1", "because", defense_id="d7")
        result = pg_api.add_justification("d7", sl="n2,n0,c1")
        values = {n: pg_api.show_node(n)["truth_value"] for n in ("n0", "c1", "d7")}
        assert values == {"n0": "OUT", "c1": "IN", "d7": "OUT"}
        assert "unsettled" not in result
        assert pg_api.propagate()["changed"] == []


class TestImportJsonRoundTrip:
    """Export and import into another domain keep retractions and a
    consistent and founded labelling of a cycle, as the SQLite import does."""

    @pytest.fixture
    def round_trip(self, pg_api):
        import uuid

        from reasons.pg import PgApi

        domains = []

        def run():
            data = pg_api.export_network()
            back = PgApi(pg_api.conn, str(uuid.uuid4()))
            domains.append(back.domain_id)
            back.init_db()
            result = back.import_json(data)
            nodes = {n["id"]: n for n in back.list_nodes()["nodes"]}
            return result, {n: back.show_node(n) for n in nodes}

        yield run
        pg_api.conn.rollback()
        with pg_api.conn.cursor() as cur:
            for domain_id in domains:
                for table in ("rms_propagation_log", "rms_justifications",
                              "rms_nogoods", "rms_network_meta", "rms_nodes"):
                    cur.execute(f"DELETE FROM {table} WHERE domain_id = %s", (domain_id,))
        pg_api.conn.commit()

    def test_retracted_node_on_a_cycle_stays_retracted(self, pg_api, round_trip):
        """b: (p) or (a); a: (b); retract a."""
        pg_api.add_node("p", "P")
        pg_api.add_node("b", "B", sl="p")
        pg_api.add_node("a", "A", sl="b")
        pg_api.add_justification("b", sl="a")
        pg_api.retract_node("a")
        _, back = round_trip()
        assert back["a"]["truth_value"] == "OUT"
        assert back["a"]["metadata"].get("_retracted") is True
        assert back["b"]["truth_value"] == "IN"

    def test_retracted_node_whose_justifications_fail_stays_retracted(self, pg_api, round_trip):
        """d: (p unless q); retract d. Import adds d OUT by its
        justification; it must still be retracted, or retracting q would
        bring it IN."""
        pg_api.add_node("p", "P")
        pg_api.add_node("q", "Q")
        pg_api.add_node("d", "D", sl="p", unless="q")
        pg_api.retract_node("d")
        _, back = round_trip()
        assert back["d"]["metadata"].get("_retracted") is True
        assert back["d"]["truth_value"] == "OUT"

    def test_agent_claim_out_with_a_justification_stays_retracted(self, pg_api, round_trip):
        """sync-agent marks a claim the agent holds OUT, with a
        justification that holds here, retracted; the mark and its time
        come back from the export."""
        def claim(claim_id, is_out, antecedents):
            raw = [{"type": "SL", "antecedents": antecedents, "outlist": [], "label": None}]
            return {"id": claim_id, "text": claim_id.upper(), "is_out": is_out, "source": "",
                    "source_hash": "", "date": "", "metadata": {},
                    "raw_justifications": raw if antecedents else []}

        pg_api.sync_agent("ag", [claim("c1", False, []), claim("c6", True, ["c1"])], [])
        here = pg_api.show_node("ag:c6")
        assert here["truth_value"] == "OUT"
        assert here["metadata"].get("_retracted") is True
        assert here["retracted_at"]
        _, back = round_trip()
        assert back["ag:c6"]["truth_value"] == "OUT"
        assert back["ag:c6"]["metadata"].get("_retracted") is True
        assert back["ag:c6"]["retracted_at"]

    def test_cycle_that_lost_its_ground_is_out_and_stays_out(self, pg_api, round_trip):
        """a: (p) or (b); b: (a); p retracted: nothing outside the cycle
        holds a or b, and a cycle does not hold itself IN, so both are OUT,
        in the store and after the round trip."""
        pg_api.add_node("p", "P")
        pg_api.add_node("a", "A", sl="p")
        pg_api.add_node("b", "B", sl="a")
        pg_api.add_justification("a", sl="b")
        pg_api.retract_node("p")
        assert [pg_api.show_node(n)["truth_value"] for n in ("a", "b")] == ["OUT", "OUT"]
        _, back = round_trip()
        assert {n: x["truth_value"] for n, x in back.items()} == {"p": "OUT", "a": "OUT", "b": "OUT"}
        assert "_retracted" not in back["a"]["metadata"]

    def test_cycle_held_in_by_itself_in_an_older_store_is_repaired(self, pg_api, round_trip):
        """The same network as written by a version that let a and b hold
        each other IN: the export records them IN, and import labels them
        from the definition, OUT."""
        pg_api.add_node("p", "P")
        pg_api.add_node("a", "A", sl="p")
        pg_api.add_node("b", "B", sl="a")
        pg_api.add_justification("a", sl="b")
        pg_api.retract_node("p")
        with pg_api.conn.cursor() as cur:
            cur.execute("UPDATE rms_nodes SET truth_value = 'IN' "
                        "WHERE domain_id = %s AND id IN ('a', 'b')", (pg_api.domain_id,))
        pg_api.conn.commit()
        _, back = round_trip()
        assert {n: x["truth_value"] for n, x in back.items()} == {"p": "OUT", "a": "OUT", "b": "OUT"}

    def test_even_cycle_through_outlists_keeps_its_choice(self, pg_api, round_trip):
        """x: (p unless y); y: (p unless x); the export holds x IN, y OUT."""
        pg_api.add_node("p", "P")
        pg_api.add_node("x", "X", sl="p")
        pg_api.add_node("y", "Y", sl="p", unless="x")
        pg_api.add_justification("x", sl="p", unless="y")
        pg_api.remove_justification("x", 0)
        _, back = round_trip()
        assert {n: x["truth_value"] for n, x in back.items()} == {"p": "IN", "x": "IN", "y": "OUT"}
        assert not any(x["metadata"].get("_retracted") for x in back.values())

    def test_store_with_a_node_in_its_own_outlist_round_trips(self, pg_api, round_trip):
        """A store may hold a node in its own outlist (written by an older
        version, which accepted it). Its export must import, not raise."""
        pg_api.add_node("p", "P")
        pg_api.add_node("a", "A")
        with pg_api.conn.cursor() as cur:
            cur.execute(
                "INSERT INTO rms_justifications (node_id, domain_id, type, antecedents, outlist, label) "
                "VALUES ('a', %s, 'SL', '[\"p\"]', '[\"a\"]', '')", (pg_api.domain_id,))
        pg_api.conn.commit()
        result, back = round_trip()
        assert result["nodes_imported"] == 2
        assert back["a"]["justifications"]


class TestSetMetadata:

    def test_set_metadata_keeps_the_other_keys(self, pg_api):
        pg_api.add_node("a", "A", access_tags=["billing"])
        assert pg_api.set_metadata("a", "owner", "ops") == {"node_id": "a", "key": "owner"}
        metadata = pg_api.show_node("a")["metadata"]
        assert metadata["owner"] == "ops"
        assert metadata["access_tags"] == ["billing"]

    def test_set_metadata_not_found(self, pg_api):
        with pytest.raises(KeyError):
            pg_api.set_metadata("ghost", "owner", "ops")


class TestConcurrentWriters:
    """A second connection to the same domain acts while an operation has
    read the nodes it propagates through and not yet written them."""

    # Both connections give up a lock wait after this long, so a test that
    # fails on a lock fails with LockNotAvailable instead of hanging.
    LOCK_TIMEOUT = "5s"

    @classmethod
    def _during_write(cls, pg_api, action):
        """Run action on another connection while pg_api's next operation
        is about to write back what it propagated. Waits until action has
        finished or is blocked on a lock, then lets the operation write.
        Returns the patched write and a dict that receives the thread
        ("thread", to be joined after the operation) and the exception
        action raised ("error")."""
        import os
        import threading
        import time

        import psycopg

        import reasons.pg as pg

        original = pg._StoredNodes.write
        state = {}

        def act(other):
            try:
                action(other)
            except Exception as exc:  # the test asserts that there is none
                state["error"] = exc
            finally:
                other.close()

        def write(store):
            if "thread" not in state and store.cur.connection is pg_api.conn:
                other = pg.PgApi(os.environ["DATABASE_URL"], pg_api.domain_id)
                other.conn.execute(f"SET lock_timeout = '{cls.LOCK_TIMEOUT}'")
                other.conn.commit()
                pid = other.conn.info.backend_pid
                thread = threading.Thread(target=act, args=(other,))
                state["thread"] = thread
                thread.start()
                with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as watch:
                    for _ in range(500):
                        thread.join(0.01)
                        if not thread.is_alive():
                            break
                        waiting = watch.execute(
                            "SELECT 1 FROM pg_stat_activity WHERE pid = %s "
                            "AND wait_event_type = 'Lock'", (pid,)).fetchone()
                        if waiting:
                            time.sleep(0.05)
                            break
            return original(store)

        return write, state

    def _run(self, pg_api, monkeypatch, action, operation):
        import reasons.pg as pg

        pg_api.conn.execute(f"SET lock_timeout = '{self.LOCK_TIMEOUT}'")
        pg_api.conn.commit()
        write, state = self._during_write(pg_api, action)
        monkeypatch.setattr(pg._StoredNodes, "write", write)
        try:
            operation()
        finally:
            monkeypatch.undo()
            if "thread" in state:
                state["thread"].join(10)
        assert "thread" in state, "the operation wrote nothing back"
        assert not state["thread"].is_alive()
        assert "error" not in state, f"the other connection failed: {state['error']!r}"

    def test_metadata_set_meanwhile_on_a_propagated_node_is_kept(self, pg_api, monkeypatch):
        pg_api.add_node("a", "A")
        pg_api.add_node("b", "B", sl="a")
        self._run(pg_api, monkeypatch,
                  lambda other: other.set_metadata("b", "note", "kept"),
                  lambda: pg_api.retract_node("a"))
        node = pg_api.show_node("b")
        assert node["truth_value"] == "OUT"
        assert node["metadata"].get("note") == "kept"

    def test_two_retracts_leave_the_definition(self, pg_api, monkeypatch):
        """c: (a) or (b). One connection retracts a, the other b."""
        pg_api.add_node("a", "A")
        pg_api.add_node("b", "B")
        pg_api.add_node("c", "C", sl="a")
        pg_api.add_justification("c", sl="b")
        self._run(pg_api, monkeypatch,
                  lambda other: other.retract_node("b"),
                  lambda: pg_api.retract_node("a"))
        values = {n: pg_api.show_node(n)["truth_value"] for n in ("a", "b", "c")}
        assert values == {"a": "OUT", "b": "OUT", "c": "OUT"}

    def test_sync_agent_meanwhile_takes_the_lock_before_it_writes(self, pg_api, monkeypatch):
        """One connection retracts ag:active, which takes ag:c1 OUT; the
        other syncs the agent with a new text for c1 and a new c2. If the
        sync writes c1's row before it waits for the domain's lock, the
        retract then waits for that row while the sync waits for the
        lock, and PostgreSQL aborts one of them as a deadlock."""
        def claim(claim_id, text):
            return {"id": claim_id, "text": text, "is_out": False, "source": "",
                    "source_hash": "", "date": "", "metadata": {},
                    "raw_justifications": []}

        pg_api.sync_agent("ag", [claim("c1", "one")], [])
        self._run(pg_api, monkeypatch,
                  lambda other: other.sync_agent(
                      "ag", [claim("c1", "one changed"), claim("c2", "two")], []),
                  lambda: pg_api.retract_node("ag:active"))
        nodes = {n: pg_api.show_node(n) for n in ("ag:active", "ag:c1", "ag:c2")}
        assert nodes["ag:c1"]["text"] == "one changed"
        assert {n: x["truth_value"] for n, x in nodes.items()} == {
            "ag:active": "OUT", "ag:c1": "OUT", "ag:c2": "OUT"}


class TestRefusalReleasesTheLock:
    """A method that refuses after it has taken the domain's lock rolls its
    transaction back. A PgApi used directly (not through api._pg_dispatch,
    whose context manager rolls back and closes) must not keep the lock."""

    def test_refused_justification_lets_another_connection_write(self, pg_api):
        import os

        from reasons.pg import PgApi

        pg_api.add_node("a", "A")
        pg_api.add_node("b", "B", sl="a")
        with pytest.raises(ValueError):
            pg_api.add_justification("b", sl="a", unless="b")
        other = PgApi(os.environ["DATABASE_URL"], pg_api.domain_id)
        try:
            other.conn.execute("SET lock_timeout = '2s'")
            other.conn.commit()
            other.retract_node("a")
        finally:
            other.conn.rollback()
            other.close()
        assert pg_api.show_node("b")["truth_value"] == "OUT"

    @pytest.mark.parametrize("call, error", [
        (lambda api: api.add_node("a", "A again"), ValueError),
        (lambda api: api.add_justification("b", sl="a", unless="b"), ValueError),
        (lambda api: api.retract_node("ghost"), KeyError),
        (lambda api: api.assert_node("ghost"), KeyError),
        (lambda api: api.challenge("ghost", "why"), KeyError),
        (lambda api: api.defend("a", "ghost", "because"), KeyError),
        (lambda api: api.remove_justification("a", 0), ValueError),
        (lambda api: api.set_metadata("ghost", "note", "x"), KeyError),
        (lambda api: api.convert_to_premise("ghost"), KeyError),
        (lambda api: api.supersede("a", "a"), ValueError),
        (lambda api: api.summarize("s", "S", ["ghost"]), KeyError),
        (lambda api: api.add_nogood(["a", "ghost"]), KeyError),
    ], ids=["add_node", "add_justification", "retract_node", "assert_node",
            "challenge", "defend", "remove_justification", "set_metadata",
            "convert_to_premise", "supersede", "summarize", "add_nogood"])
    def test_refusal_ends_the_transaction(self, pg_api, call, error):
        import os

        import psycopg

        pg_api.add_node("a", "A")
        pg_api.add_node("b", "B", sl="a")
        with pytest.raises(error):
            call(pg_api)
        status = pg_api.conn.info.transaction_status
        with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as other:
            free = other.execute(
                "SELECT pg_try_advisory_xact_lock(hashtextextended(%s, 0))",
                (pg_api.domain_id,)).fetchone()[0]
        assert (status.name, free) == ("IDLE", True)


class TestSchema:

    def test_unsettled_marks_have_a_partial_index(self, pg_api):
        """Operations look up the nodes marked unsettled; without an index
        that is a scan of the whole domain. init_db creates it, also in a
        database made before it existed."""
        with pg_api.conn.cursor() as cur:
            cur.execute("DROP INDEX IF EXISTS idx_rms_nodes_unsettled")
        pg_api.conn.commit()
        pg_api.init_db()
        with pg_api.conn.cursor() as cur:
            cur.execute(
                "SELECT indexdef FROM pg_indexes WHERE tablename = 'rms_nodes' "
                "AND indexname = 'idx_rms_nodes_unsettled'")
            row = cur.fetchone()
        pg_api.conn.rollback()
        assert row is not None
        assert "_unsettled" in row[0]


class TestWriteBack:

    def test_propagation_leaves_fields_it_did_not_change(self, pg_api):
        """retract a changes b's value only; b's updated_at keeps its
        stored precision."""
        pg_api.add_node("a", "A")
        pg_api.add_node("b", "B", sl="a")
        with pg_api.conn.cursor() as cur:
            cur.execute(
                "UPDATE rms_nodes SET updated_at = '2024-05-05T10:11:12.345678+00:00' "
                "WHERE id = 'b' AND domain_id = %s", (pg_api.domain_id,))
            pg_api.conn.commit()
            pg_api.retract_node("a")
            cur.execute("SELECT truth_value, updated_at FROM rms_nodes "
                        "WHERE id = 'b' AND domain_id = %s", (pg_api.domain_id,))
            value, updated_at = cur.fetchone()
        pg_api.conn.rollback()
        assert value == "OUT"
        assert updated_at.microsecond == 345678


class TestNogoodCulprit:

    def test_tied_culprits_are_taken_in_id_order(self, pg_api):
        """Six premises equally entrenched, each holding one node of the
        nogood: the in-memory network retracts the first by id."""
        for i in (4, 2, 6, 1, 5, 3):
            pg_api.add_node(f"p{i}", "P")
            pg_api.add_node(f"x{i}", "X", sl=f"p{i}")
        result = pg_api.add_nogood([f"x{i}" for i in range(1, 7)])
        assert result["backtracked_to"] == "p1"


class TestImportJsonLeavesNodesItSkips:
    """As the SQLite import: a node the domain already holds is skipped,
    and its value, retraction and times stay as they are, whatever the
    export holds for the same id."""

    T = "2030-01-02T03:04:05+00:00"
    FIELDS = ("truth_value", "updated_at", "reviewed_at", "verified_at", "retracted_at")

    def test_skipped_nodes_keep_value_and_times(self, pg_api):
        pg_api.add_node("a", "A")
        pg_api.add_node("b", "B")
        pg_api.retract_node("b")
        before = {n: {f: pg_api.show_node(n)[f] for f in self.FIELDS} for n in "ab"}
        data = {"nodes": {
            "a": {"text": "A", "truth_value": "OUT", "retracted": True,
                  "updated_at": self.T, "reviewed_at": self.T,
                  "verified_at": self.T, "retracted_at": self.T},
            "b": {"text": "B", "truth_value": "IN", "updated_at": self.T,
                  "reviewed_at": self.T, "verified_at": self.T},
            "c": {"text": "C", "truth_value": "IN", "updated_at": self.T,
                  "reviewed_at": self.T, "verified_at": self.T},
        }, "nogoods": []}

        result = pg_api.import_json(data)

        assert result["nodes_imported"] == 1
        after = {n: {f: pg_api.show_node(n)[f] for f in self.FIELDS} for n in "ab"}
        assert after == before
        c = pg_api.show_node("c")
        assert c["reviewed_at"] != "" and c["verified_at"] != ""


class TestImportLeavesTheLabelsOfNodesItSkips:
    """As the SQLite import (tests/test_import_json.py): a node the domain
    already holds is skipped and keeps its value and its retraction,
    whatever the export records for it; both stores end alike."""

    @staticmethod
    def _even_cycle(db, first, second):
        """x; a: (x unless b); b: (x unless a). The node added first is IN."""
        from reasons import api
        api.add_node("x", "X", db_path=db)
        api.add_node(first, first, sl="x", unless=second, db_path=db)
        api.add_node(second, second, sl="x", unless=first, db_path=db)

    @staticmethod
    def _sqlite(db):
        from reasons import api
        with api._with_network(db) as net:
            return {nid: (n.truth_value, bool(n.metadata.get("_retracted")), n.retracted_at)
                    for nid, n in net.nodes.items()}

    @staticmethod
    def _pg(pg_api):
        with pg_api.conn.cursor() as cur:
            cur.execute("SELECT id, truth_value, metadata, retracted_at FROM rms_nodes "
                        "WHERE domain_id = %s", (pg_api.domain_id,))
            rows = cur.fetchall()
        pg_api.conn.commit()
        return {nid: (tv, bool(meta.get("_retracted")),
                      ra.isoformat(timespec="seconds") if ra else "")
                for nid, tv, meta, ra in rows}

    def _import_into_both(self, pg_api, tmp_path, src, dst):
        """Import the export of the SQLite store src into the SQLite store
        dst and into a domain that holds what dst holds (the PostgreSQL
        store refuses an outlist naming a node not yet added, so the domain
        takes dst by an import into it while empty); return both stores
        before and after."""
        from reasons import api
        pg_api.import_json(api.export_network(db_path=dst))
        before = (self._sqlite(dst), self._pg(pg_api))
        assert before[1] == before[0]
        data = api.export_network(db_path=src)
        json_file = tmp_path / "export.json"
        json_file.write_text(json.dumps(data))
        results = (api.import_json(str(json_file), db_path=dst), pg_api.import_json(data))
        after = (self._sqlite(dst), self._pg(pg_api))
        assert results[0]["nodes_imported"] == results[1]["nodes_imported"]
        return before, after, results[1]["nodes_imported"]

    def test_even_cycle_the_store_holds_keeps_its_choice(self, pg_api, tmp_path):
        """The store holds a IN and b OUT; the export holds the other
        choice, b IN and a OUT, and a node c the store lacks."""
        from reasons import api
        src = str(tmp_path / "src.db")
        dst = str(tmp_path / "dst.db")
        self._even_cycle(src, "b", "a")
        api.add_node("c", "C", sl="x", db_path=src)
        self._even_cycle(dst, "a", "b")

        before, after, imported = self._import_into_both(pg_api, tmp_path, src, dst)

        assert imported == 1
        for b, a in zip(before, after):
            assert (b["a"][0], b["b"][0]) == ("IN", "OUT")
            assert {n: a[n] for n in b} == b
            assert a["c"][0] == "IN"

    def test_retraction_is_neither_taken_nor_dropped_on_a_skipped_node(self, pg_api, tmp_path):
        """The export records a retracted (so b IN) and p IN; the store holds
        a IN and not retracted (so b OUT), and p retracted."""
        from reasons import api
        src = str(tmp_path / "src.db")
        dst = str(tmp_path / "dst.db")
        for db in (src, dst):
            self._even_cycle(db, "a", "b")
            api.add_node("p", "P", db_path=db)
        api.retract_node("a", db_path=src)
        api.retract_node("p", db_path=dst)

        before, after, imported = self._import_into_both(pg_api, tmp_path, src, dst)

        assert imported == 0
        for b, a in zip(before, after):
            assert b["a"][:2] == ("IN", False) and b["p"][:2] == ("OUT", True)
            assert a == b
