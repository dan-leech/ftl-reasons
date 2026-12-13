"""Tests for the dependency network and propagation algorithm."""

import pytest

from reasons import Justification
from reasons.network import Network


class TestAddNode:
    """Adding nodes to the network."""

    def test_add_premise(self):
        net = Network()
        node = net.add_node("a", "Premise A")
        assert node.truth_value == "IN"
        assert node.justifications == []

    def test_add_derived_node(self):
        net = Network()
        net.add_node("a", "Premise A")
        node = net.add_node(
            "b", "Derived B",
            justifications=[Justification(type="SL", antecedents=["a"])],
        )
        assert node.truth_value == "IN"

    def test_add_derived_node_antecedent_out(self):
        net = Network()
        net.add_node("a", "Premise A")
        net.retract("a")
        node = net.add_node(
            "b", "Derived B",
            justifications=[Justification(type="SL", antecedents=["a"])],
        )
        assert node.truth_value == "OUT"

    def test_add_duplicate_raises(self):
        net = Network()
        net.add_node("a", "Premise A")
        with pytest.raises(ValueError, match="already exists"):
            net.add_node("a", "Duplicate")

    def test_dependents_registered(self):
        net = Network()
        net.add_node("a", "Premise A")
        net.add_node(
            "b", "Derived B",
            justifications=[Justification(type="SL", antecedents=["a"])],
        )
        assert "b" in net.nodes["a"].dependents


class TestRetraction:
    """Retraction cascades — Doyle's core mechanism."""

    def test_retract_premise(self):
        net = Network()
        net.add_node("a", "Premise A")
        changed = net.retract("a")
        assert net.nodes["a"].truth_value == "OUT"
        assert "a" in changed

    def test_retract_cascades_to_dependent(self):
        """A → B: retract A → B goes OUT."""
        net = Network()
        net.add_node("a", "Premise A")
        net.add_node(
            "b", "Derived B",
            justifications=[Justification(type="SL", antecedents=["a"])],
        )
        changed = net.retract("a")
        assert net.nodes["b"].truth_value == "OUT"
        assert "b" in changed

    def test_retract_cascades_through_chain(self):
        """A → B → C: retract A → both B and C go OUT."""
        net = Network()
        net.add_node("a", "Premise A")
        net.add_node(
            "b", "Derived B",
            justifications=[Justification(type="SL", antecedents=["a"])],
        )
        net.add_node(
            "c", "Derived C",
            justifications=[Justification(type="SL", antecedents=["b"])],
        )
        changed = net.retract("a")
        assert net.nodes["b"].truth_value == "OUT"
        assert net.nodes["c"].truth_value == "OUT"
        assert set(changed) == {"a", "b", "c"}

    def test_retract_already_out_is_noop(self):
        net = Network()
        net.add_node("a", "Premise A")
        net.retract("a")
        changed = net.retract("a")
        assert changed == []

    def test_retract_nonexistent_raises(self):
        net = Network()
        with pytest.raises(KeyError, match="not found"):
            net.retract("missing")

    def test_retract_does_not_cascade_with_alternate_justification(self):
        """B has two justifications: SL(A) and SL(C). Retracting A leaves B IN via C."""
        net = Network()
        net.add_node("a", "Premise A")
        net.add_node("c", "Premise C")
        net.add_node(
            "b", "Derived B",
            justifications=[
                Justification(type="SL", antecedents=["a"]),
                Justification(type="SL", antecedents=["c"]),
            ],
        )
        changed = net.retract("a")
        assert net.nodes["b"].truth_value == "IN"
        assert "b" not in changed


    def test_retract_already_out_pins_retracted(self):
        """Retracting an already-OUT node should still set _retracted.

        If B is OUT because its antecedent A is OUT, explicitly retracting B
        should pin it so it doesn't resurrect when A comes back.
        """
        net = Network()
        net.add_node("a", "Premise A")
        net.add_node(
            "b", "Derived B",
            justifications=[Justification(type="SL", antecedents=["a"])],
        )

        net.retract("a")
        assert net.nodes["b"].truth_value == "OUT"

        # B is already OUT — retract it explicitly to pin it
        result = net.retract("b")
        assert result == []  # no state change
        assert net.nodes["b"].metadata.get("_retracted") is True

        # Restore A — C would come back but B should stay pinned
        net.assert_node("a")
        assert net.nodes["a"].truth_value == "IN"
        assert net.nodes["b"].truth_value == "OUT", "pinned node resurrected"

        # recompute_all should also respect the pin
        net.recompute_all()
        assert net.nodes["b"].truth_value == "OUT", "recompute resurrected pinned node"


class TestRestoration:
    """Restoration — re-asserting a node restores dependents."""

    def test_assert_restores_dependent(self):
        """A → B: retract A → assert A → B is IN again."""
        net = Network()
        net.add_node("a", "Premise A")
        net.add_node(
            "b", "Derived B",
            justifications=[Justification(type="SL", antecedents=["a"])],
        )
        net.retract("a")
        assert net.nodes["b"].truth_value == "OUT"

        changed = net.assert_node("a")
        assert net.nodes["a"].truth_value == "IN"
        assert net.nodes["b"].truth_value == "IN"
        assert set(changed) == {"a", "b"}

    def test_assert_restores_chain(self):
        """A → B → C: retract A → assert A → all restored."""
        net = Network()
        net.add_node("a", "Premise A")
        net.add_node(
            "b", "Derived B",
            justifications=[Justification(type="SL", antecedents=["a"])],
        )
        net.add_node(
            "c", "Derived C",
            justifications=[Justification(type="SL", antecedents=["b"])],
        )
        net.retract("a")
        assert net.nodes["c"].truth_value == "OUT"

        net.assert_node("a")
        assert net.nodes["b"].truth_value == "IN"
        assert net.nodes["c"].truth_value == "IN"

    def test_assert_already_in_is_noop(self):
        net = Network()
        net.add_node("a", "Premise A")
        changed = net.assert_node("a")
        assert changed == []

    def test_assert_nonexistent_raises(self):
        net = Network()
        with pytest.raises(KeyError, match="not found"):
            net.assert_node("missing")


class TestMultipleAntecedents:
    """Nodes depending on multiple antecedents (conjunction)."""

    def test_sl_requires_all_antecedents(self):
        """D depends on SL(A, B, C) — all must be IN."""
        net = Network()
        net.add_node("a", "Premise A")
        net.add_node("b", "Premise B")
        net.add_node("c", "Premise C")
        net.add_node(
            "d", "Derived D",
            justifications=[Justification(type="SL", antecedents=["a", "b", "c"])],
        )
        assert net.nodes["d"].truth_value == "IN"

        net.retract("b")
        assert net.nodes["d"].truth_value == "OUT"

        net.assert_node("b")
        assert net.nodes["d"].truth_value == "IN"


class TestNogood:
    """Contradiction detection and resolution."""

    def test_nogood_retracts_one(self):
        net = Network()
        net.add_node("a", "Premise A")
        net.add_node("d", "Premise D")
        net.add_nogood(["a", "d"])
        # One of them should be OUT
        values = {net.nodes["a"].truth_value, net.nodes["d"].truth_value}
        assert "OUT" in values
        assert len(net.nogoods) == 1

    def test_nogood_recorded(self):
        net = Network()
        net.add_node("a", "Premise A")
        net.add_node("d", "Premise D")
        net.add_nogood(["a", "d"])
        assert net.nogoods[0].nodes == ["a", "d"]
        assert net.nogoods[0].id == "nogood-a-d"

    def test_nogood_inactive_when_one_already_out(self):
        net = Network()
        net.add_node("a", "Premise A")
        net.add_node("d", "Premise D")
        net.retract("d")
        changed = net.add_nogood(["a", "d"])
        assert changed == []  # no retraction needed
        assert net.nodes["a"].truth_value == "IN"

    def test_nogood_nonexistent_raises(self):
        net = Network()
        net.add_node("a", "Premise A")
        with pytest.raises(KeyError, match="not found"):
            net.add_nogood(["a", "missing"])


class TestExplain:
    """Explain traces — why is a node IN or OUT."""

    def test_explain_premise_in(self):
        net = Network()
        net.add_node("a", "Premise A")
        steps = net.explain("a")
        assert len(steps) == 1
        assert steps[0]["reason"] == "premise"
        assert steps[0]["truth_value"] == "IN"

    def test_explain_premise_retracted(self):
        net = Network()
        net.add_node("a", "Premise A")
        net.retract("a")
        steps = net.explain("a")
        assert steps[0]["reason"] == "retracted premise"

    def test_explain_derived_in(self):
        """B depends on A — explain B should trace back to A."""
        net = Network()
        net.add_node("a", "Premise A")
        net.add_node(
            "b", "Derived B",
            justifications=[Justification(type="SL", antecedents=["a"], label="A supports B")],
        )
        steps = net.explain("b")
        assert steps[0]["node"] == "b"
        assert steps[0]["truth_value"] == "IN"
        assert steps[0]["label"] == "A supports B"
        # Should include A in the trace
        assert any(s["node"] == "a" for s in steps)

    def test_explain_chain(self):
        """A → B → C: explain C traces through B to A."""
        net = Network()
        net.add_node("a", "Premise A")
        net.add_node(
            "b", "Derived B",
            justifications=[Justification(type="SL", antecedents=["a"])],
        )
        net.add_node(
            "c", "Derived C",
            justifications=[Justification(type="SL", antecedents=["b"])],
        )
        steps = net.explain("c")
        nodes_in_trace = [s["node"] for s in steps]
        assert "c" in nodes_in_trace
        assert "b" in nodes_in_trace
        assert "a" in nodes_in_trace

    def test_explain_derived_out(self):
        """B depends on A, A retracted — explain B shows failed antecedent."""
        net = Network()
        net.add_node("a", "Premise A")
        net.add_node(
            "b", "Derived B",
            justifications=[Justification(type="SL", antecedents=["a"])],
        )
        net.retract("a")
        steps = net.explain("b")
        assert steps[0]["truth_value"] == "OUT"
        assert "a" in steps[0]["failed_antecedents"]

    def test_explain_nonexistent_raises(self):
        net = Network()
        with pytest.raises(KeyError, match="not found"):
            net.explain("missing")


class TestBeliefSet:
    """get_belief_set returns all IN nodes."""

    def test_belief_set(self):
        net = Network()
        net.add_node("a", "Premise A")
        net.add_node("b", "Premise B")
        net.add_node(
            "c", "Derived C",
            justifications=[Justification(type="SL", antecedents=["a"])],
        )
        assert set(net.get_belief_set()) == {"a", "b", "c"}

        net.retract("a")
        assert set(net.get_belief_set()) == {"b"}


class TestLog:
    """Propagation audit trail."""

    def test_log_records_add(self):
        net = Network()
        net.add_node("a", "Premise A")
        assert any(e["action"] == "add" and e["target"] == "a" for e in net.log)

    def test_log_records_retract_and_propagate(self):
        net = Network()
        net.add_node("a", "Premise A")
        net.add_node(
            "b", "Derived B",
            justifications=[Justification(type="SL", antecedents=["a"])],
        )
        net.retract("a")
        actions = [(e["action"], e["target"]) for e in net.log]
        assert ("retract", "a") in actions
        assert ("propagate", "b") in actions


class TestDiamondDependency:
    """Diamond pattern: A → B, A → C, B+C → D."""

    def test_diamond_retract_and_restore(self):
        net = Network()
        net.add_node("a", "Premise A")
        net.add_node(
            "b", "Derived B",
            justifications=[Justification(type="SL", antecedents=["a"])],
        )
        net.add_node(
            "c", "Derived C",
            justifications=[Justification(type="SL", antecedents=["a"])],
        )
        net.add_node(
            "d", "Derived D",
            justifications=[Justification(type="SL", antecedents=["b", "c"])],
        )
        assert net.nodes["d"].truth_value == "IN"

        net.retract("a")
        assert net.nodes["b"].truth_value == "OUT"
        assert net.nodes["c"].truth_value == "OUT"
        assert net.nodes["d"].truth_value == "OUT"

        net.assert_node("a")
        assert net.nodes["b"].truth_value == "IN"
        assert net.nodes["c"].truth_value == "IN"
        assert net.nodes["d"].truth_value == "IN"

    def test_diamond_with_retracted_intermediate(self):
        """A → B, A → C, B+C → D. Retract B explicitly, then change A.

        B is retracted (sticky) so propagation skips it. D should stay OUT
        because B remains OUT. C should still respond to A's changes.
        """
        net = Network()
        net.add_node("a", "Premise A")
        net.add_node(
            "b", "Derived B",
            justifications=[Justification(type="SL", antecedents=["a"])],
        )
        net.add_node(
            "c", "Derived C",
            justifications=[Justification(type="SL", antecedents=["a"])],
        )
        net.add_node(
            "d", "Derived D",
            justifications=[Justification(type="SL", antecedents=["b", "c"])],
        )

        # Explicitly retract B — sticky
        net.retract("b")
        assert net.nodes["b"].truth_value == "OUT"
        assert net.nodes["d"].truth_value == "OUT"  # B is OUT → D invalid

        # Retract and restore A — C follows, B stays retracted, D stays OUT
        net.retract("a")
        assert net.nodes["c"].truth_value == "OUT"

        net.assert_node("a")
        assert net.nodes["c"].truth_value == "IN"
        assert net.nodes["b"].truth_value == "OUT", "retracted B should not resurrect"
        assert net.nodes["d"].truth_value == "OUT", "D needs B which is retracted"

        # recompute_all should not resurrect B either
        net.recompute_all()
        assert net.nodes["b"].truth_value == "OUT", "recompute resurrected retracted B"
        assert net.nodes["d"].truth_value == "OUT", "recompute resurrected D via B"

        # Explicitly asserting B clears _retracted — D should come back
        net.assert_node("b")
        assert net.nodes["b"].truth_value == "IN"
        assert net.nodes["d"].truth_value == "IN"


class TestDanglingDependents:
    """Propagation handles dangling dependent references gracefully."""

    def test_propagate_skips_dangling_dependent(self):
        net = Network()
        net.add_node("a", "premise A")
        net.nodes["a"].dependents.add("nonexistent")
        net.retract("a")  # triggers _propagate — should not crash

    def test_propagate_logs_dangling_warning(self):
        net = Network()
        net.add_node("a", "premise A")
        net.nodes["a"].dependents.add("ghost")
        net.retract("a")
        warnings = [e for e in net.log if e["action"] == "warn"]
        assert len(warnings) == 1
        assert warnings[0]["target"] == "ghost"
        assert "dangling" in warnings[0]["value"]


class TestPropagationReachesAFixedPoint:
    """A node is evaluated again whenever something it rests on changes,
    also later in the same propagation."""

    def test_node_reevaluated_after_a_longer_path_changes(self):
        """p, q premises; b: p; a: b; x: (a) or (q unless p). Retract p,
        then assert p: x is first reached from p directly (OUT, since p is
        IN and a not yet), and must come back IN once a is restored."""
        net = Network()
        net.add_node("p", "P")
        net.add_node("q", "Q")
        net.add_node("b", "B", justifications=[Justification(type="SL", antecedents=["p"])])
        net.add_node("a", "A", justifications=[Justification(type="SL", antecedents=["b"])])
        net.add_node("x", "X", justifications=[
            Justification(type="SL", antecedents=["a"]),
            Justification(type="SL", antecedents=["q"], outlist=["p"]),
        ])
        net.retract("p")
        assert net.nodes["x"].truth_value == "IN"  # by (q unless p)
        changed = net.assert_node("p")
        assert net.nodes["a"].truth_value == "IN"
        assert net.nodes["x"].truth_value == "IN"
        assert "x" not in changed  # IN before and after the pass

    def test_cycle_of_antecedents_settles(self):
        """A cycle through antecedents only (n4 -> n6 -> n7 -> n4) entered
        from several sides at once: propagation that lets a node change in
        both directions in one pass can circulate a stale IN around such a
        cycle; the pass must end at values the definition agrees with."""
        net = Network()
        sl = lambda ants, outs=(): Justification(type="SL", antecedents=list(ants), outlist=list(outs))
        net.add_node("n0", "t")
        net.add_node("n1", "t", justifications=[sl(["n0"])])
        net.add_node("n2", "t")
        net.add_node("n3", "t")
        net.retract("n3")
        net.add_node("n4", "t", justifications=[sl(["n2"], ["n1", "n0"])])
        net.retract("n0")
        net.add_node("n6", "t", justifications=[sl(["n2", "n1", "n3"]), sl(["n4"])])
        net.add_node("n7", "t", justifications=[sl(["n6", "n2", "n1"]), sl(["n3", "n6", "n0"])])
        net.add_node("n8", "t")
        net.add_justification("n4", sl(["n8", "n2", "n7"]))
        net.assert_node("n0")
        for nid, node in net.nodes.items():
            if node.justifications and not node.metadata.get("_retracted"):
                assert node.truth_value == net._compute_truth(node), nid
        assert not [e for e in net.log if e["action"] == "warn"]

    def test_odd_cycle_through_an_outlist_is_reported_and_left_out(self):
        """a: (p unless b); b: (a). No labelling satisfies the definition:
        the pass stops at once, leaves a and b OUT, marks them unsettled,
        logs one warning and lists them in the result. Giving a a valid
        justification later settles them."""
        net = Network()
        net.add_node("p", "P")
        net.add_node("a", "A", justifications=[Justification(type="SL", antecedents=["p"])])
        net.add_node("b", "B", justifications=[Justification(type="SL", antecedents=["a"])])
        net.add_justification("a", Justification(type="SL", antecedents=["p"], outlist=["b"]))
        log_before = len(net.log)
        result = net.remove_justification("a", 0)
        assert result["unsettled"] == [["a", "b"]]
        assert result["changed"] == ["a", "b"]
        assert (net.nodes["a"].truth_value, net.nodes["b"].truth_value) == ("OUT", "OUT")
        assert net.nodes["a"].metadata.get("_unsettled") is True
        assert len(net.log) - log_before < 6
        warnings = [e for e in net.log if e["action"] == "warn"]
        assert len(warnings) == 1 and "no consistent founded value for a, b" in warnings[0]["value"]
        result = net.add_justification("a", Justification(type="SL", antecedents=["p"]))
        assert "unsettled" not in result
        assert (net.nodes["a"].truth_value, net.nodes["b"].truth_value) == ("IN", "IN")
        assert "_unsettled" not in net.nodes["a"].metadata


class TestRetractedNodeUnderJustificationEdits:
    """A retracted node is OUT until a new reason or an assert ends the
    retraction; editing its justifications never leaves it IN and marked."""

    def test_added_justification_ends_the_retraction(self):
        """d: p. Retract d, add the justification (p) to d, retract p: d
        must follow p (it stayed IN while still marked retracted)."""
        net = Network()
        net.add_node("p", "P")
        net.add_node("d", "D", justifications=[Justification(type="SL", antecedents=["p"])])
        net.retract("d")
        result = net.add_justification("d", Justification(type="SL", antecedents=["p"]))
        assert result["new_truth_value"] == "IN"
        assert "_retracted" not in net.nodes["d"].metadata
        net.retract("p")
        assert net.nodes["d"].truth_value == "OUT"
        net.assert_node("p")
        assert net.nodes["d"].truth_value == "IN"

    def test_removed_justification_keeps_the_retraction(self):
        """d: (p) or (q). Retract d, remove one justification: d stays
        retracted and OUT, and assert brings it back by the other."""
        net = Network()
        net.add_node("p", "P")
        net.add_node("q", "Q")
        net.add_node("d", "D", justifications=[
            Justification(type="SL", antecedents=["p"]),
            Justification(type="SL", antecedents=["q"]),
        ])
        net.retract("d")
        result = net.remove_justification("d", 0)
        assert result["new_truth_value"] == "OUT"
        assert net.nodes["d"].truth_value == "OUT"
        assert net.nodes["d"].metadata.get("_retracted") is True
        net.assert_node("d")
        assert net.nodes["d"].truth_value == "IN"

    def test_supersede_keeps_a_retracted_premise_out(self):
        """A retracted premise superseded by a node that is OUT stays OUT."""
        net = Network()
        net.add_node("old", "Old")
        net.add_node("new", "New")
        net.retract("new")
        net.retract("old")
        net.supersede("old", "new")
        assert net.nodes["old"].truth_value == "OUT"

    def test_propagate_turns_a_retracted_node_out(self):
        """A node stored IN with the retraction mark (left by the defect
        above in older databases) is OUT after recompute_all."""
        net = Network()
        net.add_node("p", "P")
        net.add_node("d", "D", justifications=[Justification(type="SL", antecedents=["p"])])
        net.nodes["d"].metadata["_retracted"] = True
        assert "d" in net.recompute_all()
        assert net.nodes["d"].truth_value == "OUT"

    def test_retracted_node_has_no_stale_supporting_index(self):
        """d: (p) or (q), supported by its newest valid justification
        (index 1). Retract d, remove justification 0: the supporting index
        must not point past the one justification left, or hashing a node
        that rests on d fails."""
        net = Network()
        net.add_node("p", "P")
        net.add_node("q", "Q")
        net.add_node("d", "D", justifications=[
            Justification(type="SL", antecedents=["p"]),
            Justification(type="SL", antecedents=["q"]),
        ])
        net.retract("d")
        net.remove_justification("d", 0)
        assert net.nodes["d"].supporting_justification is None
        net.add_node("e", "E", justifications=[Justification(type="SL", antecedents=["d"])])
        assert net.nodes["e"].truth_value == "OUT"


class TestAssertDerivedNode:
    """assert ends a retraction; a derived node then follows its
    justifications instead of being forced IN."""

    def test_assert_derived_node_with_failing_justification_stays_out(self):
        """d: p. Retract p, assert d: d stays OUT (it was IN until the next
        propagate), and comes IN when p does."""
        net = Network()
        net.add_node("p", "P")
        net.add_node("d", "D", justifications=[Justification(type="SL", antecedents=["p"])])
        net.retract("p")
        assert net.assert_node("d") == []
        assert net.nodes["d"].truth_value == "OUT"
        assert net.recompute_all() == []
        net.assert_node("p")
        assert net.nodes["d"].truth_value == "IN"

    def test_assert_retracted_derived_node_clears_the_retraction(self):
        """d: p. Retract p and d, assert d: d is no longer retracted but
        stays OUT; asserting p brings it IN."""
        net = Network()
        net.add_node("p", "P")
        net.add_node("d", "D", justifications=[Justification(type="SL", antecedents=["p"])])
        net.retract("p")
        net.retract("d")
        net.assert_node("d")
        assert "_retracted" not in net.nodes["d"].metadata
        assert net.nodes["d"].retracted_at == ""
        assert net.nodes["d"].truth_value == "OUT"
        net.assert_node("p")
        assert net.nodes["d"].truth_value == "IN"


class TestOwnOutlist:
    """A node in its own outlist is refused where a user creates one, and
    read back, labelled by the rule for a cycle through an outlist, where a
    store holds one."""

    def test_api_add_refuses_its_own_outlist(self, tmp_path):
        from reasons import api
        db = str(tmp_path / "r.db")
        api.add_node("p", "P", db_path=db)
        with pytest.raises(ValueError, match="own justification"):
            api.add_node("a", "A", sl="p", unless="a", db_path=db)

    def test_add_node_reads_its_own_outlist_back_with_a_warning(self):
        """Imports go through add_node; a: (p unless a) with p IN has no
        consistent value, so a is OUT and reported."""
        net = Network()
        net.add_node("p", "P")
        net.add_node("a", "A", justifications=[
            Justification(type="SL", antecedents=["p"], outlist=["a"]),
        ])
        assert net.nodes["a"].truth_value == "OUT"
        assert net.unsettled == [["a"]]
        assert any("own justification" in e["value"] for e in net.log if e["action"] == "warn")

    def test_own_outlist_with_another_valid_justification_is_in(self):
        net = Network()
        net.add_node("p", "P")
        net.add_node("q", "Q")
        net.add_node("a", "A", justifications=[
            Justification(type="SL", antecedents=["q"]),
            Justification(type="SL", antecedents=["p"], outlist=["a"]),
        ])
        assert net.nodes["a"].truth_value == "IN"
        assert net.unsettled == []

    def test_add_justification_refuses_its_own_outlist(self):
        net = Network()
        net.add_node("p", "P")
        net.add_node("a", "A", justifications=[Justification(type="SL", antecedents=["p"])])
        with pytest.raises(ValueError, match="own justification"):
            net.add_justification("a", Justification(type="SL", antecedents=["p"], outlist=["a"]))
        assert len(net.nodes["a"].justifications) == 1
        assert "a" not in net.nodes["a"].dependents

    def test_even_cycle_through_outlists_keeps_a_consistent_labelling(self):
        """a: (unless b); b: (unless a): two labellings; the present one is
        kept, nothing is reported, and retracting one side moves the other."""
        net = Network()
        net.add_node("a", "A", justifications=[Justification(type="SL", outlist=["b"])])
        net.add_node("b", "B", justifications=[Justification(type="SL", outlist=["a"])])
        assert (net.nodes["a"].truth_value, net.nodes["b"].truth_value) == ("IN", "OUT")
        assert net.unsettled == []
        net.retract("a")
        assert net.nodes["b"].truth_value == "IN"
        net.assert_node("a")
        assert (net.nodes["a"].truth_value, net.nodes["b"].truth_value) == ("OUT", "IN")
        assert net.unsettled == []


class TestReviewedCases:
    """Two cases found by an independent read of the propagation change."""

    def test_challenge_defend_cycle_reaches_its_one_labelling(self):
        """n0 challenged by c1, c1 defended by d7, then d7 given the
        justification (n2, n0, c1). The only consistent labelling is c1 IN,
        d7 OUT, n0 OUT; propagation must reach it, not stop."""
        net = Network()
        net.add_node("n0", "t")
        net.challenge("n0", "why", challenge_id="c1")
        net.add_node("n2", "t")
        net.defend("n0", "c1", "because", defense_id="d7")
        result = net.add_justification("d7", Justification(type="SL", antecedents=["n2", "n0", "c1"]))
        values = {n: net.nodes[n].truth_value for n in ("n0", "c1", "d7")}
        assert values == {"n0": "OUT", "c1": "IN", "d7": "OUT"}
        assert not result.get("unsettled")
        assert not [e for e in net.log if e["action"] == "warn"]
        assert net.recompute_all() == []

    def test_supersede_never_puts_a_node_in_its_own_outlist(self):
        net = Network()
        net.add_node("a", "A")
        net.add_node("b", "B")
        with pytest.raises(ValueError, match="itself"):
            net.supersede("a", "a")
        net.supersede("a", "b")
        net.supersede("b", "a", transitive=True)
        for nid, node in net.nodes.items():
            for j in node.justifications:
                assert nid not in j.outlist, (nid, j.outlist)


class TestReferenceToANodeCreatedLater:
    """A justification may name a node that does not exist yet; when it is
    created, the nodes that name it are evaluated again."""

    def test_outlist_names_a_node_created_later(self):
        net = Network()
        net.add_node("x", "X", justifications=[Justification(type="SL", outlist=["y"])])
        assert net.nodes["x"].truth_value == "IN"
        net.add_node("y", "Y")
        assert net.nodes["x"].truth_value == "OUT"
        assert net.verify_dependents() == []
        net.retract("y")
        assert net.nodes["x"].truth_value == "IN"

    def test_antecedent_names_a_node_created_later(self):
        net = Network()
        net.add_node("x", "X", justifications=[Justification(type="SL", antecedents=["y"])])
        net.add_node("z", "Z", justifications=[Justification(type="SL", antecedents=["x"])])
        assert net.nodes["z"].truth_value == "OUT"
        net.add_node("y", "Y")
        assert (net.nodes["x"].truth_value, net.nodes["z"].truth_value) == ("IN", "IN")

    def test_added_justification_names_a_node_created_later(self):
        net = Network()
        net.add_node("p", "P")
        net.add_node("x", "X", justifications=[Justification(type="SL", antecedents=["p"])])
        net.add_justification("x", Justification(type="SL", antecedents=["y"]))
        net.retract("p")
        assert net.nodes["x"].truth_value == "OUT"
        net.add_node("y", "Y")
        assert net.nodes["x"].truth_value == "IN"


class TestChangeLists:
    """An operation lists each node whose value it changed, once, and no
    node whose value is the same afterwards."""

    def test_transitive_supersede_lists_each_change_once(self):
        net = Network()
        for n in ("a", "b", "c"):
            net.add_node(n, n.upper())
        net.add_node("d", "D", justifications=[Justification(type="SL", antecedents=["a"])])
        net.supersede("a", "b")
        net.retract("b")
        result = net.supersede("b", "c", transitive=True)
        assert sorted(result["changed"]) == ["a", "d"]
        assert len(result["changed"]) == len(set(result["changed"]))

    def test_unchanged_edited_node_is_not_listed(self):
        net = Network()
        net.add_node("p", "P")
        net.add_node("q", "Q")
        net.add_node("a", "A", justifications=[Justification(type="SL", antecedents=["p"])])
        result = net.add_justification("a", Justification(type="SL", antecedents=["q"]))
        assert result["changed"] == []


class TestUnsettledComponentLabelledAgain:
    """A component left without a labelling is labelled again when an edit
    can give it one."""

    def test_node_created_later_can_settle_a_cycle_left_unsettled(self):
        """n4: (n1, n0) or (n5); n5: (unless n4): with n1 OUT no labelling
        (n5 = not n4 = not n5), so both are left unsettled. n1 is then given
        the justification (n10) before n10 exists; creating n10: (n4 unless
        n9, n5) or (n0 unless n13) closes n4 -> n10 -> n1 -> n4, and n4 IN,
        n5 OUT, n10 IN, n1 IN is consistent and founded (n10 through n0,
        n1 through n10, n4 through n1 and n0): it must be found."""
        sl = lambda ants, outs=(): Justification(type="SL", antecedents=list(ants), outlist=list(outs))
        net = Network()
        net.add_node("n0", "t")
        net.add_node("n1", "t")
        net.retract("n1")
        net.add_node("n4", "t", justifications=[sl(["n1", "n0"]), sl(["n5"])])
        net.add_node("n5", "t", justifications=[sl([], ["n4"]), sl(["n6", "n0"]), sl([], ["n4"])])
        assert sorted(n for n, x in net.nodes.items() if x.metadata.get("_unsettled")) == ["n4", "n5"]
        net.assert_node("n1")
        net.add_justification("n1", sl(["n10"]))
        net.add_node("n9", "t", justifications=[sl(["n4", "n5"], ["n0"])])
        net.add_node("n10", "t", justifications=[sl(["n4"], ["n9", "n5"]), sl(["n0"], ["n13"])])
        values = {n: net.nodes[n].truth_value for n in ("n1", "n4", "n5", "n10")}
        assert values == {"n1": "IN", "n4": "IN", "n5": "OUT", "n10": "IN"}
        assert not [n for n, x in net.nodes.items() if x.metadata.get("_unsettled")]


class TestSearchFindsALabellingNearItsBound:
    """p; z: (p) or (y.. unless a); each y: (unless z); w: (z); a: (unless w).
    After retract p the only labelling is z OUT, w OUT, a IN, every y IN.
    The search must find it, not report a component without one."""

    @pytest.mark.parametrize("k", [12, 14, 20])
    def test_component_with_many_nodes_resting_on_one(self, k):
        sl = lambda ants, outs=(): Justification(type="SL", antecedents=list(ants), outlist=list(outs))
        net = Network()
        net.add_node("p", "t")
        net.add_node("z", "t", justifications=[sl(["p"])])
        ys = [f"y{i:02d}" for i in range(k)]
        for y in ys:
            net.add_node(y, "t", justifications=[sl([], ["z"])])
        net.add_node("w", "t", justifications=[sl(["z"])])
        net.add_node("a", "t", justifications=[sl([], ["w"])])
        net.add_justification("z", sl(ys, ["a"]))
        net.retract("p")
        assert net.unsettled == []
        assert (net.nodes["z"].truth_value, net.nodes["w"].truth_value, net.nodes["a"].truth_value) == ("OUT", "OUT", "IN")
        assert all(net.nodes[y].truth_value == "IN" for y in ys)
        assert net.recompute_all() == [] and net.unsettled == []


def _sl(ants, outs=()):
    return Justification(type="SL", antecedents=list(ants), outlist=list(outs))


def _values(net):
    return {n: x.truth_value for n, x in net.nodes.items()}


class TestFoundedSupport:
    """A node is IN only through a chain of valid justifications down to IN
    premises that does not pass through itself: a cycle never holds itself
    IN (Doyle 1979; Elkan 1990, stable models)."""

    def _ground_and_cycle(self):
        """ground; a: (ground) or (b); b: (a)."""
        net = Network()
        net.add_node("ground", "G")
        net.add_node("a", "A", justifications=[_sl(["ground"])])
        net.add_node("b", "B", justifications=[_sl(["a"])])
        net.add_justification("a", _sl(["b"]))
        return net

    def test_cycle_goes_out_with_its_ground(self):
        net = self._ground_and_cycle()
        assert _values(net) == {"ground": "IN", "a": "IN", "b": "IN"}
        changed = net.retract("ground")
        assert sorted(changed) == ["a", "b", "ground"]
        assert _values(net) == {"ground": "OUT", "a": "OUT", "b": "OUT"}

    def test_same_network_built_without_the_ground_is_out(self):
        net = Network()
        net.add_node("a", "A", justifications=[_sl(["b"])])
        net.add_node("b", "B", justifications=[_sl(["a"])])
        assert _values(net) == {"a": "OUT", "b": "OUT"}

    def test_cycle_comes_back_with_its_ground(self):
        net = self._ground_and_cycle()
        net.retract("ground")
        changed = net.assert_node("ground")
        assert sorted(changed) == ["a", "b", "ground"]
        assert _values(net) == {"ground": "IN", "a": "IN", "b": "IN"}

    def test_three_node_cycle_through_antecedents(self):
        """g; x: (g) or (z); y: (x); z: (y)."""
        net = Network()
        net.add_node("g", "G")
        net.add_node("x", "X", justifications=[_sl(["g"])])
        net.add_node("y", "Y", justifications=[_sl(["x"])])
        net.add_node("z", "Z", justifications=[_sl(["y"])])
        net.add_justification("x", _sl(["z"]))
        net.retract("g")
        assert _values(net) == {"g": "OUT", "x": "OUT", "y": "OUT", "z": "OUT"}
        net.assert_node("g")
        assert _values(net) == {"g": "IN", "x": "IN", "y": "IN", "z": "IN"}

    def test_cycle_with_two_grounds_stays_in_while_one_holds(self):
        """g1, g2; a: (g1) or (b); b: (a) or (g2). Retracting g1 leaves
        both IN through g2; retracting g2 as well takes both OUT."""
        net = Network()
        net.add_node("g1", "G1")
        net.add_node("g2", "G2")
        net.add_node("a", "A", justifications=[_sl(["g1"])])
        net.add_node("b", "B", justifications=[_sl(["a"]), _sl(["g2"])])
        net.add_justification("a", _sl(["b"]))
        assert net.retract("g1") == ["g1"]
        assert (net.nodes["a"].truth_value, net.nodes["b"].truth_value) == ("IN", "IN")
        net.retract("g2")
        assert (net.nodes["a"].truth_value, net.nodes["b"].truth_value) == ("OUT", "OUT")

    def test_removing_the_ground_justification_takes_the_cycle_out(self):
        """a keeps (b) after (ground) is removed: no value changes at a
        before relabelling, but nothing founded holds it."""
        net = self._ground_and_cycle()
        result = net.remove_justification("a", 0)
        assert result["new_truth_value"] == "OUT"
        assert sorted(result["changed"]) == ["a", "b"]
        assert _values(net) == {"ground": "IN", "a": "OUT", "b": "OUT"}

    def test_removing_a_justification_that_did_not_hold_keeps_the_node(self):
        net = self._ground_and_cycle()
        net.retract("ground")
        net.assert_node("ground")
        result = net.remove_justification("a", 1)  # (b)
        assert result["changed"] == []
        assert _values(net) == {"ground": "IN", "a": "IN", "b": "IN"}

    def test_premise_given_a_justification_through_itself_goes_out(self):
        """p premise; q: (p). Giving p the justification (q) makes p a
        derived node resting only on itself."""
        net = Network()
        net.add_node("p", "P")
        net.add_node("q", "Q", justifications=[_sl(["p"])])
        result = net.add_justification("p", _sl(["q"]))
        assert result["new_truth_value"] == "OUT"
        assert _values(net) == {"p": "OUT", "q": "OUT"}

    def test_node_naming_itself_as_antecedent_is_out(self):
        net = Network()
        net.add_node("a", "A", justifications=[_sl(["a"])])
        assert net.nodes["a"].truth_value == "OUT"
        net.add_node("g", "G")
        net.add_justification("a", _sl(["g"]))
        assert net.nodes["a"].truth_value == "IN"
        net.retract("g")
        assert net.nodes["a"].truth_value == "OUT"

    def test_consistent_but_unfounded_labelling_of_an_outlist_cycle_is_replaced(self):
        """g; a: (b) or (g unless c); b: (a); c: (unless a). One component
        with an outlist edge (c -> a). After retract g, a IN, b IN, c OUT is
        consistent but a and b hold each other; the founded labelling is
        a OUT, b OUT, c IN."""
        net = Network()
        net.add_node("g", "G")
        net.add_node("a", "A", justifications=[_sl(["g"], ["c"])])
        net.add_node("b", "B", justifications=[_sl(["a"])])
        net.add_node("c", "C", justifications=[_sl([], ["a"])])
        net.add_justification("a", _sl(["b"]))
        assert _values(net) == {"g": "IN", "a": "IN", "b": "IN", "c": "OUT"}
        net.retract("g")
        assert _values(net) == {"g": "OUT", "a": "OUT", "b": "OUT", "c": "IN"}
        assert net.unsettled == [] and net.undecided == []

    def test_propagate_replaces_a_consistent_unfounded_labelling(self):
        """The same component holding a, b IN as a store written by an
        earlier version would: consistent, so only the foundedness pass of
        recompute_all finds it."""
        net = Network()
        net.add_node("g", "G")
        net.add_node("a", "A", justifications=[_sl(["g"], ["c"])])
        net.add_node("b", "B", justifications=[_sl(["a"])])
        net.add_node("c", "C", justifications=[_sl([], ["a"])])
        net.add_justification("a", _sl(["b"]))
        net.retract("g")
        for nid, value in (("a", "IN"), ("b", "IN"), ("c", "OUT")):
            net.nodes[nid].truth_value = value
        assert sorted(net.recompute_all()) == ["a", "b", "c"]
        assert _values(net) == {"g": "OUT", "a": "OUT", "b": "OUT", "c": "IN"}

    def test_propagate_repairs_a_cycle_held_in_by_itself(self):
        net = Network()
        net.add_node("a", "A", justifications=[_sl(["b"])])
        net.add_node("b", "B", justifications=[_sl(["a"])])
        net.add_node("d", "D", justifications=[_sl(["b"])])
        for nid in ("a", "b", "d"):
            net.nodes[nid].truth_value = "IN"
        assert sorted(net.recompute_all()) == ["a", "b", "d"]
        assert _values(net) == {"a": "OUT", "b": "OUT", "d": "OUT"}
        assert net.recompute_all() == []

    def test_what_if_on_a_copy_lists_the_cycle(self):
        import copy
        net = self._ground_and_cycle()
        trial = copy.deepcopy(net)
        assert sorted(trial.retract("ground")) == ["a", "b", "ground"]
        assert _values(net) == {"ground": "IN", "a": "IN", "b": "IN"}

    def _premise_left_in_the_cycle_set(self):
        """x: (x) is on a cycle; convert_to_premise leaves x in the set the
        network keeps of the nodes on or after a cycle; y: (x) or (q)."""
        net = Network()
        net.add_node("x", "X", justifications=[_sl(["x"])])
        net.add_node("q", "Q")
        assert net._cycle_reach() == {"x"}
        net.convert_to_premise("x")
        net.add_node("y", "Y", justifications=[_sl(["x"])])
        net.add_justification("y", _sl(["q"]))
        net.remove_justification("y", 1)
        assert _values(net) == {"x": "IN", "q": "IN", "y": "IN"}
        assert "x" in net._cycle_reach()
        return net

    def test_premise_in_the_cycle_set_is_proved(self):
        net = self._premise_left_in_the_cycle_set()
        assert net._prove_founded(["y"], net._cycle_reach()) is True
        assert net._unfounded_among(["y"]) is False

    def test_premise_in_the_cycle_set_is_founded_by_the_exact_fallback(self):
        net = self._premise_left_in_the_cycle_set()
        net.PROOF_SEARCH_BOUND = 0  # the search gives up; the fixpoint decides
        assert net._prove_founded(["y"], net._cycle_reach()) is None
        assert net._unfounded_among(["y"]) is False


def _cycle_cache_problems(net):
    """What the kept cycle set and order get wrong against a fresh build:
    a node on or after a cycle missing from the set, or an antecedent
    edge between nodes outside it that the order does not respect."""
    reach, order = net._cycle_reach_ids, net._acyclic_order
    fresh = Network()
    fresh.nodes = net.nodes
    problems = sorted(fresh._cycle_reach() - reach)
    for nid, node in net.nodes.items():
        if nid in reach:
            continue
        for j in node.justifications:
            for a in j.antecedents:
                if a in net.nodes and a not in reach and order[a] >= order[nid]:
                    problems.append((a, nid))
    return problems


class TestCycleSetKeptByEdits:
    """The set of nodes on or after a cycle of antecedents and the order of
    the others are kept by the edits that add antecedent references, so an
    edit does not cost a pass over the whole network."""

    def _chain(self):
        """p0, p1 premises; a: (p0); b: (a); c: (b); q, a premise made after c."""
        net = Network()
        net.add_node("p0", "P0")
        net.add_node("a", "A", justifications=[_sl(["p0"])])
        net.add_node("b", "B", justifications=[_sl(["a"])])
        net.add_node("c", "C", justifications=[_sl(["b"])])
        net.add_node("q", "Q")
        assert net._cycle_reach() == set()
        return net

    def test_reference_to_a_later_node_closing_no_cycle_keeps_the_set(self):
        net = self._chain()
        net.add_justification("a", _sl(["q"]))
        assert net._cycle_reach_ids == set()
        assert _cycle_cache_problems(net) == []
        net.add_justification("q", _sl(["c"]))  # closes a -> b -> c -> q -> a
        assert net._cycle_reach_ids == {"a", "b", "c", "q"}
        assert _cycle_cache_problems(net) == []

    def test_node_named_before_it_exists_takes_its_place_in_the_order(self):
        net = self._chain()
        net.add_justification("a", _sl(["later"]))
        net.add_node("later", "L", justifications=[_sl(["q"])])
        assert net._cycle_reach_ids == set()
        assert _cycle_cache_problems(net) == []
        net.add_node("closer", "X", justifications=[_sl(["c"])])
        net.add_justification("later", _sl(["closer"]))
        assert net._cycle_reach_ids == {"a", "b", "c", "closer", "later"}
        assert _cycle_cache_problems(net) == []


class TestFoundedSupportWithoutTheCycleSet:
    """Before the cycle set is built (after a load), a candidate's founded
    support is first sought by a proof to the premises, while such proofs
    have spent less than an eighth of the nodes; past that the set is
    built."""

    def test_short_proof_spares_the_pass_over_the_network(self):
        net = Network()
        net.add_node("p", "P")
        net.add_node("q", "Q")
        net.add_node("d", "D", justifications=[_sl(["p"]), _sl(["q"])])
        net.add_node("e", "E", justifications=[_sl(["d"])])
        for i in range(40):
            net.add_node(f"x{i}", "X")
        assert net._cycle_reach_ids is None
        net.retract("p")
        assert _values(net)["d"] == "IN" and _values(net)["e"] == "IN"
        assert net._cycle_reach_ids is None
        assert net._proof_expansions <= len(net.nodes) // 8

    def test_proofs_past_the_budget_build_the_set(self):
        net = Network()
        net.add_node("g", "G")
        net.add_node("q", "Q")
        net.add_node("c0", "C", justifications=[_sl(["g"])])
        for i in range(1, 40):
            net.add_node(f"c{i}", "C", justifications=[_sl([f"c{i - 1}"])])
        net.add_node("d", "D", justifications=[_sl(["c39"]), _sl(["q"])])
        budget = len(net.nodes) // 8
        net.retract("q")
        assert _values(net)["d"] == "IN"
        assert net._cycle_reach_ids == set()
        assert net._proof_expansions <= budget + 1


class TestChallengeReachesEarlierReferences:

    def test_node_naming_the_challenge_before_it_exists_is_evaluated(self):
        """x: (p unless challenge-t) is IN while challenge-t does not exist;
        challenging t creates it IN, so x goes OUT."""
        net = Network()
        net.add_node("p", "P")
        net.add_node("t", "T")
        net.add_node("x", "X", justifications=[_sl(["p"], ["challenge-t"])])
        assert net.nodes["x"].truth_value == "IN"
        result = net.challenge("t", "why")
        assert result["challenge_id"] == "challenge-t"
        assert sorted(result["changed"]) == ["t", "x"]
        assert net.nodes["x"].truth_value == "OUT"
        assert "x" in net.nodes["challenge-t"].dependents
        assert net.verify_dependents() == []

    def test_defence_reaches_a_node_naming_it_before_it_exists(self):
        net = Network()
        net.add_node("t", "T")
        net.challenge("t", "why")
        net.add_node("y", "Y", justifications=[_sl([], ["defense-challenge-t"])])
        assert net.nodes["y"].truth_value == "IN"
        result = net.defend("t", "challenge-t", "because")
        assert sorted(result["changed"]) == ["challenge-t", "t", "y"]
        assert net.nodes["y"].truth_value == "OUT"


class TestRetractedNodeLabelledFirst:

    def test_retracted_node_held_in_is_labelled_before_its_dependents(self):
        """p, d: (p), e: (d), with p retracted but IN (as a store may hold
        it): recompute_all labels p OUT before d reads it."""
        net = Network()
        net.add_node("p", "P")
        net.add_node("d", "D", justifications=[_sl(["p"])])
        net.add_node("e", "E", justifications=[_sl(["d"])])
        net.nodes["p"].metadata["_retracted"] = True
        net.nodes["p"].retracted_at = "2026-01-01T00:00:00+00:00"
        assert _values(net) == {"p": "IN", "d": "IN", "e": "IN"}
        assert sorted(net.recompute_all()) == ["d", "e", "p"]
        assert _values(net) == {"p": "OUT", "d": "OUT", "e": "OUT"}
