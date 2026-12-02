"""The source-break commands on the routes the core fixes rewrote.

check-sources --retract retracts through Network.retract and review-source
--accept restores through Network.restore. The core fixes rewrote how a
retraction is written (the mark with its time), cleared and settled. These
tests hold the two together: a restore leaves what an assert leaves.
"""

import pytest

from reasons import Justification
from reasons.network import Network


# --- A restore leaves what an assert leaves ---


def _sl(antecedents=(), outlist=()):
    return Justification("SL", list(antecedents), list(outlist))


def _chain(net):
    net.add_node("p", "premise")
    net.add_node("d", "derived", justifications=[_sl(["p"])])
    net.add_node("e", "derived from d", justifications=[_sl(["d"])])


def _derived_valid(net):
    net.add_node("q", "premise")
    net.add_node("p", "derived", justifications=[_sl(["q"])])
    net.add_node("d", "rests on p", justifications=[_sl(["p"])])


def _derived_invalid(net):
    net.add_node("q", "premise")
    net.add_node("p", "derived", justifications=[_sl(["q"])])
    net.add_node("d", "rests on p", justifications=[_sl(["p"])])
    net.retract("q")


def _through_an_outlist(net):
    net.add_node("p", "premise")
    net.add_node("r", "premise")
    net.add_node("d", "holds unless p", justifications=[_sl(["r"], ["p"])])


def _paradox_below(net):
    net.add_node("p", "premise")
    net.add_node("x", "holds unless itself, while p holds",
                 justifications=[_sl(["p"], ["x"])])


SHAPES = {
    "a premise with a chain": (_chain, None),
    "a derived node its justification holds": (_derived_valid, None),
    "a derived node its justification does not hold": (_derived_invalid, None),
    "a premise in an outlist": (_through_an_outlist, None),
    "a paradox resting on the node": (_paradox_below, None),
    # An operation between the break and the restore leaves a component
    # without a labelling listed in net.unsettled; the restore of a node it
    # does not rest on must not report it as its own.
    "a paradox added elsewhere meanwhile": (
        _chain, lambda net: net.add_node("x", "holds unless itself",
                                         justifications=[_sl([], ["x"])])),
}


def _snapshot(net):
    return {nid: (n.truth_value, n.supporting_justification,
                  bool(n.metadata.get("_retracted")), bool(n.retracted_at),
                  "retract_token" in n.metadata, bool(n.metadata.get("_unsettled")))
            for nid, n in sorted(net.nodes.items())}


class TestRestoreTakesTheRouteOfAssert:

    @pytest.mark.parametrize("shape", sorted(SHAPES))
    def test_restore_leaves_what_assert_leaves(self, shape):
        build, meanwhile = SHAPES[shape]
        restored, asserted = Network(), Network()
        for net in (restored, asserted):
            build(net)
            net.retract("p", reason="broken", token="t1")
            assert net.nodes["p"].metadata["_retracted"] and net.nodes["p"].retracted_at
            if meanwhile:
                meanwhile(net)
        changed = restored.restore("p", "t1")
        assert changed == asserted.assert_node("p")
        assert _snapshot(restored) == _snapshot(asserted)
        assert (restored.unsettled, restored.undecided) == \
            (asserted.unsettled, asserted.undecided)
        node = restored.nodes["p"]
        assert not node.metadata.get("_retracted") and node.retracted_at == ""
        assert "retract_token" not in node.metadata

    def test_a_paradox_below_the_restored_node_is_reported(self):
        net = Network()
        _paradox_below(net)
        net.retract("p", reason="broken", token="t1")
        assert net.unsettled == []
        net.restore("p", "t1")
        assert net.unsettled == [["x"]]

    def test_restore_with_another_token_touches_nothing(self):
        net = Network()
        _chain(net)
        net.retract("p", reason="broken", token="t1")
        before = _snapshot(net)
        assert net.restore("p", "t2") == []
        assert _snapshot(net) == before
