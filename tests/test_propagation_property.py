"""Randomised check of the central promise of the network.

After any sequence of operations, every node's truth value is what its
justifications say: a node with no justification is IN unless retracted;
a derived node that is not retracted is IN where some justification has
all antecedents IN and every outlist node OUT, and OUT otherwise. The
test keeps its own model of the network (justifications and retractions
as the operations state them) and recomputes every value from scratch
after each step, independently of the network's propagation.

Only the standard library is used: random with fixed seeds. A failure
prints its seed and the shortest operation list found by dropping
operations one at a time.
"""

import copy
import random

import pytest

from reasons import Justification
from reasons.network import Network
from reasons.storage import Storage

N_SEEDS = 300
N_OPS = 40


# --- operations -----------------------------------------------------------
#
# ("premise", id)
# ("derived", id, [(antecedents, outlist), ...])
# ("justify", id, antecedents, outlist)        add a justification
# ("unjustify", id, index)                     remove a justification
# ("retract", id)
# ("assert", id)
# ("what_if", id)                              retract on a copy only


def generate(rng, n_ops, cyclic=False, assert_derived=False, retract_derived=False):
    """A random operation list. Without cyclic, every reference points to an
    earlier node, so the network stays acyclic."""
    ops = []
    ids = []
    shape = {}  # id -> number of justifications, to draw valid operations

    def pick_refs(pool):
        k = rng.randint(1, min(3, len(pool)))
        refs = rng.sample(pool, k)
        n_out = rng.randint(0, k - 1) if rng.random() < 0.4 else 0
        return refs[n_out:], refs[:n_out]

    for _ in range(n_ops):
        roll = rng.random()
        if not ids or roll < 0.25:
            nid = f"n{len(ids)}"
            ops.append(("premise", nid))
            ids.append(nid)
            shape[nid] = 0
        elif roll < 0.5:
            nid = f"n{len(ids)}"
            js = [pick_refs(ids) for _ in range(rng.randint(1, 3))]
            ops.append(("derived", nid, js))
            ids.append(nid)
            shape[nid] = len(js)
        elif roll < 0.6:
            derived = [i for i in ids if shape[i] > 0]
            if not derived:
                continue
            nid = rng.choice(derived)
            pool = ids if cyclic else ids[:ids.index(nid)]
            if not pool:
                continue
            ants, outs = pick_refs(pool)
            ops.append(("justify", nid, ants, outs))
            shape[nid] += 1
        elif roll < 0.65:
            multi = [i for i in ids if shape[i] > 1]
            if not multi:
                continue
            nid = rng.choice(multi)
            ops.append(("unjustify", nid, rng.randrange(shape[nid])))
            shape[nid] -= 1
        elif roll < 0.82:
            pool = ids if retract_derived else [i for i in ids if shape[i] == 0]
            if pool:
                ops.append(("retract", rng.choice(pool)))
        elif roll < 0.95:
            pool = ids if assert_derived else [i for i in ids if shape[i] == 0]
            if pool:
                ops.append(("assert", rng.choice(pool)))
        else:
            ops.append(("what_if", rng.choice(ids)))
    return ops


class Model:
    """The test's own record of the network, and the definition of truth."""

    def negative_cycle(self):
        """True where some cycle of references passes through an outlist.

        Such a network may have no assignment that satisfies the definition
        (a node in its own outlist is the smallest case), so the cyclic
        family does not check it.
        """
        edges = {n: set() for n in self.order}
        for nid, js in self.justs.items():
            for ants, outs in js:
                for a in ants:
                    edges[a].add((nid, False))
                for o in outs:
                    edges[o].add((nid, True))
        # Tarjan-free check: a negative edge u->v lies on a cycle iff v reaches u.
        def reaches(start, goal):
            seen, stack = set(), [start]
            while stack:
                cur = stack.pop()
                if cur == goal:
                    return True
                if cur in seen:
                    continue
                seen.add(cur)
                stack.extend(nxt for nxt, _ in edges[cur])
            return False
        return any(neg and reaches(v, u) for u in edges for v, neg in edges[u])

    def __init__(self):
        self.order = []
        self.justs = {}
        self.retracted = set()

    def has(self, *ids):
        return all(i in self.justs for i in ids)

    def value(self, nid, values):
        if nid in self.retracted:
            return "OUT"
        js = self.justs[nid]
        if not js:
            return "IN"
        for ants, outs in js:
            if all(values.get(a) == "IN" for a in ants) and all(values.get(o) != "IN" for o in outs):
                return "IN"
        return "OUT"

    def truth_acyclic(self):
        """Every value from scratch, in creation order (references point back)."""
        values = {}
        for nid in self.order:
            values[nid] = self.value(nid, values)
        return values


def apply(net, model, op):
    """Apply op to the network and the model. Returns False when the op
    names a node the (possibly shrunk) sequence never created."""
    kind, nid = op[0], op[1]
    if kind == "premise":
        if model.has(nid):
            return False
        net.add_node(nid, f"text of {nid}")
        model.order.append(nid)
        model.justs[nid] = []
    elif kind == "derived":
        js = op[2]
        if model.has(nid) or not all(model.has(*a, *o) for a, o in js):
            return False
        net.add_node(nid, f"text of {nid}", justifications=[
            Justification(type="SL", antecedents=list(a), outlist=list(o)) for a, o in js
        ])
        model.order.append(nid)
        model.justs[nid] = [(list(a), list(o)) for a, o in js]
    elif kind == "justify":
        ants, outs = op[2], op[3]
        if not model.has(nid, *ants, *outs) or not model.justs[nid]:
            return False
        net.add_justification(nid, Justification(type="SL", antecedents=list(ants), outlist=list(outs)))
        model.justs[nid].append((list(ants), list(outs)))
    elif kind == "unjustify":
        if not model.has(nid) or len(model.justs[nid]) < 2:
            return False
        index = op[2] % len(model.justs[nid])
        net.remove_justification(nid, index)
        model.justs[nid].pop(index)
    elif kind == "retract":
        if not model.has(nid):
            return False
        net.retract(nid)
        model.retracted.add(nid)
    elif kind == "assert":
        if not model.has(nid):
            return False
        net.assert_node(nid)
        model.retracted.discard(nid)
    elif kind == "what_if":
        if not model.has(nid):
            return False
        before = {i: n.truth_value for i, n in net.nodes.items()}
        trial = copy.deepcopy(net)
        trial.retract(nid)
        after = {i: n.truth_value for i, n in net.nodes.items()}
        assert before == after, "what-if changed the network it was asked about"
    return True


def actual(net):
    return {nid: node.truth_value for nid, node in net.nodes.items()}


def first_divergence(ops, check):
    """Replay ops; return (step, message) of the first failed check, or None."""
    net, model = Network(), Model()
    for step, op in enumerate(ops):
        if not apply(net, model, op):
            continue
        problem = check(net, model)
        if problem:
            return step, problem
    return None


def shrink(ops, check):
    """Drop operations one at a time while the failure persists."""
    ops = list(ops)
    changed = True
    while changed:
        changed = False
        for i in range(len(ops)):
            trial = ops[:i] + ops[i + 1:]
            if first_divergence(trial, check):
                ops = trial
                changed = True
                break
    return ops


def check_definition(net, model):
    """Every value equals the definition, recomputed from scratch."""
    expected = model.truth_acyclic()
    got = actual(net)
    wrong = {nid: (got.get(nid), want) for nid, want in expected.items() if got.get(nid) != want}
    if wrong:
        return "truth values (got/expected): " + ", ".join(
            f"{nid}={g}/{w}" for nid, (g, w) in sorted(wrong.items()))
    return None


def check_fixed_point(net, model):
    """With cycles there is no creation order; every value must agree with
    the definition evaluated on the current values (a fixed point)."""
    if model.negative_cycle():
        return None
    got = actual(net)
    wrong = [nid for nid in model.order if model.value(nid, got) != got[nid]]
    if wrong:
        return f"not a fixed point of the definition at {wrong}"
    return None


def report(seed, ops, check):
    minimal = shrink(ops, check)
    _, problem = first_divergence(minimal, check)
    lines = [f"seed {seed}: {problem}", "shortest sequence found by dropping operations:"]
    lines += [f"  {op}" for op in minimal]
    return "\n".join(lines)


def build(ops):
    net, model = Network(), Model()
    for op in ops:
        apply(net, model, op)
    return net, model


SEEDS = range(N_SEEDS)

DEFECT_STALE_VISITED = (
    "Network._propagate never re-evaluates a node that already changed in the same "
    "propagation, so a node evaluated before one of its antecedents is updated keeps "
    "a stale value (see test_propagation_reevaluates_a_node_whose_antecedent_changes_later)"
)


# --- the promise, after every step ---------------------------------------


@pytest.mark.xfail(strict=False, reason=DEFECT_STALE_VISITED)
def test_every_value_follows_the_definition_after_every_step():
    """Acyclic networks: add, add-justification, remove-justification,
    retract and assert of premises, what-if."""
    for seed in SEEDS:
        ops = generate(random.Random(seed), N_OPS)
        if first_divergence(ops, check_definition):
            pytest.fail(report(seed, ops, check_definition))


@pytest.mark.xfail(strict=False, reason=DEFECT_STALE_VISITED)
def test_cyclic_networks_reach_a_fixed_point_after_every_step():
    """Justifications added later may name any node, as the API allows,
    so cycles form; networks with a cycle through an outlist are not
    checked (they may have no consistent assignment)."""
    checked = 0
    for seed in SEEDS:
        ops = generate(random.Random(seed), N_OPS, cyclic=True)
        _, model = build(ops)
        if not model.negative_cycle():
            checked += 1
        if first_divergence(ops, check_fixed_point):
            pytest.fail(report(seed, ops, check_fixed_point))
    assert checked > N_SEEDS // 4


# --- properties that hold -------------------------------------------------


def test_propagate_restores_the_definition():
    """Whatever incremental propagation left, recompute_all (reasons
    propagate) brings every value to the definition."""
    for seed in SEEDS:
        ops = generate(random.Random(seed), N_OPS)
        net, model = build(ops)
        net.recompute_all()
        problem = check_definition(net, model)
        assert problem is None, f"seed {seed}: {problem}"


def test_dependents_index_matches_justifications():
    for seed in SEEDS:
        net, model = Network(), Model()
        for step, op in enumerate(generate(random.Random(seed), N_OPS, cyclic=True)):
            apply(net, model, op)
            errors = net.verify_dependents()
            assert not errors, f"seed {seed}, step {step}: {errors}"


def test_what_if_leaves_the_network_unchanged():
    for seed in range(50):
        net, model = build(generate(random.Random(seed), N_OPS))
        for nid in model.order:
            assert apply(net, model, ("what_if", nid))


def test_save_and_load_keep_every_value(tmp_path):
    for seed in range(40):
        net, _ = build(generate(random.Random(seed), N_OPS, cyclic=seed % 2 == 1))
        path = tmp_path / f"{seed}.db"
        store = Storage(path)
        store.save(net)
        store.close()
        store = Storage(path)
        loaded = store.load()
        store.close()
        assert actual(loaded) == actual(net), f"seed {seed}"


@pytest.mark.xfail(strict=False, reason=DEFECT_STALE_VISITED)
def test_retract_and_reassert_a_premise_restores_every_value():
    for seed in SEEDS:
        rng = random.Random(seed)
        net, model = build(generate(rng, N_OPS))
        net.recompute_all()
        premises = [n for n in model.order if not model.justs[n] and n not in model.retracted]
        if not premises:
            continue
        before = actual(net)
        premise = rng.choice(premises)
        net.retract(premise)
        net.assert_node(premise)
        changed = {n: (before[n], v) for n, v in actual(net).items() if before[n] != v}
        assert not changed, f"seed {seed}, premise {premise}: (before, after) {changed}"


# --- defects found by the tests above, kept as expected failures ---------


@pytest.mark.xfail(strict=True, reason=DEFECT_STALE_VISITED)
def test_propagation_reevaluates_a_node_whose_antecedent_changes_later():
    """p, q premises; b: p; a: b; x: (a) or (q unless p). Retract p, then
    assert p. Propagation reaches x from p before a is restored (a is two
    hops from p), sets x OUT, marks it visited, and never returns to it.
    The definition says x is IN (a is IN). Fails in every iteration order."""
    ops = [
        ("premise", "p"), ("premise", "q"),
        ("derived", "b", [(["p"], [])]),
        ("derived", "a", [(["b"], [])]),
        ("derived", "x", [(["a"], []), (["q"], ["p"])]),
        ("retract", "p"),
        ("assert", "p"),
    ]
    net, model = build(ops)
    assert check_definition(net, model) is None, check_definition(net, model)


@pytest.mark.xfail(strict=True, reason=(
    "add_justification (and remove_justification) set a retracted node's value from "
    "its justifications but leave its retraction mark, so propagation skips it from "
    "then on and it keeps a value its justifications no longer give"))
def test_justification_added_to_a_retracted_node_keeps_it_consistent():
    """p premise; d: p. Retract d; add the justification (p) to d: d goes
    IN with its retraction mark still set. Retract p: d stays IN with every
    justification failing. Whatever adding a justification to a retracted
    node should mean, d cannot be IN while p is OUT."""
    ops = [
        ("premise", "p"),
        ("derived", "d", [(["p"], [])]),
        ("retract", "d"),
        ("justify", "d", ["p"], []),
        ("retract", "p"),
    ]
    net, _ = build(ops)
    assert net.nodes["d"].truth_value == "OUT"


@pytest.mark.xfail(strict=True, reason=(
    "assert_node sets a derived node IN without looking at its justifications; "
    "the next propagate (recompute_all) sets it OUT again"))
def test_asserting_a_derived_node_agrees_with_propagate():
    """p premise; d: p. Retract p (d OUT), then assert d: d is IN while its
    only justification fails, and recompute_all turns it OUT again, so the
    value depends on whether propagate has run."""
    net, _ = build([
        ("premise", "p"),
        ("derived", "d", [(["p"], [])]),
        ("retract", "p"),
        ("assert", "d"),
    ])
    asserted = net.nodes["d"].truth_value
    net.recompute_all()
    assert asserted == net.nodes["d"].truth_value
