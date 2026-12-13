"""Randomised check of the central promise of the network.

After any sequence of operations, every node's truth value is what its
justifications say: a node with no justification is IN unless retracted;
a derived node that is not retracted is IN where some justification has
all antecedents IN and every outlist node OUT, and OUT otherwise. The
test keeps its own model of the network (justifications and retractions
as the operations state them) and recomputes every value from scratch
after each step, independently of the network's propagation.

With cycles the values must also be founded: every IN node has a chain
of valid justifications down to IN premises that does not pass through
itself, so a cycle never holds itself IN (Doyle 1979; Elkan 1990: these
labellings are the stable models of the justifications read as a normal
logic program). A cycle through an outlist may have no consistent founded
value given the values it rests on; the network then marks the nodes of
its strongly connected component unsettled, and the test checks that the
component is marked throughout and that no consistent founded labelling
of it exists given the values outside it. That is a statement per
component: a different labelling upstream may give it one.

Only the standard library is used: random with fixed seeds. A failure
prints its seed and the shortest operation list found by dropping
operations one at a time. REASONS_PROPERTY_SEEDS sets the number of seeds
of the first families (the wider families run an eighth of them), e.g.
REASONS_PROPERTY_SEEDS=10000 for a long run.
"""

import copy
import datetime
import itertools
import json
import os
import pickle
import random
from unittest.mock import patch

import pytest

from reasons import Justification, api, network
from reasons.network import Network
from reasons.storage import Storage

N_SEEDS = int(os.environ.get("REASONS_PROPERTY_SEEDS", "600"))
N_OPS = 40


# --- operations -----------------------------------------------------------
#
# ("premise", id)
# ("derived", id, [(antecedents, outlist), ...])
# ("justify", id, antecedents, outlist)        add a justification (ends a retraction)
# ("unjustify", id, index)                     remove a justification
# ("retract", id)
# ("assert", id)
# ("what_if", id)                              retract on a copy only


def generate(rng, n_ops, cyclic=False, assert_derived=False, retract_derived=False,
             loops=False):
    """A random operation list. Without cyclic, every reference points to an
    earlier node, so the network stays acyclic. With loops, half the added
    justifications name only nodes created after their node, as antecedents,
    which closes cycles through antecedents that rest on the premises the
    earlier justifications reach; retractions then take that ground away."""
    ops = []
    ids = []
    shape = {}  # id -> number of justifications, to draw valid operations

    def pick_refs(pool, outlist=True):
        k = rng.randint(1, min(3, len(pool)))
        refs = rng.sample(pool, k)
        n_out = rng.randint(0, k - 1) if outlist and rng.random() < 0.4 else 0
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
            later = ids[ids.index(nid) + 1:]
            if loops and later and rng.random() < 0.5:
                ants, outs = pick_refs(later, outlist=False)
                ops.append(("justify", nid, ants, outs))
                shape[nid] += 1
                continue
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

    def founded(self, values):
        """The IN nodes with founded support: the least set holding every IN
        premise not retracted and every IN node, not retracted, with a
        justification whose outlist nodes are not IN and whose antecedents
        are all in the set."""
        held = set()
        grown = True
        while grown:
            grown = False
            for nid in self.order:
                if nid in held or nid in self.retracted or values.get(nid) != "IN":
                    continue
                js = self.justs[nid]
                if not js or any(all(a in held for a in ants) and
                                 all(values.get(o) != "IN" for o in outs)
                                 for ants, outs in js):
                    held.add(nid)
                    grown = True
        return held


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
        if nid in outs:  # refused: a node in its own outlist
            with pytest.raises(ValueError):
                net.add_justification(nid, Justification(type="SL", antecedents=list(ants), outlist=list(outs)))
            return False
        net.add_justification(nid, Justification(type="SL", antecedents=list(ants), outlist=list(outs)))
        model.justs[nid].append((list(ants), list(outs)))
        model.retracted.discard(nid)  # a new reason ends a retraction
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
        problem = copy_problem(net, nid)
        assert problem is None, problem
    return True


class FixedClock(datetime.datetime):
    """A datetime whose now() is always one instant."""

    @classmethod
    def now(cls, tz=None):
        instant = datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)
        return instant.astimezone(tz) if tz else instant.replace(tzinfo=None)


def copy_problem(net, nid):
    """Where the copy a what-if works on (Network.copy) is not what
    copy.deepcopy gives, before and after a retraction on each, or the
    retraction on the copy changed the network: the pickles, which keep
    every value, the engine's kept state and any object reached twice.
    Both retractions read one fixed clock, so that the times they write
    agree."""
    held = pickle.dumps(net)
    trial, deep = net.copy(), copy.deepcopy(net)
    if pickle.dumps(trial) != pickle.dumps(deep):
        return "the copy differs from copy.deepcopy"
    with patch.object(network, "datetime", FixedClock):
        changed = trial.retract(nid)
        if changed != deep.retract(nid) or pickle.dumps(trial) != pickle.dumps(deep):
            return "a retraction on the copy differs from one on copy.deepcopy"
    if pickle.dumps(net) != held:
        return "what-if changed the network it was asked about"
    return None


def test_a_superseded_nodes_access_tags_are_not_shared_with_its_successor(tmp_path):
    """supersede with a text gives the new node the old one's access tags;
    a list shared by both would be split by Network.copy, which
    copy_problem reports."""
    db = str(tmp_path / "s.db")
    api.init_db(db_path=db)
    api.add_node("old", "old text", access_tags=["team"], db_path=db)
    api.add_node("uses", "rests on old", sl="old", db_path=db)
    api.supersede_with_text("old", "new text", new_id="new", db_path=db)
    _, net = api._network_cache[db]
    assert net.nodes["new"].metadata["access_tags"] == ["team"]
    assert copy_problem(net, "uses") is None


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


UNSETTLED_CHECK_LIMIT = 12  # exhaustive check of unsettled nodes, 2**12 labellings at most


def unsettled_nodes(net):
    return sorted(n for n, x in net.nodes.items() if x.metadata.get("_unsettled"))


def components_marked(model, unsettled):
    """The strongly connected components of the whole reference graph
    (a node to the nodes naming it, as antecedent or in an outlist; a
    retracted node is fixed OUT and joins none) that hold a node marked
    unsettled."""
    live = [n for n in model.order if n not in model.retracted]
    succ = {n: set() for n in live}
    for nid in live:
        for ants, outs in model.justs[nid]:
            for r in (*ants, *outs):
                if r in succ:
                    succ[r].add(nid)
    index, low, on_stack, stack, comps = {}, {}, set(), [], []

    def strong(v):
        index[v] = low[v] = len(index)
        stack.append(v)
        on_stack.add(v)
        for w in sorted(succ[v]):
            if w not in index:
                strong(w)
                low[v] = min(low[v], low[w])
            elif w in on_stack:
                low[v] = min(low[v], index[w])
        if low[v] == index[v]:
            comp = []
            while True:
                w = stack.pop()
                on_stack.discard(w)
                comp.append(w)
                if w == v:
                    break
            comps.append(sorted(comp))

    for v in live:
        if v not in index:
            strong(v)
    marked = set(unsettled)
    return [c for c in comps if marked.intersection(c)]


def cycle_cache_problems(net):
    """Where the network keeps its set of nodes on or after a cycle of
    antecedents and a topological order of the others: a node a fresh
    build puts in the set missing from it, or an antecedent edge between
    nodes outside it that the order does not respect. The snapshot of a
    PostgreSQL domain that test_pg_propagation_property.py checks keeps
    neither, and has none."""
    if not isinstance(net, Network):
        return []
    reach, order = net._cycle_reach_ids, net._acyclic_order
    if reach is None:
        return []
    fresh = Network()
    fresh.nodes = net.nodes
    problems = sorted(fresh._cycle_reach() - reach)
    for nid, node in net.nodes.items():
        if nid in reach:
            continue
        for j in node.justifications:
            problems += [(a, nid) for a in j.antecedents
                         if a in net.nodes and a not in reach and order[a] >= order[nid]]
    return problems


def check_admissible(net, model):
    """With cycles there is no creation order; every value must be
    consistent, agreeing with the definition evaluated on the current
    values (a fixed point), and founded (model.founded holds every IN
    node), except at nodes the network marks unsettled. Those must be OUT,
    and the strongly connected component of the whole reference graph that
    holds one must be marked throughout and have no consistent founded
    labelling given the values outside it."""
    got = actual(net)
    unsettled = unsettled_nodes(net)
    wrong = [nid for nid in model.order
             if nid not in unsettled and model.value(nid, got) != got[nid]]
    if wrong:
        return f"not a fixed point of the definition at {wrong}"
    held_in = [n for n in unsettled if got[n] != "OUT"]
    if held_in:
        return f"marked unsettled but not OUT: {held_in}"
    unfounded = sorted(n for n, v in got.items() if v == "IN" and n not in model.founded(got))
    if unfounded:
        return f"IN without founded support: {unfounded}"
    stale = cycle_cache_problems(net)
    if stale:
        return f"kept cycle set or order wrong: {stale}"
    for comp in components_marked(model, unsettled):
        variables = [n for n in comp if model.justs[n]]
        unmarked = [n for n in variables if n not in unsettled]
        if unmarked:
            return f"component {comp} marked unsettled in part, not at {unmarked}"
        if len(variables) > UNSETTLED_CHECK_LIMIT:
            continue
        trial = dict(got)
        for labels in itertools.product(("IN", "OUT"), repeat=len(variables)):
            trial.update(zip(variables, labels))
            if all(model.value(n, trial) == trial[n] for n in variables):
                founded = model.founded(trial)
                if all(trial[n] == "OUT" or n in founded for n in variables):
                    return (f"marked unsettled {comp} but {dict(zip(variables, labels))} "
                            f"is consistent and founded")
    return None


PARTLY_UNSETTLED = [
    # z OUT; a: (z) or (unless b), b: (a) is an odd loop, unsettled.
    ("premise", "z"), ("retract", "z"),
    ("derived", "a", [(["z"], [])]), ("derived", "b", [(["a"], [])]),
    ("justify", "a", [], ["b"]),
    # x: (z) OUT; y: (x, y) OUT. a: (y) and x: (unless a) close
    # x -> y -> a -> x, one component with a and b.
    ("derived", "x", [(["z"], [])]), ("derived", "y", [(["x"], [])]),
    ("justify", "y", ["x", "y"], []), ("unjustify", "y", 0),
    ("justify", "a", ["y"], []),
    ("justify", "x", [], ["a"]),
]


def test_a_component_joined_to_an_unsettled_one_is_marked_throughout():
    """x: (unless a) joins x and y to the unsettled component of a and b.
    Labelled from the definition the joined component has no consistent
    founded labelling (x IN brings y, a and b nowhere; x OUT makes a IN
    through unless b, b IN, a OUT): all four are OUT and marked."""
    problem = first_divergence(PARTLY_UNSETTLED, check_admissible)
    assert problem is None, problem
    net, _ = build(PARTLY_UNSETTLED)
    assert unsettled_nodes(net) == ["a", "b", "x", "y"]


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

# --- the promise, after every step ---------------------------------------


def test_every_value_follows_the_definition_after_every_step():
    """Acyclic networks: add, add-justification, remove-justification,
    retract and assert of premises, what-if."""
    for seed in SEEDS:
        ops = generate(random.Random(seed), N_OPS)
        if first_divergence(ops, check_definition):
            pytest.fail(report(seed, ops, check_definition))


def test_cyclic_networks_stay_admissible_after_every_step():
    """Justifications added later may name any node, as the API allows,
    so cycles form, through outlists too."""
    with_outlist_cycle = 0
    for seed in SEEDS:
        ops = generate(random.Random(seed), N_OPS, cyclic=True)
        _, model = build(ops)
        with_outlist_cycle += model.negative_cycle()
        if first_divergence(ops, check_admissible):
            pytest.fail(report(seed, ops, check_admissible))
    assert with_outlist_cycle > N_SEEDS // 10


def test_retract_and_assert_of_derived_nodes_follow_the_definition():
    """Acyclic networks, with retract and assert drawn from every node: a
    retracted node is OUT until asserted or given a new justification,
    an asserted derived node follows its justifications."""
    for seed in SEEDS:
        ops = generate(random.Random(seed), N_OPS, assert_derived=True, retract_derived=True)
        if first_divergence(ops, check_definition):
            pytest.fail(report(seed, ops, check_definition))


def test_cyclic_networks_with_derived_retract_and_assert_stay_admissible():
    """The cyclic family, with retract and assert drawn from every node."""
    for seed in SEEDS:
        ops = generate(random.Random(seed), N_OPS, cyclic=True,
                       assert_derived=True, retract_derived=True)
        if first_divergence(ops, check_admissible):
            pytest.fail(report(seed, ops, check_admissible))


def antecedent_cycle(model):
    """Nodes on a cycle of antecedent references."""
    edges = {n: {d for d, js in model.justs.items() for ants, _ in js if n in ants}
             for n in model.order}
    on_cycle = set()
    for start in model.order:
        seen, stack = set(), list(edges[start])
        while stack:
            cur = stack.pop()
            if cur == start:
                on_cycle.add(start)
                break
            if cur not in seen:
                seen.add(cur)
                stack.extend(edges[cur])
    return on_cycle


def lost_ground(model, values):
    """Whether an OUT node on a cycle of antecedent references, not
    retracted, would be held IN by the cycle's values alone: a cycle that
    lost its ground."""
    cycle = antecedent_cycle(model)
    return any(
        values[n] == "OUT" and n not in model.retracted and
        model.value(n, {**values, **{c: "IN" for c in cycle}}) == "IN"
        for n in cycle)


def test_cycles_through_antecedents_lose_their_ground_after_every_step():
    """Cycles through antecedents that rest on premises outside them, and
    retractions of those premises and of the cycle's own nodes: after every
    step each IN node is founded, so a cycle whose ground is taken away is
    OUT, and comes back IN when it is restored. The family must actually
    produce such a cycle losing its ground: counted on the final networks."""
    lost = 0
    for seed in SEEDS:
        ops = generate(random.Random(seed), N_OPS, cyclic=True, loops=True,
                       assert_derived=True, retract_derived=True)
        if first_divergence(ops, check_admissible):
            pytest.fail(report(seed, ops, check_admissible))
        net, model = build(ops)
        lost += lost_ground(model, actual(net))
    assert lost > N_SEEDS // 10, lost


def scratch_labelling(model):
    """The same final network built in one go: every node added in creation
    order with its final justifications, then the final retractions."""
    net = Network()
    for nid in model.order:
        js = model.justs[nid]
        net.add_node(nid, f"text of {nid}", justifications=[
            Justification(type="SL", antecedents=list(a), outlist=list(o)) for a, o in js
        ] or None)
    for nid in sorted(model.retracted):
        net.retract(nid)
    return actual(net)


def test_labelling_does_not_depend_on_the_history_of_operations():
    """Without an outlist reference on a cycle a network has exactly one
    admissible labelling, so the values a sequence of operations leaves
    equal those of the final network built from scratch. Seeds whose final
    network has an outlist reference on a cycle are skipped and counted."""
    compared = 0
    for seed in SEEDS:
        ops = generate(random.Random(seed), N_OPS, cyclic=True, loops=True,
                       assert_derived=True, retract_derived=True)
        net, model = build(ops)
        if model.negative_cycle():
            continue
        compared += 1
        assert actual(net) == scratch_labelling(model), f"seed {seed}: {ops}"
    assert compared > N_SEEDS // 2, compared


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


# --- minimal cases of defects found by the tests above --------------------


def test_propagation_reevaluates_a_node_whose_antecedent_changes_later():
    """p, q premises; b: p; a: b; x: (a) or (q unless p). Retract p, then
    assert p. Propagation reaches x from p before a is restored (a is two
    hops from p) and sets x OUT; x must be evaluated again once a is IN.
    The definition says x is IN (a is IN). Failed in every iteration order
    while propagation evaluated each node at most once per pass."""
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


def test_justification_added_to_a_retracted_node_keeps_it_consistent():
    """p premise; d: p. Retract d; add the justification (p) to d; retract
    p. add_justification set d IN and left its retraction mark, so
    propagation skipped d from then on and d stayed IN with every
    justification failing. Adding a justification now ends the retraction,
    so d follows p."""
    ops = [
        ("premise", "p"),
        ("derived", "d", [(["p"], [])]),
        ("retract", "d"),
        ("justify", "d", ["p"], []),
        ("retract", "p"),
    ]
    net, _ = build(ops)
    assert net.nodes["d"].truth_value == "OUT"


def test_asserting_a_derived_node_agrees_with_propagate():
    """p premise; d: p. Retract p (d OUT), then assert d. assert_node set d
    IN while its only justification failed, and recompute_all turned it
    OUT again, so the value depended on whether propagate had run. Assert
    now ends a retraction and leaves a derived node to its justifications."""
    net, _ = build([
        ("premise", "p"),
        ("derived", "d", [(["p"], [])]),
        ("retract", "p"),
        ("assert", "d"),
    ])
    asserted = net.nodes["d"].truth_value
    net.recompute_all()
    assert asserted == net.nodes["d"].truth_value


def test_values_left_by_a_cycle_through_an_outlist_settle_once_it_is_removed():
    """n3: (n1, n0 unless n2); n4: (n1 unless n3). Adding (n4) to n3 closes
    the cycle n3 -> n4 -> n3 through an outlist, which has no consistent
    value: both are left OUT and marked unsettled. Removing that
    justification leaves n3 OUT as it was; the mark makes the removal label
    the component again, so n4 comes IN."""
    net, model = build([
        ("premise", "n0"), ("premise", "n1"),
        ("derived", "n2", [(["n0", "n1"], []), (["n1"], [])]),
        ("derived", "n3", [(["n1", "n0"], ["n2"])]),
        ("derived", "n4", [(["n1"], ["n3"])]),
        ("justify", "n3", ["n4"], []),
    ])
    assert unsettled_nodes(net) == ["n3", "n4"]
    assert check_admissible(net, model) is None
    apply(net, model, ("unjustify", "n3", 1))
    assert unsettled_nodes(net) == []
    assert net.nodes["n4"].truth_value == "IN"
    assert check_admissible(net, model) is None


# --- the wider operation set ----------------------------------------------
#
# Supersession (plain and transitive), challenge and defence, conversion to a
# premise, nogoods with backtracking, references to nodes created later, a
# save and load between steps, and export with import. The model follows each
# operation's documented effect on justifications and retractions; after each
# step the test checks the network's justifications and retraction marks
# against the model, the values against the definition (check_admissible),
# and the list of changed nodes the operation returns.

WIDE_SHARE = 8  # the wider families run N_SEEDS // WIDE_SHARE seeds each (storage makes them slower)


class WideModel(Model):
    def __init__(self):
        super().__init__()
        self.supersedes = {}

    def has(self, *ids):
        return all(i in self.justs for i in ids)

    def value(self, nid, values):
        # a reference to a node that does not exist is OUT
        if nid in self.retracted:
            return "OUT"
        js = self.justs[nid]
        if not js:
            return "IN"
        for ants, outs in js:
            if all(a in self.justs and values.get(a) == "IN" for a in ants) and \
                    all(o not in self.justs or values.get(o) != "IN" for o in outs):
                return "IN"
        return "OUT"


def wide_generate(rng, n_ops, cyclic=False, forward=False):
    ops = []
    ids = []
    challenges = []
    counter = 0

    def refs(pool):
        k = rng.randint(1, min(3, len(pool)))
        r = rng.sample(pool, k)
        if forward and rng.random() < 0.3:
            r[0] = f"n{counter + rng.randint(1, 4)}"  # a node created later, or never
        n_out = rng.randint(0, k - 1) if rng.random() < 0.45 else 0
        if rng.random() < 0.1:
            n_out = k
        # CP justifications are evaluated as SL ones; the type is drawn to
        # check that nothing else in the path treats them differently.
        return list(r[n_out:]), list(r[:n_out]), "CP" if rng.random() < 0.2 else "SL"

    for _ in range(n_ops):
        counter += 1
        roll = rng.random()
        if not ids or roll < 0.15:
            ops.append(("premise", f"n{counter}"))
            ids.append(f"n{counter}")
        elif roll < 0.33:
            ops.append(("derived", f"n{counter}", [refs(ids) for _ in range(rng.randint(1, 3))]))
            ids.append(f"n{counter}")
        elif roll < 0.43:
            nid = rng.choice(ids)
            pool = ids if cyclic else ids[:ids.index(nid)]
            if pool:
                ants, outs, jtype = refs(pool)
                ops.append(("justify", nid, ants, outs, jtype))
        elif roll < 0.47:
            ops.append(("unjustify", rng.choice(ids), rng.randrange(8)))
        elif roll < 0.57:
            ops.append(("retract", rng.choice(ids)))
        elif roll < 0.66:
            ops.append(("assert", rng.choice(ids)))
        elif roll < 0.72 and len(ids) > 1:
            old, new = rng.sample(ids, 2)
            ops.append(("supersede", old, new, rng.random() < 0.3))
        elif roll < 0.77:
            ops.append(("challenge", rng.choice(ids), f"c{counter}"))
            challenges.append(f"c{counter}")
            ids.append(f"c{counter}")
        elif roll < 0.80 and challenges:
            ops.append(("defend", rng.choice(ids), rng.choice(challenges), f"d{counter}"))
            ids.append(f"d{counter}")
        elif roll < 0.84:
            ops.append(("convert", rng.choice(ids)))
        elif roll < 0.90:
            ops.append(("nogood", rng.sample(ids, min(len(ids), rng.randint(2, 3)))))
        elif roll < 0.95:
            ops.append(("reload",))
        elif roll < 0.97:
            ops.append(("roundtrip",))
        else:
            ops.append(("what_if", rng.choice(ids)))
    return ops


def wide_apply(state, model, op):
    """Apply op; returns (applied, changed list or None)."""
    net = state["net"]
    kind = op[0]
    sl = lambda a, o, t="SL": Justification(type=t, antecedents=list(a), outlist=list(o))  # noqa: E731
    if kind == "premise":
        if model.has(op[1]):
            return False, None
        net.add_node(op[1], "t")
        model.order.append(op[1])
        model.justs[op[1]] = []
        return True, None
    if kind == "derived":
        nid, js = op[1], op[2]
        if model.has(nid):
            return False, None
        net.add_node(nid, "t", justifications=[sl(a, o, t) for a, o, t in js])
        model.order.append(nid)
        model.justs[nid] = [(list(a), list(o)) for a, o, _ in js]
        return True, None
    if kind == "justify":
        nid, ants, outs, jtype = op[1:]
        if not model.has(nid):
            return False, None
        if nid in outs:
            with pytest.raises(ValueError):
                net.add_justification(nid, sl(ants, outs, jtype))
            return False, None
        r = net.add_justification(nid, sl(ants, outs, jtype))
        model.justs[nid].append((list(ants), list(outs)))
        model.retracted.discard(nid)
        return True, r["changed"]
    if kind == "unjustify":
        nid = op[1]
        if not model.has(nid) or len(model.justs[nid]) < 2:
            return False, None
        index = op[2] % len(model.justs[nid])
        r = net.remove_justification(nid, index)
        model.justs[nid].pop(index)
        return True, r["changed"]
    if kind in ("retract", "assert"):
        if not model.has(op[1]):
            return False, None
        if kind == "retract":
            changed = net.retract(op[1])
            model.retracted.add(op[1])
        else:
            changed = net.assert_node(op[1])
            model.retracted.discard(op[1])
        return True, changed
    if kind == "supersede":
        old, new, transitive = op[1:]
        if not model.has(old, new):
            return False, None
        r = net.supersede(old, new, transitive=transitive)
        targets, queue, seen = [old], [old], {old, new}
        while transitive and queue:
            for ancestor in model.supersedes.get(queue.pop(0), []):
                if ancestor not in seen:
                    seen.add(ancestor)
                    targets.append(ancestor)
                    queue.append(ancestor)
        for t in targets:
            if model.justs[t]:
                model.justs[t] = [(a, o if new in o else o + [new]) for a, o in model.justs[t]]
            else:
                model.justs[t] = [([], [new])]
        if old not in model.supersedes.setdefault(new, []):
            model.supersedes[new].append(old)
        return True, r["changed"]
    if kind == "challenge":
        target, cid = op[1:]
        if not model.has(target) or model.has(cid):
            return False, None
        r = net.challenge(target, "why", challenge_id=cid)
        model.order.append(cid)
        model.justs[cid] = []
        model.justs[target] = ([(a, o + [cid]) for a, o in model.justs[target]]
                               if model.justs[target] else [([], [cid])])
        return True, r["changed"]
    if kind == "defend":
        target, cid, did = op[1:]
        if not model.has(target, cid) or model.has(did):
            return False, None
        r = net.defend(target, cid, "because", defense_id=did)
        model.order.append(did)
        model.justs[did] = []
        model.justs[cid] = ([(a, o + [did]) for a, o in model.justs[cid]]
                            if model.justs[cid] else [([], [did])])
        return True, r["changed"]
    if kind == "convert":
        if not model.has(op[1]):
            return False, None
        r = net.convert_to_premise(op[1])
        model.justs[op[1]] = []
        model.retracted.discard(op[1])
        return True, r["changed"]
    if kind == "nogood":
        if not model.has(*op[1]):
            return False, None
        marked = {n for n, x in net.nodes.items() if x.metadata.get("_retracted")}
        changed = net.add_nogood(list(op[1]))
        model.retracted |= {n for n, x in net.nodes.items() if x.metadata.get("_retracted")} - marked
        return True, changed
    if kind == "reload":
        state["files"] += 1
        path = state["dir"] / f"store{state['files']}.db"
        store = Storage(path)
        store.save(net)
        store.close()
        store = Storage(path)
        loaded = store.load()
        store.close()
        assert actual(loaded) == actual(net), "save and load changed a value"
        state["net"] = loaded
        return True, None
    if kind == "roundtrip":
        state["files"] += 1
        src = str(state["dir"] / f"src{state['files']}.db")
        dst = str(state["dir"] / f"dst{state['files']}.db")
        js = state["dir"] / f"export{state['files']}.json"
        store = Storage(src)
        store.save(net)
        store.close()
        js.write_text(json.dumps(api.export_network(db_path=src)))
        api.import_json(str(js), db_path=dst)
        store = Storage(dst)
        back = store.load()
        store.close()
        assert set(back.nodes) == set(net.nodes), "import lost nodes"
        marks = lambda n: {i: bool(x.metadata.get("_retracted")) for i, x in n.nodes.items()}  # noqa: E731
        assert marks(back) == marks(net), "export and import changed a retraction mark"
        assert actual(back) == actual(net), "export and import changed a value"
        problem = check_admissible(back, model)
        assert problem is None, f"imported network: {problem}"
        return True, None
    if kind == "what_if":
        if not model.has(op[1]):
            return False, None
        problem = copy_problem(net, op[1])
        assert problem is None, problem
        return True, None
    raise ValueError(kind)


def wide_divergence(ops, tmp_dir):
    state = {"net": Network(), "dir": tmp_dir, "files": 0}
    model = WideModel()
    for step, op in enumerate(ops):
        before = actual(state["net"])
        applied, changed = wide_apply(state, model, op)
        if not applied:
            continue
        net = state["net"]
        for n in model.order:
            got = [(list(j.antecedents), list(j.outlist)) for j in net.nodes[n].justifications]
            if got != [(list(a), list(o)) for a, o in model.justs[n]]:
                return step, f"justifications of {n}: {got} != {model.justs[n]}"
            if bool(net.nodes[n].metadata.get("_retracted")) != (n in model.retracted):
                return step, f"retraction mark of {n}"
        problem = check_admissible(net, model)
        if problem:
            return step, problem
        if changed is not None:
            moved = {n for n, v in actual(net).items() if n in before and before[n] != v}
            if set(changed) != moved or len(changed) != len(set(changed)):
                return step, f"changed list {changed}, values that changed {sorted(moved)}"
    return None


def wide_check(variant, tmp_path):
    for seed in range(N_SEEDS // WIDE_SHARE):
        ops = wide_generate(random.Random(seed), N_OPS, **variant)
        tmp_dir = tmp_path / f"seed{seed}"
        tmp_dir.mkdir()
        if wide_divergence(ops, tmp_dir):
            ops = list(ops)
            shrunk = True
            while shrunk:
                shrunk = False
                for i in range(len(ops)):
                    trial = ops[:i] + ops[i + 1:]
                    trial_dir = tmp_path / f"seed{seed}-{len(ops)}-{i}"
                    trial_dir.mkdir()
                    if wide_divergence(trial, trial_dir):
                        ops, shrunk = trial, True
                        break
            final_dir = tmp_path / f"seed{seed}-final"
            final_dir.mkdir()
            lines = [f"seed {seed}: {wide_divergence(ops, final_dir)}"] + [f"  {op}" for op in ops]
            pytest.fail("\n".join(lines))


def test_wider_operations_keep_the_definition(tmp_path):
    wide_check({}, tmp_path)


def test_wider_operations_on_cyclic_networks_keep_the_definition(tmp_path):
    wide_check({"cyclic": True}, tmp_path)


def test_references_to_nodes_created_later_are_evaluated(tmp_path):
    wide_check({"forward": True}, tmp_path)


# --- components near the search bound --------------------------------------
#
# p; z: (p) or (y1 .. yk unless a); each y: (unless z); w: (z); a: (unless w).
# One component of k + 3 nodes through outlists. Whatever is retracted among
# p, z, w and the y nodes (a never is), a labelling exists: z follows p (or is
# OUT), the y nodes the opposite, w follows z, a the opposite. The network must
# find one after every step, with nothing left unsettled or undecided.


def test_components_near_the_search_bound_are_labelled():
    sl = lambda ants, outs=(): Justification(type="SL", antecedents=list(ants), outlist=list(outs))  # noqa: E731
    for seed in range(N_SEEDS // WIDE_SHARE):
        rng = random.Random(seed)
        k = rng.randint(8, 24)
        net = Network()
        net.add_node("p", "t")
        net.add_node("z", "t", justifications=[sl(["p"])])
        ys = [f"y{i:02d}" for i in range(k)]
        for y in ys:
            net.add_node(y, "t", justifications=[sl([], ["z"])])
        net.add_node("w", "t", justifications=[sl(["z"])])
        net.add_node("a", "t", justifications=[sl([], ["w"])])
        net.add_justification("z", sl(ys, ["a"]))
        model = WideModel()
        for n in net.nodes:
            model.order.append(n)
            model.justs[n] = [(list(j.antecedents), list(j.outlist)) for j in net.nodes[n].justifications]
        steps = []
        for _ in range(12):
            target = rng.choice(["p", "z", "w"] + ys)
            if rng.random() < 0.5:
                net.retract(target)
                model.retracted.add(target)
                steps.append(("retract", target))
            else:
                net.assert_node(target)
                model.retracted.discard(target)
                steps.append(("assert", target))
            problem = check_admissible(net, model)
            if not problem and (net.unsettled or net.undecided):
                problem = f"reported {net.unsettled} {net.undecided} though a labelling exists"
            assert problem is None, f"seed {seed}, k {k}, steps {steps}: {problem}"
