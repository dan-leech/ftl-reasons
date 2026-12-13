"""Randomised check of the PostgreSQL backend against the definition.

The operation sequences of tests/test_propagation_property.py are driven
through PgApi, and after every step each node's value is compared with the
definition recomputed by that file's models: a node with no justification
is IN unless retracted; a derived node that is not retracted is IN where
some justification has all antecedents IN and every outlist node OUT. In
cyclic networks every value must be consistent, a fixed point of the
definition, and founded, every IN node held by a chain of valid
justifications down to IN premises (that file's check_admissible), except
nodes marked unsettled, which must be OUT and have no consistent founded
labelling. Where no cycle passes through an outlist that labelling is the
only admissible one, and the values are also compared with the in-memory
network fed the same operations. The family of cycles through
antecedents that lose their ground (generate with loops) also compares
the values a sequence leaves with the final network built from scratch.

The wider families add supersession, challenge and defence, nogoods, CP
justifications, conversion to a premise and export and import, through
that file's wide_apply on an adapter that forwards each call to PgApi.
Left out, as the PostgreSQL API does not support them: a justification
with no antecedents (`unless` only), transitive supersession, references to
nodes created later, and save and load (there is no load).

Each sequence runs in its own domain. REASONS_PG_PROPERTY_SEEDS sets the
number of seeds of each family (default 25), REASONS_PG_DETERMINISM_SEEDS
those of the comparison of two interpreters (default 10).
"""

import json
import os
import random
import subprocess
import sys
import uuid
from contextlib import contextmanager

import pytest

from reasons import Justification, Node
from reasons.network import Network
from tests.conftest import skip_no_pg
from tests.test_propagation_property import (
    N_OPS, Model, WideModel, actual, apply, check_admissible, generate, lost_ground,
    scratch_labelling, wide_apply, wide_generate,
)

pytestmark = [pytest.mark.pg, skip_no_pg]

N_SEEDS = int(os.environ.get("REASONS_PG_PROPERTY_SEEDS", "25"))


@pytest.fixture
def pg_conn():
    import psycopg

    conn = psycopg.connect(os.environ["DATABASE_URL"], autocommit=False)
    yield conn
    conn.close()


@contextmanager
def fresh_domain(conn):
    from reasons.pg import PgApi

    domain_id = str(uuid.uuid4())
    api = PgApi(conn, domain_id)
    api.init_db()
    try:
        yield api
    finally:
        conn.rollback()
        with conn.cursor() as cur:
            for table in ("rms_propagation_log", "rms_justifications",
                          "rms_nogoods", "rms_network_meta", "rms_nodes"):
                cur.execute(f"DELETE FROM {table} WHERE domain_id = %s", (domain_id,))
        conn.commit()


class Snapshot:
    """The nodes of a domain as Node objects, for the checks of the
    in-memory property test."""

    def __init__(self, api):
        with api.conn.cursor() as cur:
            cur.execute("SELECT id, truth_value, metadata FROM rms_nodes WHERE domain_id = %s",
                        (api.domain_id,))
            self.nodes = {nid: Node(id=nid, text="", truth_value=tv, metadata=meta or {})
                          for nid, tv, meta in cur.fetchall()}
            cur.execute(
                "SELECT node_id, type, antecedents, outlist FROM rms_justifications "
                "WHERE domain_id = %s ORDER BY id", (api.domain_id,))
            for nid, jtype, ants, outs in cur.fetchall():
                self.nodes[nid].justifications.append(
                    Justification(type=jtype, antecedents=list(ants), outlist=list(outs)))
        api.conn.commit()


class PgNet:
    """The calls wide_apply makes on a Network, forwarded to PgApi."""

    def __init__(self, api):
        self.api = api

    @property
    def nodes(self):
        return Snapshot(self.api).nodes

    @staticmethod
    def _args(j):
        refs = ",".join(j.antecedents)
        return {"sl": refs} if j.type == "SL" else {"cp": refs}

    def add_node(self, nid, text, justifications=None):
        first, *rest = justifications or [None]
        if first is None:
            return self.api.add_node(nid, text)
        self.api.add_node(nid, text, unless=",".join(first.outlist), **self._args(first))
        for j in rest:
            self.api.add_justification(nid, unless=",".join(j.outlist), **self._args(j))

    def add_justification(self, nid, j):
        return self.api.add_justification(nid, unless=",".join(j.outlist), **self._args(j))

    def remove_justification(self, nid, index):
        return self.api.remove_justification(nid, index)

    def retract(self, nid):
        return self.api.retract_node(nid)["changed"]

    def assert_node(self, nid):
        return self.api.assert_node(nid)["changed"]

    def supersede(self, old, new, transitive=False):
        assert not transitive
        return self.api.supersede(old, new)

    def challenge(self, target, reason, challenge_id):
        return self.api.challenge(target, reason, challenge_id=challenge_id)

    def defend(self, target, challenge_id, reason, defense_id):
        return self.api.defend(target, challenge_id, reason, defense_id=defense_id)

    def convert_to_premise(self, nid):
        return self.api.convert_to_premise(nid)

    def add_nogood(self, node_ids):
        return self.api.add_nogood(node_ids)["changed"]


def pg_values(api):
    return actual(Snapshot(api))


def apply_pg(api, model, op):
    """Apply op to PgApi; the in-memory apply has already updated model."""
    kind, nid = op[0], op[1]
    net = PgNet(api)
    if kind == "premise":
        api.add_node(nid, f"text of {nid}")
    elif kind == "derived":
        net.add_node(nid, f"text of {nid}", [
            Justification(type="SL", antecedents=list(a), outlist=list(o)) for a, o in op[2]])
    elif kind == "justify":
        api.add_justification(nid, sl=",".join(op[2]), unless=",".join(op[3]))
    elif kind == "unjustify":
        api.remove_justification(nid, op[2] % (len(model.justs[nid]) + 1))
    elif kind == "retract":
        api.retract_node(nid)
    elif kind == "assert":
        api.assert_node(nid)
    elif kind == "what_if":
        what_if_leaves_values(api, nid)


def what_if_leaves_values(api, nid):
    before = pg_values(api)
    api.what_if_retract(nid)
    assert pg_values(api) == before, "what-if changed the network it was asked about"


def check(api, net, model, cyclic):
    """The first problem with the values the domain holds, or None. In a
    cyclic network they must be admissible (check_admissible); where no
    cycle passes through an outlist that is the only admissible labelling,
    so the in-memory network fed the same operations must hold the same
    values. In an acyclic network they must equal the definition evaluated
    in creation order, and so must the in-memory values."""
    snapshot = Snapshot(api)
    got = actual(snapshot)
    memory = actual(net)
    if cyclic:
        problem = check_admissible(snapshot, model)
        if problem or got == memory or model.negative_cycle():
            return problem
        return "the one admissible labelling differs (postgresql/in-memory): " + ", ".join(
            f"{nid}={got.get(nid)}/{memory.get(nid)}" for nid in sorted(model.order)
            if got.get(nid) != memory.get(nid))
    expected = model.truth_acyclic()
    wrong = {nid: (got.get(nid), want, memory.get(nid))
             for nid, want in expected.items()
             if got.get(nid) != want or memory.get(nid) != want}
    if wrong:
        return "truth values (postgresql/definition/in-memory): " + ", ".join(
            f"{nid}={g}/{w}/{m}" for nid, (g, w, m) in sorted(wrong.items()))
    return None


def replay(conn, ops, cyclic):
    """Replay ops on a fresh domain and on the in-memory network. Returns
    the (step, message) of the first failed check, or None, with the
    values the domain holds at the end (None after a failed check) and the
    model."""
    net, model = Network(), Model()
    with fresh_domain(conn) as api:
        for step, op in enumerate(ops):
            if op[0] == "justify" and op[1] in op[3] and model.has(op[1], *op[2], *op[3]) \
                    and model.justs[op[1]]:
                with pytest.raises(ValueError, match="own justification"):
                    api.add_justification(op[1], sl=",".join(op[2]), unless=",".join(op[3]))
                api.conn.rollback()
            if not apply(net, model, op):
                continue
            apply_pg(api, model, op)
            problem = check(api, net, model, cyclic)
            if problem:
                return (step, problem), None, model
        return None, pg_values(api), model


def fail_with(seed, step, problem, ops):
    lines = [f"seed {seed}, step {step}: {problem}", "operations up to that step:"]
    lines += [f"  {op}" for op in ops[:step + 1]]
    pytest.fail("\n".join(lines))


def run_family(conn, **kinds):
    """Replay the family's sequences, failing at the first failed check;
    yields (seed, ops, the values left, model) for each sequence."""
    for seed in range(N_SEEDS):
        ops = generate(random.Random(seed), N_OPS, **kinds)
        found, values, model = replay(conn, ops, kinds.get("cyclic", False))
        if found:
            fail_with(seed, *found, ops)
        yield seed, ops, values, model


def test_every_value_follows_the_definition_after_every_step(pg_conn):
    for _ in run_family(pg_conn):
        pass


def test_retract_and_assert_of_derived_nodes_follow_the_definition(pg_conn):
    for _ in run_family(pg_conn, assert_derived=True, retract_derived=True):
        pass


def test_cyclic_networks_stay_admissible_after_every_step(pg_conn):
    for _ in run_family(pg_conn, cyclic=True):
        pass


def test_cyclic_networks_with_derived_retract_and_assert_stay_admissible(pg_conn):
    for _ in run_family(pg_conn, cyclic=True, assert_derived=True, retract_derived=True):
        pass


def test_cycles_through_antecedents_lose_their_ground_after_every_step(pg_conn):
    """The in-memory family of the same name (generate with loops): cycles
    through antecedents resting on premises outside them, and retractions
    of those premises and of the cycle's nodes; after every step each IN
    node is founded. The family must produce a cycle that lost its ground,
    counted on the final stores."""
    count = sum(lost_ground(model, values) for _, _, values, model in run_family(
        pg_conn, cyclic=True, loops=True, assert_derived=True, retract_derived=True))
    assert count > N_SEEDS // 10, count


def test_labelling_does_not_depend_on_the_history_of_operations(pg_conn):
    """As the in-memory test of the same name: without an outlist reference
    on a cycle the values a sequence leaves in the domain equal those of
    the final network built from scratch in memory. Seeds whose final
    network has an outlist reference on a cycle are skipped and counted."""
    compared = 0
    for seed, ops, values, model in run_family(
            pg_conn, cyclic=True, loops=True, assert_derived=True, retract_derived=True):
        if model.negative_cycle():
            continue
        compared += 1
        assert values == scratch_labelling(model), f"seed {seed}: {ops}"
    assert compared > N_SEEDS // 2, compared


# --- the wider operations ----------------------------------------------------


def supported(ops):
    """The operations as the PostgreSQL API can state them: a reference
    must name a node that exists (wide_generate also names nodes whose
    creation was dropped here or refused), a justification needs an
    antecedent, supersession is not transitive, and there is no reload."""
    created = set()
    kept = []
    for op in ops:
        kind = op[0]
        if kind == "reload":
            continue
        if kind == "derived":
            if any(not a or not created.issuperset((*a, *o)) for a, o, _ in op[2]):
                continue
            created.add(op[1])
        elif kind == "justify":
            if not op[2] or not created.issuperset((*op[2], *op[3])):
                continue
        elif kind == "premise":
            created.add(op[1])
        elif kind == "challenge":
            if op[1] in created and op[2] not in created:
                created.add(op[2])
        elif kind == "defend":
            if {op[1], op[2]} <= created and op[3] not in created:
                created.add(op[3])
        elif kind == "supersede":
            op = op[:3] + (False,)
        kept.append(op)
    return kept


def roundtrip(conn, api, model):
    """Export, import into a new domain, check what comes back."""
    data = api.export_network()
    net_values = Snapshot(api)
    with fresh_domain(conn) as back_api:
        back_api.import_json(data)
        back = Snapshot(back_api)
    if set(back.nodes) != set(net_values.nodes):
        return "import lost nodes"
    marks = lambda n: {i: bool(x.metadata.get("_retracted")) for i, x in n.nodes.items()}  # noqa: E731
    if marks(back) != marks(net_values):
        return "export and import changed a retraction mark"
    if actual(back) != actual(net_values):
        return "export and import changed a value"
    problem = check_admissible(back, model)
    if problem:
        return f"imported network: {problem}"
    return None


def wide_divergence(conn, ops):
    model = WideModel()
    with fresh_domain(conn) as api:
        state = {"net": PgNet(api)}
        for step, op in enumerate(ops):
            if op[0] == "roundtrip":
                problem = roundtrip(conn, api, model)
                if problem:
                    return step, problem
                continue
            if op[0] == "what_if":
                if model.has(op[1]):
                    what_if_leaves_values(api, op[1])
                continue
            before = pg_values(api)
            applied, changed = wide_apply(state, model, op)
            api.conn.rollback()  # a refused call leaves its transaction open
            if not applied:
                continue
            snapshot = Snapshot(api)
            for n in model.order:
                got = [(list(j.antecedents), list(j.outlist)) for j in snapshot.nodes[n].justifications]
                if got != [(list(a), list(o)) for a, o in model.justs[n]]:
                    return step, f"justifications of {n}: {got} != {model.justs[n]}"
                if bool(snapshot.nodes[n].metadata.get("_retracted")) != (n in model.retracted):
                    return step, f"retraction mark of {n}"
            problem = check_admissible(snapshot, model)
            if problem:
                return step, problem
            if changed is not None:
                moved = {n for n, v in actual(snapshot).items() if n in before and before[n] != v}
                if set(changed) != moved or len(changed) != len(set(changed)):
                    return step, f"changed list {changed}, values that changed {sorted(moved)}"
    return None


def wide_family(conn, **variant):
    for seed in range(N_SEEDS):
        ops = supported(wide_generate(random.Random(seed), N_OPS, **variant))
        found = wide_divergence(conn, ops)
        if found:
            fail_with(seed, *found, ops)


def test_wider_operations_keep_the_definition(pg_conn):
    wide_family(pg_conn)


def test_wider_operations_on_cyclic_networks_keep_the_definition(pg_conn):
    wide_family(pg_conn, cyclic=True)


# --- the same operations under two hash seeds --------------------------------
#
# As tests/test_determinism.py for the in-memory network: which labelling a
# cycle through an outlist gets must not depend on the iteration order of a
# set of strings. The same sequences run through PgApi in two interpreters,
# under PYTHONHASHSEED 0 and 1, and the stores are compared after every step.


def _store_state(api, result=None):
    snapshot = Snapshot(api)
    nodes = sorted((n, x.truth_value, bool(x.metadata.get("_retracted")),
                    bool(x.metadata.get("_unsettled"))) for n, x in snapshot.nodes.items())
    reports = [result.get(k, []) for k in ("unsettled", "undecided")] if isinstance(result, dict) else []
    return [nodes, reports]


def _replay_trace(api, trace):
    states = []
    for op in trace:
        kind, result = op[0], None
        try:
            if kind == "add":
                result = api.add_node(op[1], op[1], sl=",".join(op[2]), unless=",".join(op[3])) \
                    if op[2] else api.add_node(op[1], op[1])
            elif kind == "addj":
                result = api.add_justification(op[1], sl=",".join(op[2]), unless=",".join(op[3]))
            elif kind == "retract":
                result = api.retract_node(op[1])
            elif kind == "assert":
                result = api.assert_node(op[1])
            elif kind == "rmj":
                result = api.remove_justification(op[1], op[2])
            elif kind == "convert":
                result = api.convert_to_premise(op[1])
            elif kind == "supersede":
                result = api.supersede(op[1], op[2])
            elif kind == "challenge":
                result = api.challenge(op[1], "why", challenge_id=op[2])
            elif kind == "propagate":
                result = api.propagate()
        except (ValueError, KeyError, IndexError):
            api.conn.rollback()
        states.append(_store_state(api, result))
    return states


def _replay_generated(api, seed, cyclic):
    ops = [op for op in supported(wide_generate(random.Random(seed), N_OPS, cyclic=cyclic))
           if op[0] not in ("roundtrip", "what_if")]
    state, model, states = {"net": PgNet(api)}, WideModel(), []
    for op in ops:
        applied, _ = wide_apply(state, model, op)
        api.conn.rollback()
        if applied:
            states.append(_store_state(api))
    return states


def _dump(n_seeds):
    import psycopg

    from tests.test_determinism import TRACES

    conn = psycopg.connect(os.environ["DATABASE_URL"], autocommit=False)
    out = {}
    for i, trace in enumerate(TRACES):
        with fresh_domain(conn) as api:
            out[f"trace{i}"] = _replay_trace(api, trace)
    for seed in range(n_seeds):
        for cyclic in (False, True):
            with fresh_domain(conn) as api:
                out[f"seed{seed}{'c' if cyclic else ''}"] = _replay_generated(api, seed, cyclic)
    conn.close()
    return out


def test_same_operations_give_the_same_stores_under_two_hash_seeds():
    n_seeds = os.environ.get("REASONS_PG_DETERMINISM_SEEDS", "10")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    outputs = []
    for hash_seed in ("0", "1"):
        env = dict(os.environ, PYTHONHASHSEED=hash_seed, PYTHONPATH=root)
        done = subprocess.run([sys.executable, os.path.abspath(__file__), n_seeds],
                              capture_output=True, text=True, env=env, cwd=root, check=True)
        outputs.append(json.loads(done.stdout))
    first, second = outputs
    assert first.keys() == second.keys()
    differ = [key for key in first if first[key] != second[key]]
    assert not differ, f"stores differ between hash seeds 0 and 1 in {len(differ)} sequences, e.g. {differ[:5]}"


if __name__ == "__main__":
    print(json.dumps(_dump(int(sys.argv[1]))))
