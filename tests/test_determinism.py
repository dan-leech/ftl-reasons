"""Law: the same operations give the same values in every process.

Which of several consistent labellings a cycle through an outlist gets, and
which premise backtracking retracts, must not depend on the order in which
Python iterates a set of strings, which changes with PYTHONHASHSEED. The test
replays the same operation sequences in two interpreters, under hash seeds 0
and 1, and compares after every step each node's value, its retraction and
unsettled marks, and the unsettled and undecided reports.

The sequences: two traces of operations found by an independent read, where
the labelling differed between hash seeds, and REASONS_DETERMINISM_SEEDS
(default 1000) sequences of the property test's wider generator, plain and
cyclic, without the storage operations.
"""

import json
import os
import random
import subprocess
import sys

from reasons import Justification
from reasons.network import Network

# Operations: ("add", id, antecedents, outlist) adds a premise when antecedents
# is empty, ("addj", id, antecedents, outlist), ("retract", id), ("assert", id),
# ("rmj", id, index), ("convert", id), ("supersede", old, new),
# ("challenge", target, id), ("propagate",).
TRACES = [
    [
        ('add', 'n1', [], []),
        ('add', 'n2', ['n1'], []),
        ('add', 'n3', [], []),
        ('propagate',),
        ('propagate',),
        ('retract', 'n2'),
        ('add', 'n4', [], []),
        ('add', 'n5', [], []),
        ('addj', 'n1', ['n2'], ['n5']),
        ('retract', 'n5'),
        ('assert', 'n3'),
        ('addj', 'n2', ['n3'], ['n2']),
        ('assert', 'n1'),
        ('assert', 'n3'),
        ('add', 'n6', ['n2'], []),
        ('convert', 'n5'),
        ('challenge', 'n4', 'c16'),
        ('add', 'n7', ['n5', 'n3'], []),
        ('add', 'n8', ['n5'], ['n6']),
        ('addj', 'n2', ['n7'], ['n1']),
        ('addj', 'c16', ['n4', 'c16'], ['n7']),
        ('assert', 'n2'),
        ('addj', 'n1', ['c16'], ['n6', 'n8']),
        ('challenge', 'n7', 'c23'),
        ('assert', 'c16'),
        ('assert', 'n6'),
        ('addj', 'n2', ['n5', 'c23'], ['n6']),
        ('add', 'n9', [], []),
        ('retract', 'n7'),
        ('addj', 'n9', ['n7'], ['n4', 'n2']),
        ('assert', 'n1'),
        ('rmj', 'n7', 0),
        ('rmj', 'c23', 0),
        ('propagate',),
        ('challenge', 'c23', 'c34'),
        ('add', 'n10', ['n6'], []),
        ('add', 'n11', [], []),
        ('addj', 'n4', ['n10'], ['c23']),
        ('assert', 'n1'),
        ('add', 'n12', ['n5'], []),
        ('addj', 'n3', ['c16', 'n11'], []),
        ('assert', 'n1'),
        ('addj', 'n10', ['n8', 'n10'], []),
        ('convert', 'n1'),
        ('add', 'n13', [], []),
        ('addj', 'n11', ['c16', 'n2'], []),
        ('add', 'n14', [], []),
        ('assert', 'c34'),
        ('challenge', 'n2', 'c48'),
    ],
    [
        ('add', 'n1', [], []),
        ('add', 'n2', [], []),
        ('add', 'n3', ['n1'], ['n2']),
        ('addj', 'n1', ['n1', 'n2'], ['n3']),
        ('addj', 'n3', ['n3'], []),
        ('addj', 'n3', ['n2'], []),
        ('retract', 'n3'),
        ('addj', 'n2', ['n1'], []),
        ('addj', 'n1', ['n2'], []),
        ('retract', 'n2'),
        ('assert', 'n3'),
        ('add', 'n4', ['n2', 'n1'], []),
        ('convert', 'n4'),
        ('supersede', 'n2', 'n1'),
        ('retract', 'n4'),
        ('addj', 'n1', ['n1', 'n3'], ['n4']),
        ('add', 'n5', [], []),
        ('addj', 'n3', ['n4'], ['n5']),
        ('propagate',),
        ('supersede', 'n1', 'n3'),
        ('challenge', 'n1', 'c20'),
        ('rmj', 'n1', 0),
        ('challenge', 'n5', 'c22'),
        ('rmj', 'c20', 0),
        ('rmj', 'n3', 3),
        ('challenge', 'n2', 'c25'),
        ('addj', 'c22', ['n3'], ['c20']),
        ('challenge', 'c20', 'c27'),
        ('addj', 'n3', ['c20'], ['n1', 'n2']),
        ('assert', 'n4'),
        ('rmj', 'n2', 0),
        ('add', 'n6', [], []),
        ('propagate',),
        ('propagate',),
        ('assert', 'n4'),
        ('addj', 'n2', ['n2', 'n5'], []),
        ('assert', 'c20'),
        ('supersede', 'n3', 'n1'),
        ('add', 'n7', ['n5', 'n4'], []),
        ('supersede', 'n1', 'n7'),
        ('retract', 'n7'),
        ('add', 'n8', ['n3'], ['c27']),
        ('add', 'n9', ['n2'], ['n4']),
        ('rmj', 'n5', 0),
        ('addj', 'n9', ['c22'], ['n1', 'n7']),
        ('supersede', 'c25', 'n2'),
        ('add', 'n10', [], []),
        ('convert', 'n2'),
    ],
]


def state(net):
    return [
        sorted((n, x.truth_value, bool(x.metadata.get("_retracted")),
                bool(x.metadata.get("_unsettled"))) for n, x in net.nodes.items()),
        net.unsettled, net.undecided,
    ]


def replay_trace(trace):
    net, states = Network(), []
    sl = lambda a, o: Justification(type="SL", antecedents=list(a), outlist=list(o))  # noqa: E731
    for op in trace:
        try:
            if op[0] == "add":
                net.add_node(op[1], op[1], justifications=[sl(op[2], op[3])] if op[2] else [])
            elif op[0] == "addj":
                net.add_justification(op[1], sl(op[2], op[3]))
            elif op[0] == "retract":
                net.retract(op[1])
            elif op[0] == "assert":
                net.assert_node(op[1])
            elif op[0] == "rmj":
                net.remove_justification(op[1], op[2])
            elif op[0] == "convert":
                net.convert_to_premise(op[1])
            elif op[0] == "supersede":
                net.supersede(op[1], op[2])
            elif op[0] == "challenge":
                net.challenge(op[1], "why", challenge_id=op[2])
            elif op[0] == "propagate":
                net.recompute_all()
        except (ValueError, KeyError, IndexError):
            pass
        states.append(state(net))
    return states


def replay_generated(seed, cyclic):
    from test_propagation_property import WideModel, wide_apply, wide_generate
    ops = [op for op in wide_generate(random.Random(seed), 40, cyclic=cyclic)
           if op[0] not in ("reload", "roundtrip")]
    run = {"net": Network(), "dir": None, "files": 0}
    model, states = WideModel(), []
    for op in ops:
        if wide_apply(run, model, op)[0]:
            states.append(state(run["net"]))
    return states


def dump(n_seeds):
    out = {f"trace{i}": replay_trace(t) for i, t in enumerate(TRACES)}
    for seed in range(n_seeds):
        for cyclic in (False, True):
            out[f"seed{seed}{'c' if cyclic else ''}"] = replay_generated(seed, cyclic)
    return out


def test_same_operations_give_the_same_values_under_two_hash_seeds():
    n_seeds = os.environ.get("REASONS_DETERMINISM_SEEDS", "1000")
    here = os.path.dirname(os.path.abspath(__file__))
    outputs = []
    for hash_seed in ("0", "1"):
        env = dict(os.environ, PYTHONHASHSEED=hash_seed)
        done = subprocess.run([sys.executable, os.path.abspath(__file__), n_seeds],
                              capture_output=True, text=True, env=env, cwd=here, check=True)
        outputs.append(json.loads(done.stdout))
    first, second = outputs
    assert first.keys() == second.keys()
    differ = [key for key in first if first[key] != second[key]]
    assert not differ, f"values differ between hash seeds 0 and 1 in {len(differ)} sequences, e.g. {differ[:5]}"


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    print(json.dumps(dump(int(sys.argv[1]))))
