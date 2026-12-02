"""Randomised sequences of the tool's own commands, run through the api.

Each sequence drives one store on disk with the commands a user runs:
adding premises and derived nodes (also naming nodes created later),
adding and removing justifications, retract, assert, convert-to-premise,
supersede, challenge, defend, defeat, sync-agent, merge of an edited
export, export and import into a new store. The properties below are
checked on what the commands leave behind.

Only the standard library is used: random with fixed seeds. A failure
prints its seed and the operation list. REASONS_SEQUENCE_SEEDS sets the
number of seeds, e.g. REASONS_SEQUENCE_SEEDS=2000 for a long run.
"""

import json
import os
import random
import shutil

import pytest

from reasons import api
from reasons.storage import Storage

N_SEEDS = int(os.environ.get("REASONS_SEQUENCE_SEEDS", "40"))
N_OPS = 40
AGENT = "ag"
STRATEGIES = ("ours", "theirs", "newest", "interactive")

ALL_KINDS = {
    "premise": 12, "derived": 16, "justify": 6, "unjustify": 2, "retract": 7,
    "assert": 7, "convert": 1, "supersede": 4, "challenge": 4, "defend": 3,
    "defeat": 2, "export": 2, "merge": 8, "sync": 8, "import": 3,
}


def load(db):
    api.clear_network_cache(db)
    store = Storage(db)
    net = store.load()
    store.close()
    return net


def write_json(path, data):
    with open(path, "w") as f:
        json.dump(data, f)
    return str(path)


class Sequence:
    """One store driven by random commands; records the operations."""

    def __init__(self, workdir, rng, kinds=None, db=None, counter=0):
        self.dir = workdir
        os.makedirs(workdir, exist_ok=True)
        self.rng = rng
        self.k = 0
        self.counter = counter
        self.kinds = dict(ALL_KINDS if kinds is None else kinds)
        if db is None:
            db = self.path("store.db")
            api.init_db(db_path=db)
        self.db = db
        self.agent = {}  # the agent's own network: claim id -> node dict
        self.ops = []

    def path(self, name):
        self.k += 1
        return os.path.join(self.dir, f"{self.k:04d}_{name}")

    def fresh(self):
        self.counter += 1
        return f"n{self.counter}"

    def ids(self):
        return sorted(load(self.db).nodes)

    # --- one random step -------------------------------------------------

    def step(self):
        op = self.draw()
        self.ops.append(op)
        return op, self.run(op)

    def draw(self):
        rng = self.rng
        ids = self.ids()
        names = sorted(self.kinds)
        kind = rng.choices(names, [self.kinds[n] for n in names])[0]

        def some(k, pool=None):
            pool = ids if pool is None else pool
            return rng.sample(pool, min(k, len(pool))) if pool else []

        if kind == "premise" or not ids:
            return {"op": "premise", "id": self.fresh(), "text": f"p{rng.randrange(10**6)}"}
        if kind == "derived":
            nid = self.fresh()
            ants = some(rng.randint(1, 2))
            outs = some(1) if rng.random() < 0.35 else []
            if rng.random() < 0.25:  # a node not created yet
                later = rng.choice([f"n{self.counter + rng.randint(1, 3)}",
                                    f"challenge-{rng.choice(ids)}",
                                    f"{AGENT}:c{rng.randint(0, 5)}"])
                (outs if rng.random() < 0.5 else ants).append(later)
            ants = [a for a in dict.fromkeys(ants) if a != nid]
            outs = [o for o in dict.fromkeys(outs) if o != nid and o not in ants]
            return {"op": "derived", "id": nid, "text": f"d{rng.randrange(10**6)}",
                    "sl": ants, "unless": outs}
        if kind == "justify":
            nid = rng.choice(ids)
            ants = [a for a in some(rng.randint(1, 2)) if a != nid]
            outs = [o for o in (some(1) if rng.random() < 0.3 else []) if o != nid and o not in ants]
            return {"op": "justify", "id": nid, "sl": ants, "unless": outs}
        if kind in ("retract", "assert", "convert"):
            return {"op": kind, "id": rng.choice(ids)}
        if kind == "unjustify":
            return {"op": kind, "id": rng.choice(ids), "index": rng.randint(0, 2)}
        if kind == "supersede":
            if len(ids) < 2:
                return {"op": "export"}
            old, new = rng.sample(ids, 2)
            return {"op": kind, "old": old, "new": new, "transitive": rng.random() < 0.5}
        if kind == "challenge":
            return {"op": kind, "id": rng.choice(ids), "reason": f"c{rng.randrange(10**6)}"}
        if kind == "defend":
            challenges = [i for i in ids if i.startswith("challenge-")]
            if not challenges:
                return {"op": "export"}
            ch = rng.choice(challenges)
            net = load(self.db)
            target = net.nodes[ch].metadata.get("challenge_target", ch)
            return {"op": kind, "target": target, "challenge": ch,
                    "reason": f"f{rng.randrange(10**6)}"}
        if kind == "defeat":
            return {"op": kind, "id": rng.choice(ids), "index": rng.randint(0, 1),
                    "reason": f"x{rng.randrange(10**6)}"}
        if kind == "merge":
            texts = {n: f"theirs{rng.randrange(10**6)}" for n in some(rng.randint(0, 2))}
            flip = {n: rng.choice(["IN", "OUT"]) for n in (some(1) if rng.random() < 0.4 else [])}
            drop = some(1) if rng.random() < 0.3 else []
            new = []
            if rng.random() < 0.5:
                new.append({"id": self.fresh(), "text": f"t{rng.randrange(10**6)}",
                            "sl": some(rng.randint(0, 2))})
            return {"op": "merge", "strategy": rng.choice(STRATEGIES), "texts": texts,
                    "flip": flip, "drop": drop, "new": new,
                    "old_format": rng.random() < 0.3, "newer": rng.random() < 0.5}
        if kind == "sync":
            model = json.loads(json.dumps(self.agent))
            cid = f"c{rng.randint(0, 5)}"
            r = rng.random()
            if cid not in model or r < 0.3:
                js = []
                others = sorted(c for c in model if c != cid)
                if others and rng.random() < 0.6:
                    js = [{"type": "SL", "antecedents": [rng.choice(others)], "outlist": []}]
                model[cid] = {"text": f"a{rng.randrange(10**6)}", "truth_value": "IN",
                              "justifications": js}
            elif r < 0.7:
                model[cid]["text"] = f"a{rng.randrange(10**6)}"
            elif r < 0.9:
                model[cid]["truth_value"] = rng.choice(["IN", "OUT"])
            else:
                del model[cid]
                for nd in model.values():
                    for j in nd["justifications"]:
                        j["antecedents"] = [a for a in j["antecedents"] if a != cid]
            return {"op": "sync", "model": model}
        if kind == "import":
            return {"op": "import"}
        return {"op": "export"}

    # --- running it ------------------------------------------------------

    def run(self, op):
        """Apply op to the store; 'ok', or 'refused' where the command refuses."""
        o, db = op["op"], self.db
        try:
            if o == "premise":
                api.add_node(op["id"], op["text"], db_path=db)
            elif o == "derived":
                api.add_node(op["id"], op["text"], sl=",".join(op["sl"]),
                             unless=",".join(op["unless"]), db_path=db)
            elif o == "justify":
                if not op["sl"] and not op["unless"]:
                    return "refused"
                api.add_justification(op["id"], sl=",".join(op["sl"]),
                                      unless=",".join(op["unless"]), db_path=db)
            elif o == "unjustify":
                api.remove_justification(op["id"], op["index"], db_path=db)
            elif o == "retract":
                api.retract_node(op["id"], db_path=db)
            elif o == "assert":
                api.assert_node(op["id"], db_path=db)
            elif o == "convert":
                api.convert_to_premise(op["id"], db_path=db)
            elif o == "supersede":
                api.supersede(op["old"], op["new"], transitive=op["transitive"], db_path=db)
            elif o == "challenge":
                api.challenge(op["id"], op["reason"], db_path=db)
            elif o == "defend":
                api.defend(op["target"], op["challenge"], op["reason"], db_path=db)
            elif o == "defeat":
                api.defeat_justification(op["id"], op["index"], op["reason"], db_path=db)
            elif o == "export":
                write_json(self.path("export.json"), api.export_network(db_path=db))
            elif o == "merge":
                api.merge_networks(self.theirs(op), strategy=op["strategy"], db_path=db)
            elif o == "sync":
                self.agent = json.loads(json.dumps(op["model"]))
                api.sync_agent(AGENT, write_json(self.path("agent.json"), {"nodes": op["model"]}),
                               db_path=db)
            elif o == "import":
                exported = write_json(self.path("export.json"), api.export_network(db_path=db))
                new_db = self.path("imported.db")
                api.init_db(db_path=new_db)
                api.import_json(exported, db_path=new_db)
                self.db = new_db
            else:
                raise AssertionError(o)
        except (KeyError, ValueError, IndexError):
            return "refused"
        return "ok"

    def theirs(self, op):
        """Another copy of this store, edited as op says, as an export file."""
        data = api.export_network(db_path=self.db)
        nodes = data["nodes"]
        for nid, text in op["texts"].items():
            if nid in nodes:
                nodes[nid]["text"] = text
                if op["newer"]:
                    nodes[nid]["updated_at"] = "2999-01-01T00:00:00+00:00"
        for nid, value in op["flip"].items():
            if nid in nodes:
                nodes[nid]["truth_value"] = value
                if op["newer"]:
                    nodes[nid]["updated_at"] = "2999-01-01T00:00:00+00:00"
        for nid in op["drop"]:
            if nid in nodes and len(nodes[nid]["justifications"]) > 1:
                nodes[nid]["justifications"].pop(0)
                if op["newer"]:
                    nodes[nid]["updated_at"] = "2999-01-01T00:00:00+00:00"
        for nn in op["new"]:
            if nn["id"] in nodes:
                continue
            sl = [a for a in nn["sl"] if a in nodes]
            js = [{"type": "SL", "antecedents": sl, "outlist": [], "label": ""}] if sl else []
            value = "IN" if all(nodes[a]["truth_value"] == "IN" for a in sl) else "OUT"
            nodes[nn["id"]] = {"text": nn["text"], "truth_value": value, "justifications": js,
                               "metadata": {}, "created_at": "", "updated_at": ""}
        if op["old_format"]:  # an export written before fingerprints
            for nd in nodes.values():
                nd.pop("retracted", None)
                for j in nd.get("justifications", []):
                    j.pop("link_hashes", None)
        return write_json(self.path("theirs.json"), data)


# --- what is checked ---------------------------------------------------------

def labels(db):
    return {nid: n.truth_value for nid, n in load(db).nodes.items()}


def retraction_state(db):
    """For every node: (retraction mark, retraction time present)."""
    return {nid: (bool(n.metadata.get("_retracted")), bool(n.retracted_at))
            for nid, n in load(db).nodes.items()}


def round_trip(db, workdir, name):
    """Export db and import it into an empty store; the new store's path."""
    exported = write_json(os.path.join(workdir, f"{name}.json"), api.export_network(db_path=db))
    new_db = os.path.join(workdir, f"{name}.db")
    api.init_db(db_path=new_db)
    api.import_json(exported, db_path=new_db)
    return new_db


def disagreeing(db):
    """Nodes whose value is not the one their justifications and retraction
    give: what a propagate would change, computed on a copy."""
    net = load(db)
    return sorted(net.recompute_all())


def mark_without_time(db):
    return sorted(nid for nid, (mark, time) in retraction_state(db).items() if mark != time)


def describe(seed, ops):
    return f"seed {seed}: " + "; ".join(json.dumps(op, sort_keys=True)[:200] for op in ops)


# --- merge leaves every node it touched where its justifications put it --------

def build_pair(tmp_path, seed, kinds):
    """Two stores with a common past: theirs as an export file, ours on disk."""
    rng = random.Random(seed)
    base = Sequence(str(tmp_path / "base"), random.Random(rng.random()), kinds)
    for _ in range(rng.randint(5, 20)):
        base.step()
    exported = write_json(tmp_path / "common.json", api.export_network(db_path=base.db))
    theirs_db = str(tmp_path / "theirs.db")
    api.init_db(db_path=theirs_db)
    api.import_json(exported, db_path=theirs_db)
    theirs = Sequence(str(tmp_path / "theirs"), random.Random(rng.random()), kinds,
                      db=theirs_db, counter=base.counter + 1000)
    theirs.agent = dict(base.agent)
    ours = base
    for _ in range(rng.randint(3, 15)):
        theirs.step()
        ours.step()
    texts = {}
    ids = theirs.ids()
    for nid in rng.sample(ids, min(len(ids), rng.randint(0, 3))):
        texts[nid] = f"theirs text {rng.randrange(10**6)}"
    edit = {"texts": texts, "flip": {}, "drop": [], "new": [],
            "old_format": rng.random() < 0.3, "newer": rng.random() < 0.5}
    theirs_file = theirs.theirs(edit)
    return ours, theirs, theirs_file


MERGE_KINDS = {k: w for k, w in ALL_KINDS.items() if k not in ("sync",)}


@pytest.mark.parametrize("seed", range(N_SEEDS))
def test_merge_leaves_no_node_disagreeing_with_its_justifications(seed, tmp_path):
    ours, theirs, theirs_file = build_pair(tmp_path, seed, MERGE_KINDS)
    for strategy in STRATEGIES:
        db = str(tmp_path / f"merged_{strategy}.db")
        shutil.copyfile(ours.db, db)
        api.merge_networks(theirs_file, strategy=strategy, db_path=db)
        context = f"{strategy}, ours " + describe(seed, ours.ops) + " | theirs " + \
            describe(seed, theirs.ops)
        assert disagreeing(db) == [], context
        assert mark_without_time(db) == [], context
        imported = round_trip(db, str(tmp_path), f"rt_{strategy}")
        assert labels(imported) == labels(db), context


# --- export then import keeps every label and every retraction -----------------

@pytest.mark.parametrize("seed", range(N_SEEDS))
def test_round_trip_keeps_labels_and_retractions(seed, tmp_path):
    seq = Sequence(str(tmp_path / "s"), random.Random(seed))
    for i in range(N_OPS):
        seq.step()
        context = describe(seed, seq.ops)
        assert mark_without_time(seq.db) == [], context
        if i % 4 == 3 or i == N_OPS - 1:
            imported = round_trip(seq.db, str(tmp_path), f"rt{i}")
            assert labels(imported) == labels(seq.db), context
            assert retraction_state(imported) == retraction_state(seq.db), context


# --- no link is left unstamped --------------------------------------------------

def unstamped(db):
    """Links to an existing node that carry no fingerprint."""
    net = load(db)
    return sorted((nid, i, x) for nid, n in net.nodes.items()
                  for i, j in enumerate(n.justifications)
                  for x in (*j.antecedents, *j.outlist)
                  if x in net.nodes and x not in j.link_hashes)


@pytest.mark.parametrize("seed", range(N_SEEDS))
def test_commands_leave_no_link_unstamped(seed, tmp_path):
    seq = Sequence(str(tmp_path / "s"), random.Random(seed))
    for _ in range(N_OPS):
        seq.step()
        assert unstamped(seq.db) == [], describe(seed, seq.ops)
        assert disagreeing(seq.db) == [], describe(seed, seq.ops)
