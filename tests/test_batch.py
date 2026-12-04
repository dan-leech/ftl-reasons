"""The batch command: many commands on one store in one process.

The law: a batch writes the store that its steps write when each runs
alone (its own process, its own load and save), and each step prints in
the batch what it prints alone. It is checked on seeded random sequences
that mix commands run under a hold (cli.BATCH_HELD_COMMANDS) with
commands run with no hold open, and it is shown to go red when a command
that reaches the store by its own connection is put on the held list.

Further: a failed step discards what the open hold holds and nothing
else, and the last line says which steps' writes are in the store; reads
inside a batch see the writes before them; held reads leave the held
network as they found it; the refusals made before any step runs.
"""

import copy
import json
import os
import random
import re
import sqlite3
import sys
from io import StringIO
from unittest.mock import patch

import pytest

from reasons import api, cli
from reasons.cli import main
from reasons.storage import Storage


REPO = "batchsrc"

# Columns that hold a clock time, with the schema line that defines each
# (reasons/storage.py SCHEMA and EMBEDDINGS_SCHEMA). Their values are set
# from the clock when a command runs, so two runs differ in them; each is
# compared as empty or not.
CLOCK_COLUMNS = {
    ("nodes", "created_at"): "created_at TEXT DEFAULT ''",
    ("nodes", "updated_at"): "updated_at TEXT DEFAULT ''",
    ("nodes", "reviewed_at"): "reviewed_at TEXT DEFAULT ''",
    ("nodes", "verified_at"): "verified_at TEXT DEFAULT ''",
    ("nodes", "retracted_at"): "retracted_at TEXT DEFAULT ''",
    ("nogoods", "discovered"): "discovered TEXT DEFAULT ''",
    ("propagation_log", "timestamp"): "timestamp TEXT NOT NULL",
    ("node_sources", "added_at"): "added_at TEXT DEFAULT ''",
    ("node_embeddings", "embedded_at"): "embedded_at TEXT DEFAULT ''",
}
# Rows of network_meta whose value is a clock time: written by save() as
# meta["updated_at"] = now, and by Storage() for a new store.
CLOCK_META_KEYS = {"created_at", "updated_at"}

# Surrogate keys that every save() reassigns: save() deletes the rows and
# inserts them again, and AUTOINCREMENT never reuses a number, so a store
# saved once per step and a store saved once per hold number the same rows
# differently. Left out by name; the order of the rows they define is kept
# (every table is read ORDER BY rowid).
REASSIGNED_KEYS = {
    ("justifications", "rowid"): "rowid INTEGER PRIMARY KEY AUTOINCREMENT,",
    ("propagation_log", "rowid"): "rowid INTEGER PRIMARY KEY AUTOINCREMENT,",
    ("node_sources", "rowid"): "rowid INTEGER PRIMARY KEY AUTOINCREMENT,",
}
# The table where SQLite keeps the AUTOINCREMENT counters named above.
LEFT_OUT_TABLES = {"sqlite_sequence"}

# A date and time as the commands write them, in printed output and in
# metadata (datetime.isoformat, with or without seconds and zone).
CLOCK = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d(:\d\d(\.\d+)?)?(\+00:00|Z)?")


# --- running the command line in this process -----------------------------

def run_cli(argv, stdin=None):
    """main() with argv; (exit code, stdout, stderr). A fresh process is
    stood in for by clearing the network cache before the call."""
    api.clear_network_cache()
    out, err = StringIO(), StringIO()
    patches = [patch.object(sys, "argv", ["reasons"] + list(argv)),
               patch.object(sys, "stdout", out), patch.object(sys, "stderr", err)]
    if stdin is not None:
        patches.append(patch.object(sys, "stdin", StringIO(stdin)))
    for p in patches:
        p.start()
    try:
        try:
            main()
            code = 0
        except SystemExit as e:
            code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    finally:
        for p in reversed(patches):
            p.stop()
    assert not api._holds, "a hold was left open"
    return code, out.getvalue(), err.getvalue()


def init_store(directory):
    os.makedirs(directory, exist_ok=True)
    db = os.path.join(directory, "store.db")
    code, _, err = run_cli(["--db", db, "init"])
    assert code == 0, err
    return db


def run_alone(db, steps):
    return [run_cli(["--db", db] + step) for step in steps]


def write_steps(path, steps):
    with open(path, "w") as f:
        for step in steps:
            f.write(json.dumps(step) + "\n")
    return str(path)


def run_batch(db, steps, steps_file):
    """(exit code, step records, last line, stderr) of one batch."""
    code, out, err = run_cli(["--db", db, "batch", write_steps(steps_file, steps)])
    lines = [json.loads(line) for line in out.splitlines() if line.strip()]
    records = [r for r in lines if "step" in r]
    last = lines[-1] if lines and "batch" in lines[-1] else None
    return code, records, last, err


# --- the store as rows ------------------------------------------------------

def _normal_clock(text):
    return CLOCK.sub("<time>", text) if isinstance(text, str) else text


def dump(db):
    """Every table of the store as {table: [row, ...]} in rowid order.

    Clock columns are kept as empty or not; reassigned keys are left out;
    clock times inside metadata_json are replaced by a token.
    """
    conn = sqlite3.connect(db)
    try:
        tables = [r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")]
        result = {}
        for table in tables:
            if table in LEFT_OUT_TABLES:
                continue
            try:
                cur = conn.execute(f'SELECT * FROM "{table}" ORDER BY rowid')
            except sqlite3.OperationalError:
                # a WITHOUT ROWID table (the full-text index keeps two):
                # its primary key orders it
                width = len(conn.execute(f'SELECT * FROM "{table}" LIMIT 0').description)
                order = ", ".join(str(i) for i in range(1, width + 1))
                cur = conn.execute(f'SELECT * FROM "{table}" ORDER BY {order}')
            cols = [d[0] for d in cur.description]
            rows = []
            for row in cur.fetchall():
                kept = []
                for col, value in zip(cols, row):
                    if (table, col) in REASSIGNED_KEYS:
                        continue
                    if (table, col) in CLOCK_COLUMNS:
                        value = bool(value)
                    elif col == "metadata_json":
                        value = _normal_clock(value)
                    kept.append((col, value))
                if table == "network_meta" and row[0] in CLOCK_META_KEYS:
                    kept = [("key", row[0]), ("value", bool(row[1]))]
                rows.append(tuple(kept))
            result[table] = rows
        return result
    finally:
        conn.close()


# add-source prints the rowid of the node_sources row it inserted, one of
# the REASSIGNED_KEYS above; that number differs between two runs.
SOURCE_ID = re.compile(r"^Added source #\d+ to ", re.M)


def normal_output(text, *dirs):
    for d in dirs:
        text = text.replace(d, "<dir>")
    text = SOURCE_ID.sub("Added source #<rowid> to ", text)
    return _normal_clock(text)


def export_of(db):
    code, out, err = run_cli(["--db", db, "export", "--output", "-"])
    assert code == 0, err
    data = json.loads(out)
    return json.loads(_normal_clock(json.dumps(data, sort_keys=True)))


def first_difference(a, b):
    for table in sorted(set(a) | set(b)):
        ra, rb = a.get(table), b.get(table)
        if ra != rb:
            if ra is None or rb is None:
                return f"table {table} only in one store"
            for i, (x, y) in enumerate(zip(ra, rb)):
                if x != y:
                    return f"table {table} row {i}: {x} != {y}"
            return f"table {table}: {len(ra)} rows != {len(rb)} rows"
    return None


# --- source files the sequences cite ---------------------------------------

def make_sources(directory):
    os.makedirs(directory, exist_ok=True)
    quotes = {}
    for k in range(1, 4):
        lines = [f"Line {i} of document {k}: the measured value stands at {k * 10 + i} units."
                 for i in range(1, 13)]
        with open(os.path.join(directory, f"doc{k}.md"), "w") as f:
            f.write("\n".join(lines) + "\n")
        quotes[k] = [line.split(": ", 1)[1] for line in lines]
    return quotes


# --- the generator ----------------------------------------------------------

class Generator:
    """Seeded sequences of command lines that each succeed when run alone.

    The model tracks only what the choice of arguments needs: the nodes,
    which have a source, which have justifications, the challenges.
    """

    WEIGHTS = {
        "premise": 14, "derived": 14, "justify": 5, "unjustify": 2,
        "retract": 6, "assert": 4, "nogood": 2, "set-metadata": 4,
        "pin-lines": 3, "hash-sources": 1, "stamp-check-links": 1,
        "convert-to-premise": 1, "challenge": 2, "defend": 1, "supersede": 2,
        "propagate": 1, "review-link": 1, "backfill-hashes": 1,
        "status": 1, "explain": 2, "log": 1, "repos": 1, "list-nogoods": 1,
        "what-if": 1, "check-integrity": 1, "check-stale": 1,
        "record-quotes": 3, "check-quotes": 1, "check-sources": 1,
        "tag": 6, "untag": 1, "tags": 1, "add-source": 3, "show": 3,
        "add-then-show": 2,
        "export": 1, "get-metadata": 1, "stats": 1, "model-calls": 1,
    }

    def __init__(self, seed, src_dir, quotes):
        self.rng = random.Random(seed)
        self.src_dir = src_dir
        self.quotes = quotes
        self.nodes = []
        self.sourced = {}       # node -> document number
        self.justified = {}     # node -> number of justifications
        self.challenges = []    # (target, challenge id)
        self.tags = {}          # node -> set of tags
        self.n = 0

    def fresh(self, prefix="n"):
        self.n += 1
        return f"{prefix}{self.n}"

    def pick(self, k=1):
        return self.rng.sample(self.nodes, k)

    def text(self, doc=None):
        words = " ".join(self.rng.choice(["alpha", "beta", "gamma", "delta", "kappa"])
                         for _ in range(4))
        if doc is not None and self.rng.random() < 0.6:
            quote = self.rng.choice(self.quotes[doc])
            return f"Claim {words} citing \u00ab{quote}\u00bb"
        return f"Claim {words}"

    def step(self):
        kinds = list(self.WEIGHTS)
        while True:
            kind = self.rng.choices(kinds, weights=[self.WEIGHTS[k] for k in kinds])[0]
            steps = self.emit(kind)
            if steps:
                return steps

    def emit(self, kind):
        rng = self.rng
        have = len(self.nodes)
        if kind == "premise" or (have < 3 and kind in ("derived",)):
            nid = self.fresh()
            step = ["add", nid]
            doc = None
            if rng.random() < 0.6:
                doc = rng.randint(1, 3)
            step.append(self.text(doc))
            if doc is not None:
                step += ["--source", f"{REPO}/doc{doc}.md"]
                self.sourced[nid] = doc
            if rng.random() < 0.15:
                step += ["--access-tags", rng.choice(["team", "team,ops"])]
            self.nodes.append(nid)
            self.justified[nid] = 0
            return [step]
        if have < 3:
            return None
        if kind == "derived":
            nid = self.fresh()
            ants = self.pick(rng.randint(1, 3))
            step = ["add", nid, self.text(), "--sl", ",".join(ants)]
            if len(ants) > 1 and rng.random() < 0.3:
                step.append("--any")
                self.justified[nid] = len(ants)
            else:
                self.justified[nid] = 1
            if rng.random() < 0.25:
                out = [x for x in self.pick(1) if x not in ants]
                if out:
                    step += ["--unless", out[0]]
            self.nodes.append(nid)
            return [step]
        if kind == "justify":
            nid, a = self.pick(2)
            step = ["add-justification", nid, "--sl", a]
            if rng.random() < 0.3:
                b = [x for x in self.pick(1) if x not in (nid, a)]
                if b:
                    step += ["--unless", b[0]]
            self.justified[nid] += 1
            return [step]
        if kind == "unjustify":
            cands = [n for n in self.nodes if self.justified.get(n, 0) >= 2]
            if not cands:
                return None
            nid = rng.choice(cands)
            self.justified[nid] -= 1
            return [["remove-justification", nid, "0"]]
        if kind == "retract":
            return [["retract", self.pick()[0], "--reason", "generated"]]
        if kind == "assert":
            return [["assert", self.pick()[0]]]
        if kind == "nogood":
            return [["nogood"] + self.pick(2)]
        if kind == "set-metadata":
            return [["set-metadata", self.pick()[0], rng.choice(["owner", "kind"]),
                     rng.choice(["x", "y", "z"])]]
        if kind == "pin-lines":
            if not self.sourced:
                return None
            nid = rng.choice(sorted(self.sourced))
            start = rng.randint(1, 8)
            return [["pin-lines", nid, str(start), str(start + rng.randint(0, 3))]]
        if kind == "stamp-check-links":
            return [["stamp-links"], ["check-links"]]
        if kind == "convert-to-premise":
            nid = self.pick()[0]
            self.justified[nid] = 0
            return [["convert-to-premise", nid]]
        if kind == "challenge":
            target = self.pick()[0]
            cid = self.fresh("c")
            self.challenges.append((target, cid))
            self.nodes.append(cid)
            self.justified[cid] = 0
            return [["challenge", target, "a generated challenge", "--id", cid]]
        if kind == "defend":
            if not self.challenges:
                return None
            target, cid = rng.choice(self.challenges)
            did = self.fresh("d")
            self.nodes.append(did)
            self.justified[did] = 0
            return [["defend", target, cid, "a generated defense", "--id", did]]
        if kind == "supersede":
            old, new = self.pick(2)
            return [["supersede", old, new]]
        if kind == "what-if":
            return [["what-if", rng.choice(["retract", "assert"]), self.pick()[0]]]
        if kind == "explain":
            return [["explain", self.pick()[0]]]
        if kind == "log":
            return [["log", "--last", "5"]]
        if kind == "check-stale":
            return [rng.choice([["check-stale"], ["check-stale", "--upgrade-hashes"]])]
        if kind == "record-quotes":
            if not self.sourced:
                return None
            nid = rng.choice(sorted(self.sourced))
            return [rng.choice([["record-quotes", nid], ["record-quotes", nid, "--none"]])]
        if kind == "tag":
            nid = self.pick()[0]
            tag = rng.choice(["topic:a", "topic:b", "status:new"])
            self.tags.setdefault(nid, set()).add(tag)
            return [["tag", nid, tag]]
        if kind == "untag":
            cands = [n for n in sorted(self.tags) if self.tags[n]]
            if not cands:
                return None
            nid = rng.choice(cands)
            tag = rng.choice(sorted(self.tags[nid]))
            self.tags[nid].discard(tag)
            return [["untag", nid, tag]]
        if kind in ("tags", "show", "get-metadata", "review-link"):
            return [[kind, self.pick()[0]]]
        if kind == "add-source":
            nid = self.pick()[0]
            doc = rng.randint(1, 3)
            return [["add-source", nid, f"{REPO}/doc{doc}.md", "--type", "document"]]
        if kind == "model-calls":
            return [["model-calls", "status"]]
        if kind == "add-then-show":
            added = self.emit("premise")
            return added + [["show", added[0][1]]]
        if kind == "export":
            return [["export", "--output", "-"]]
        return [[kind]]

    def chain(self):
        """A premise, two nodes resting on it in a chain, other steps, and
        the premise's retraction, which takes both down."""
        p, q, r = self.fresh(), self.fresh(), self.fresh()
        steps = [["add", p, self.text()], ["add", q, self.text(), "--sl", p],
                 ["add", r, self.text(), "--sl", q], ["hash-sources"]]
        for nid in (p, q, r):
            self.nodes.append(nid)
            self.justified[nid] = 0 if nid == p else 1
        for _ in range(3):
            steps.extend(self.step())
        # sources added with add-source, then the commands that read them
        doc = self.rng.randint(1, 3)
        steps += [["add-source", p, f"{REPO}/doc{doc}.md"], ["record-quotes", p],
                  ["check-quotes"], ["check-sources"]]
        return steps + [["assert", p], ["retract", p, "--reason", "chain"]]

    # Checks that report a finding by a non-zero exit and write nothing, as
    # emitted (check-stale --upgrade-hashes, which writes, is not one).
    READ_CHECKS = {("check-integrity",), ("check-links",), ("check-stale",),
                   ("check-quotes",), ("check-sources",)}

    def sequence(self, length, run):
        """(steps, results of running each alone with run). A read check
        that exits non-zero alone is left out: a batch stops at it, and
        it wrote nothing to the store the next steps run on."""
        steps, results = [], []

        def take(batch):
            for step in batch:
                result = run(step)
                if result[0] != 0 and tuple(step) in self.READ_CHECKS:
                    continue
                steps.append(step)
                results.append(result)

        # a prelude that check-integrity passes on (later, chains change
        # their supporting justifications and it reports them)
        take([["add-repo", REPO, self.src_dir]])
        take(self.emit("premise") + self.emit("premise") + self.emit("premise")
             + self.emit("derived") + [["backfill-hashes"], ["check-integrity"]])
        while len(steps) < length // 2:
            take(self.step())
        take(self.chain())
        while len(steps) < length:
            take(self.step())
        # a held command the random part did not emit is emitted now, so
        # every member of the held list is under the law in every sequence
        for name in sorted(cli.BATCH_HELD_COMMANDS - {step[0] for step in steps}):
            kind = {"stamp-links": "stamp-check-links", "check-links": "stamp-check-links",
                    "add": "premise", "add-justification": "justify",
                    "remove-justification": "unjustify"}.get(name, name)
            emitted = self.emit(kind)
            if emitted is None:
                take(self.emit({"defend": "challenge", "unjustify": "justify"}[kind]))
                emitted = self.emit(kind)
            take(emitted)
        return steps, results


SEEDS = (0, 1, 2)
LENGTH = 90


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    """{seed: (steps, results alone, alone db, alone dir, sources dir)}:
    each sequence generated while its steps run alone on a store."""
    out = {}
    for seed in SEEDS:
        base = tmp_path_factory.mktemp(f"seed{seed}")
        src = str(base / "src")
        quotes = make_sources(src)
        dir_a = str(base / "alone")
        db_a = init_store(dir_a)
        steps, results = Generator(seed, src, quotes).sequence(
            LENGTH, lambda step: run_cli(["--db", db_a] + step))
        out[seed] = (steps, results, db_a, dir_a, src)
    return out


# --- the laws ---------------------------------------------------------------

def violations(tmp_path, steps, alone, db_a, dir_a):
    """Run steps as one batch on a new store; return how it differs from
    the steps run alone (empty when the law holds)."""
    dir_b = str(tmp_path / "batch")
    db_b = init_store(dir_b)
    code, records, last, err = run_batch(db_b, steps, tmp_path / "steps.jsonl")
    found = []
    if code != 0 or last is None or last["batch"] != "done":
        found.append(f"batch failed: {err.strip()}")
    for i, (step, (a_code, a_out, a_err), rec) in enumerate(zip(steps, alone, records), 1):
        if rec["exit"] != a_code:
            found.append(f"step {i} {step}: exit {rec['exit']} in the batch, {a_code} alone")
        elif normal_output(rec["stdout"], dir_b) != normal_output(a_out, dir_a):
            found.append(f"step {i} {step}: standard output differs")
        elif normal_output(rec["stderr"], dir_b) != normal_output(a_err, dir_a):
            found.append(f"step {i} {step}: standard error differs")
    difference = first_difference(dump(db_a), dump(db_b))
    if difference:
        found.append(f"store differs: {difference}")
    if export_of(db_a) != export_of(db_b):
        found.append("export differs")
    return found, records, last


@pytest.mark.parametrize("seed", SEEDS)
def test_batch_writes_the_store_its_steps_write_alone(tmp_path, generated, seed):
    steps, alone, db_a, dir_a, _ = generated[seed]
    failed_alone = [(i + 1, steps[i], r) for i, r in enumerate(alone) if r[0] != 0]
    assert not failed_alone, f"the generator emitted a step that fails alone: {failed_alone[:1]}"

    found, records, last = violations(tmp_path, steps, alone, db_a, dir_a)
    assert found == []
    assert len(records) == len(steps)
    assert last["written"] == list(range(1, len(steps) + 1)) and last["discarded"] == []

    # the sequence holds what the law is about: a hold runs more than one
    # step, a retraction cascades, and held and unheld steps alternate
    held = [rec["held"] for rec in records]
    assert last["saves"] >= 2 and held.count(True) > last["saves"]
    assert any("Went OUT" in rec["stdout"] and rec["stdout"].count("[-]") > 1
               for rec in records if rec["command"] == "retract"), \
        "no retraction cascaded in this sequence"


@pytest.mark.parametrize("unheld", ["tag", "show", "add-source"])
def test_the_law_goes_red_with_an_unheld_command_held(tmp_path, generated, monkeypatch, unheld):
    """The same comparison, on the same generated sequences, with one
    command that reaches the store by its own connection put on the held
    list: it finds a difference in some sequence."""
    monkeypatch.setattr(cli, "BATCH_HELD_COMMANDS", cli.BATCH_HELD_COMMANDS | {unheld})
    red = []
    for seed in SEEDS:
        steps, alone, db_a, dir_a, _ = generated[seed]
        if any(step[0] == unheld for step in steps):
            found, _, _ = violations(tmp_path / f"red{seed}", steps, alone, db_a, dir_a)
            red.extend(found)
    assert red, f"holding {unheld} went unnoticed"


def test_every_held_command_is_emitted(generated):
    emitted = {step[0] for steps, *_ in generated.values() for step in steps}
    missing = sorted(cli.BATCH_HELD_COMMANDS - emitted)
    assert not missing, f"held commands the equality law never runs: {missing}"
    assert {"tag", "untag", "add-source", "show", "export"} <= emitted


def test_extra_sources_are_present_where_quotes_are_read(generated):
    """record-quotes, check-quotes and check-sources stay on the held list
    only because the law runs them on stores holding sources added with
    add-source: some such step must follow an add-source in a sequence."""
    for name in ("record-quotes", "check-quotes", "check-sources"):
        assert any(
            step[0] == name and any(s[0] == "add-source" for s in steps[:i])
            for steps, *_ in generated.values() for i, step in enumerate(steps)
        ), name


# --- failure ----------------------------------------------------------------

def file_bytes(db):
    with open(db, "rb") as f:
        return f.read()


def node_ids(db):
    store = Storage(db)
    try:
        return sorted(store.load().nodes)
    finally:
        store.close()


def test_failed_first_hold_leaves_the_file_unchanged(tmp_path):
    db = init_store(str(tmp_path / "s"))
    code, _, err = run_cli(["--db", db, "add", "p", "A premise"])
    assert code == 0, err
    before = file_bytes(db)
    code, records, last, err = run_batch(
        db, [["add", "a", "A"], ["add", "b", "B", "--sl", "a"], ["retract", "missing"],
             ["add", "c", "C"]], tmp_path / "steps.jsonl")
    assert code == 1
    assert "step 3 (retract) failed" in err
    assert file_bytes(db) == before
    assert [r["step"] for r in records] == [1, 2, 3]
    assert last == {"batch": "failed", "steps": 4, "written": [], "discarded": [1, 2, 3],
                    "failed_step": 3, "saves": 0}


def test_failure_discards_the_open_hold_and_keeps_the_ended_ones(tmp_path):
    db = init_store(str(tmp_path / "s"))
    code, records, last, err = run_batch(db, [
        ["add", "a", "A"], ["add", "b", "B"],      # hold 1, ended by the tag
        ["tag", "a", "topic:x"],                  # unheld
        ["add", "c", "C"], ["retract", "a"],      # hold 2
        ["assert", "missing"],                    # fails in hold 2
        ["add", "d", "D"],
    ], tmp_path / "steps.jsonl")
    assert code == 1
    assert last["written"] == [1, 2, 3]
    assert last["discarded"] == [4, 5, 6]
    assert last["failed_step"] == 6
    assert last["saves"] == 1
    assert node_ids(db) == ["a", "b"]
    conn = sqlite3.connect(db)
    try:
        assert conn.execute("SELECT truth_value FROM nodes WHERE id = 'a'").fetchone() == ("IN",)
        assert conn.execute("SELECT tag FROM node_tags WHERE node_id = 'a'").fetchall() == [("topic:x",)]
    finally:
        conn.close()


def test_failed_unheld_step_after_a_hold(tmp_path):
    db = init_store(str(tmp_path / "s"))
    code, records, last, err = run_batch(
        db, [["add", "a", "A"], ["tag", "missing", "topic:x"], ["add", "b", "B"]],
        tmp_path / "steps.jsonl")
    assert code == 1
    assert last["written"] == [1] and last["discarded"] == [] and last["failed_step"] == 2
    assert node_ids(db) == ["a"]


def test_a_step_that_fails_after_changing_the_network_is_discarded(tmp_path):
    """add with a namespace creates ns:active, then refuses an outlist that
    names the node itself: the network was changed before the error."""
    db = init_store(str(tmp_path / "s"))
    code, records, last, err = run_batch(
        db, [["add", "a", "A"], ["add", "x", "X", "-n", "ns", "--unless", "x"]],
        tmp_path / "steps.jsonl")
    assert code == 1
    assert records[1]["exit"] == 1
    assert last["discarded"] == [1, 2]
    assert node_ids(db) == []


def test_hold_marked_failed_by_an_exception_in_a_write_context(tmp_path):
    db = init_store(str(tmp_path / "s"))
    api.add_node("a", "A", db_path=db)
    before = file_bytes(db)
    api.begin_hold(db)
    try:
        api.add_node("b", "B", db_path=db)
        with pytest.raises(KeyError):
            api.add_justification("missing", sl="a", db_path=db)
        assert api.hold_state(db) == {"loaded": True, "dirty": True, "failed": True}
    finally:
        saved = api.end_hold(db)
    assert saved is False
    assert file_bytes(db) == before


def test_hold_saves_once_and_notifies_once(tmp_path, monkeypatch):
    db = init_store(str(tmp_path / "s"))
    saves, published = [], []
    real_save = Storage.save
    monkeypatch.setattr(Storage, "save", lambda self, net: (saves.append(1), real_save(self, net)))
    monkeypatch.setattr(api.pubsub, "has_subscribers", lambda path: True)
    monkeypatch.setattr(api.pubsub, "publish", lambda events, path: published.append(events))
    api.begin_hold(db)
    try:
        api.add_node("a", "A", db_path=db)
        api.add_node("b", "B", sl="a", db_path=db)
        api.retract_node("a", db_path=db)
        assert saves == [] and published == []
    finally:
        assert api.end_hold(db) is True
    assert saves == [1]
    assert len(published) == 1
    assert node_ids(db) == ["a", "b"]


# --- reads inside a batch ---------------------------------------------------

def test_held_read_sees_the_write_before_it(tmp_path):
    db = init_store(str(tmp_path / "s"))
    code, records, last, err = run_batch(
        db, [["add", "a", "A"], ["add", "b", "B", "--sl", "a"], ["retract", "a"],
             ["status"], ["explain", "b"]], tmp_path / "steps.jsonl")
    assert code == 0, err
    assert last["saves"] == 1
    assert all(r["held"] for r in records)
    assert "0 IN / 2 OUT / 2 total" in records[3]["stdout"]
    assert "[-] b" in records[4]["stdout"]


def test_show_after_add_prints_the_node_with_its_source(tmp_path):
    db = init_store(str(tmp_path / "s"))
    code, records, last, err = run_batch(
        db, [["add", "a", "A claim", "--source", "repo/doc.md"], ["tag", "a", "topic:x"],
             ["show", "a"]], tmp_path / "steps.jsonl")
    assert code == 0, err
    out = records[2]["stdout"]
    assert records[2]["held"] is False
    assert "ID:     a" in out and "Source: repo/doc.md" in out
    assert "Sources (1):" in out and "repo/doc.md" in out.split("Sources (1):")[1]
    assert "Tags: topic:x" in out


def snapshot(net):
    return (copy.deepcopy(net.nodes), copy.deepcopy(net.nogoods), dict(net.meta),
            dict(net.repos), copy.deepcopy(net.log))


HELD_READS = [
    ["status"], ["explain", "b"], ["log"], ["repos"], ["list-nogoods"],
    ["what-if", "retract", "a"], ["what-if", "assert", "c"], ["check-links"],
    ["check-integrity"], ["check-stale"], ["check-quotes"], ["check-sources"],
]


def test_held_reads_leave_the_held_network_unchanged(tmp_path):
    src = str(tmp_path / "src")
    quotes = make_sources(src)
    db = init_store(str(tmp_path / "s"))
    setup = [["add-repo", REPO, src],
             ["add", "a", f"A citing \u00ab{quotes[1][2]}\u00bb", "--source", f"{REPO}/doc1.md"],
             ["add", "b", "B", "--sl", "a"], ["add", "c", "C", "--unless", "b"],
             ["pin-lines", "a", "2", "4"], ["record-quotes", "a"], ["nogood", "b", "c"],
             ["hash-sources"], ["add-source", "b", f"{REPO}/doc2.md"]]
    for step in setup:
        code, _, err = run_cli(["--db", db] + step)
        assert code == 0, (step, err)
    assert {s[0] for s in HELD_READS} == cli.BATCH_HELD_COMMANDS & {s[0] for s in HELD_READS}
    for step in HELD_READS:
        api.begin_hold(db)
        try:
            args = cli._build_parser().parse_args(["--db", db] + step)
            with api._with_network(db) as net:
                before = snapshot(net)
            code, out, err = cli._run_batch_step(args)
            with api._with_network(db) as net:
                assert snapshot(net) == before, step
            assert not api.hold_state(db)["dirty"], step
        finally:
            api.end_hold(db, save=False)


# --- refusals ---------------------------------------------------------------

def refused(tmp_path, steps, stdin=False):
    db = init_store(str(tmp_path / "s"))
    before = file_bytes(db)
    if stdin:
        code, out, err = run_cli(["--db", db, "batch", "-"],
                                 stdin="".join(json.dumps(s) + "\n" for s in steps))
    else:
        code, out, err = run_cli(["--db", db, "batch",
                                  write_steps(tmp_path / "steps.jsonl", steps)])
    assert code == 1
    assert out == ""
    assert "batch refused, no step was run" in err
    assert file_bytes(db) == before
    return err


@pytest.mark.parametrize("name", sorted(cli.BATCH_REFUSED_COMMANDS))
def test_refused_commands(tmp_path, name):
    err = refused(tmp_path, [["add", "a", "A"], [name]])
    assert f"step 2 (line 2): {name} is refused in a batch" in err


def test_every_model_command_is_refused():
    calling = set(cli._MODEL_CALLING_COMMANDS) | set(cli._EMBEDDING_CALLING_COMMANDS)
    assert calling <= set(cli.BATCH_REFUSED_COMMANDS)
    assert {"init", "batch"} <= set(cli.BATCH_REFUSED_COMMANDS)
    assert not (calling & cli.BATCH_HELD_COMMANDS)


@pytest.mark.parametrize("step", [
    ["--db", "other.db", "status"],
    ["status", "--db", "other.db"],
    ["add", "a", "A", "--db=other.db"],
    ["status", "--pg", "host=x"],
    ["show", "a", "--domain-id", "d"],
    ["--project-id", "p", "status"],
])
def test_a_step_naming_a_store_is_refused(tmp_path, step):
    err = refused(tmp_path, [["add", "a", "A"], step], stdin=True)
    assert "step 2 (line 2): names a store" in err


@pytest.mark.parametrize("lines,why", [
    (['["add", "a", "A"]', 'not json'], "line 2: not JSON"),
    (['["add", "a", "A"]', '{"a": 1}'], "line 2: not a non-empty JSON array"),
    (['["add", "a", "A"]', '[]'], "line 2: not a non-empty JSON array"),
    (['["add", "a", "A"]', '["add", 1]'], "line 2: not a non-empty JSON array"),
    (['["add", "a", "A"]', '["no-such-command"]'], "step 2 (line 2): "),
    (['["add", "a", "A"]', '["add", "only-an-id"]'], "step 2 (line 2): "),
])
def test_malformed_steps_are_refused(tmp_path, lines, why):
    db = init_store(str(tmp_path / "s"))
    before = file_bytes(db)
    path = tmp_path / "steps.jsonl"
    path.write_text("\n".join(lines) + "\n")
    code, out, err = run_cli(["--db", db, "batch", str(path)])
    assert code == 1 and out == ""
    assert why in err
    assert file_bytes(db) == before


def test_batch_refuses_postgres(tmp_path, monkeypatch):
    db = init_store(str(tmp_path / "s"))
    monkeypatch.setenv("REASONS_PG_CONNINFO", "host=nowhere")
    code, out, err = run_cli(["--db", db, "batch", "-"], stdin='["status"]\n')
    assert code == 1 and "SQLite store only" in err


def test_batch_reads_standard_input(tmp_path):
    db = init_store(str(tmp_path / "s"))
    code, out, err = run_cli(["--db", db, "batch", "-"],
                             stdin='["add", "a", "A"]\n\n["show", "a"]\n')
    assert code == 0, err
    records = [json.loads(line) for line in out.splitlines()]
    assert [r.get("step") for r in records[:2]] == [1, 2]
    assert records[2]["batch"] == "done"


@pytest.mark.parametrize("step,held", [
    (["check-stale"], True),
    (["check-stale", "--upgrade-hashes"], False),
    (["check-stale", "--git"], False),
    (["check-sources"], True),
    (["check-sources", "--retract"], False),
    (["add", "a", "A"], True),
    (["tag", "a", "t"], False),
])
def test_checks_that_write_with_a_flag_run_with_no_hold(step, held):
    args = cli._build_parser().parse_args(["--db", "s.db"] + step)
    assert cli._runs_held(args) is held
