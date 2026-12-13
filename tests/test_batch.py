"""The batch command: many commands on one store in one process.

The contract: wherever a batch stops, the store and what each step
printed are what the steps run so far leave when each runs alone (its
own process, its own load and save). It is checked on seeded random
sequences that mix commands run under a hold (cli.BATCH_HELD_COMMANDS)
with commands run with no hold open and with steps that fail in each way
a step can fail, in stop mode (the batch and the run alone stop at the
first failed step) and in keep-going mode (both go on).

The in-process runs share one fake clock: the first run of step k reads
the time k * spacing on both sides, and the n-th run again of an earlier
step in the rebuild after step K reads K * spacing + n, a later time, as
a rebuild does in real use. Clock values are compared exactly; one that
a rebuild's run wrote is first mapped to the time of the step's first
run, and the mapping is checked to keep the order of the values. One
test runs each step alone in its own process.

The law is shown to go red when a command whose route the hold does not
cover is put on the held list, each in a state where the difference
shows. After every held step the held network is compared with what a
save and a load of it give back; the checker has tests of its own.
"""

import copy
import datetime as _dt
import json
import os
import random
import re
import sqlite3
import subprocess
import sys
from io import StringIO
from unittest.mock import patch

import pytest

from reasons import api, check_stale, cli, metadata, network, source_break, storage
from reasons.cli import main
from reasons.storage import Storage


REPO = "batchsrc"

# Columns that hold a clock time, with the schema line that defines each
# (reasons/storage.py SCHEMA and EMBEDDINGS_SCHEMA). Every one holds the
# time of the step that wrote it (nodes and nogoods: the operation in
# network.py and api.py; propagation_log: Network._log; node_sources:
# added_at, set by api.add_source at api.py:1353, '' in the rows save()
# derives from a node's source; proposals: the proposal commands), so the
# in-process tests compare them exactly; between processes they are
# compared as set or empty (test_equality_between_processes).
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
    ("proposals", "created_at"): "created_at      TEXT NOT NULL,",
    ("proposals", "updated_at"): "updated_at      TEXT NOT NULL,",
    ("proposals", "resolved_at"): "resolved_at     TEXT DEFAULT '',",
}
# Keys of network_meta that hold a clock. created_at is the time the store
# was created (storage.py:251-256, Storage() of a new file, the init step;
# save() at storage.py:511 sets it only where it is missing, which no store
# made by init is): compared exactly in process. updated_at is the time of
# the last save (storage.py:512): a batch saves fewer times, so it is the
# one save-time key, compared as set or empty in every test.
CLOCK_META_KEYS = {"created_at", "updated_at"}
SAVE_TIME_META_KEYS = {"updated_at"}
# Keys of a node's metadata, at any depth, that hold a clock: verified_at,
# a date (check_stale.py:278, 333, 634, 699, 772); broken_at of a source
# break record, the node's retracted_at (source_break.py:649); reviewed_at
# of that record (source_break.py:1101); last_premise_reviewed
# (api.py:5976). Each is the time of its step; compared as set or empty
# between processes only.
CLOCK_METADATA_KEYS = {"verified_at", "broken_at", "reviewed_at", "last_premise_reviewed"}

# Surrogate keys that a save reassigns: it deletes rows and inserts them
# again, and AUTOINCREMENT never reuses a number. Left out by name; the
# order of the rows they define is kept (ORDER BY rowid).
REASSIGNED_KEYS = {
    ("justifications", "rowid"): "rowid INTEGER PRIMARY KEY AUTOINCREMENT,",
    ("propagation_log", "rowid"): "rowid INTEGER PRIMARY KEY AUTOINCREMENT,",
    ("node_sources", "rowid"): "rowid INTEGER PRIMARY KEY AUTOINCREMENT,",
}
# The table where SQLite keeps the AUTOINCREMENT counters named above, and
# the shadow tables of the full-text index: their segments are laid out by
# the history of writes, which differs between a save of a loaded network
# by its differences (a step alone) and a whole rewrite (the save that
# ends a hold) of the same rows. The index is compared by what it holds,
# the rows of nodes_fts in rowid order.
LEFT_OUT_TABLES = {"sqlite_sequence", "nodes_fts_data", "nodes_fts_idx",
                   "nodes_fts_docsize", "nodes_fts_config", "nodes_fts_content"}
# Tables compared as a reader sees them, not in the order of their rows
# across nodes, which the two saves above leave different: a node's
# justifications and sources in their order (a load and every reader
# group them by node, ORDER BY rowid), and a node's tags as a set (every
# reader orders them by tag or tests membership).
PER_NODE_TABLES = {"justifications", "node_sources"}
SET_TABLES = {"node_tags"}

# A clock value as the package writes one: a date, then a time to the
# second at least.
TIME = re.compile(r"(\d{4}-\d\d-\d\d[T ])(\d\d):(\d\d):(\d\d)")
# add-source prints the rowid of the node_sources row it inserted, one of
# the REASSIGNED_KEYS above.
SOURCE_ID = re.compile(r"^Added source #\d+ to ", re.M)


# --- one clock for both sides ---------------------------------------------

class Clock:
    """A clock that reads base + seconds; see the module's docstring."""

    BASE = _dt.datetime(2026, 1, 1, tzinfo=_dt.timezone.utc)

    def __init__(self):
        self.seconds = 0
        self.spacing = 400

    def fit(self, steps):
        """Space the steps so that all of them fall on one day (a date
        written by a step is then the same on both sides)."""
        self.spacing = 86400 // (steps + 3)

    def at(self, step, again=0):
        assert 0 <= again < self.spacing, "more runs again than the spacing holds"
        self.seconds = step * self.spacing + again
        assert self.seconds < 86400

    def now(self):
        return self.BASE + _dt.timedelta(seconds=self.seconds)


@pytest.fixture
def clock(monkeypatch):
    c = Clock()

    class FakeDatetime(_dt.datetime):
        @classmethod
        def now(cls, tz=None):
            value = c.now()
            return value.astimezone(tz) if tz else value.replace(tzinfo=None)

        @classmethod
        def utcnow(cls):
            return c.now().replace(tzinfo=None)

    class FakeDate(_dt.date):
        @classmethod
        def today(cls):
            return c.now().date()

    for module in (api, network, storage, source_break, metadata):
        monkeypatch.setattr(module, "datetime", FakeDatetime)
    monkeypatch.setattr(check_stale, "date", FakeDate)
    return c


class Replays:
    """What the rebuilds of one batch ran again: (K, n) -> the step whose
    n-th run again in the rebuild after step K read K * spacing + n."""

    def __init__(self, clock):
        self.clock = clock
        self.runs = {}
        self.pairs = []

    def unreplay(self, text, stored=True):
        """text with each clock value a run again wrote put back to the time
        of its step's first run; every value met in a stored text (the store,
        an export) is kept in pairs. A step's output is not stored text: it
        prints the times of its first run."""
        if self.clock is None or not isinstance(text, str):
            return text

        def put_back(match):
            seconds = int(match[2]) * 3600 + int(match[3]) * 60 + int(match[4])
            mapped = seconds
            step, again = divmod(seconds, self.clock.spacing)
            if again and (step, again) in self.runs:
                mapped = self.runs[(step, again)] * self.clock.spacing
            if stored:
                self.pairs.append((seconds, mapped))
            h, rest = divmod(mapped, 3600)
            return f"{match[1]}{h:02d}:{rest // 60:02d}:{rest % 60:02d}"

        return TIME.sub(put_back, text)

    def order_kept(self):
        """Whether mapping kept the order of every two values met."""
        return not self.order_broken()

    def order_broken(self):
        """The first two values, by raw time, whose mapped times are out of
        order, or None."""
        ordered = sorted(set(self.pairs))
        for a, b in zip(ordered, ordered[1:]):
            if a[1] > b[1]:
                return a, b, self.clock.spacing
        return None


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


def init_store(directory, clock=None):
    os.makedirs(directory, exist_ok=True)
    db = os.path.join(directory, "store.db")
    if clock is not None:
        clock.at(0)
    code, _, err = run_cli(["--db", db, "init"])
    assert code == 0, err
    return db


def write_steps(path, steps):
    with open(path, "w") as f:
        for step in steps:
            f.write(json.dumps(step) + "\n")
    return str(path)


def run_alone(db, steps, clock=None, keep_going=True):
    """Each step alone; without keep_going, stop after the first failure."""
    results = []
    for k, step in enumerate(steps, 1):
        if clock is not None:
            clock.at(k)
        results.append(run_cli(["--db", db] + step))
        if results[-1][0] != 0 and not keep_going:
            break
    return results


def run_batch(db, steps, steps_file, clock=None, keep_going=False, check_rounds=None,
              replays=None, first=1):
    """(exit code, step records, last line, stderr) of one batch.

    With a clock, the first run of step k reads time k and a run again
    reads the time after the step that set off its rebuild (recorded in
    replays); the first step is step first. With check_rounds (a list),
    every held step that leaves a
    hold open is followed by a comparison of the held network with its
    save and load; differences are appended.
    """
    numbers = {}
    last = {"step": 0, "again": 0}
    real = cli._run_batch_step

    def step(args):
        if clock is not None:
            if id(args) not in numbers:
                numbers[id(args)] = len(numbers) + first
                last.update(step=numbers[id(args)], again=0)
                clock.at(last["step"])
            else:
                last["again"] += 1
                clock.at(last["step"], last["again"])
                if replays is not None:
                    replays.runs[(last["step"], last["again"])] = numbers[id(args)]
        result = real(args)
        if check_rounds is not None and api.hold_open(db):
            hold = api._holds[api._hold_key(db)]
            if hold.network is not None and not hold.failed and not hold.refused:
                found = round_trip_differences(hold.network, os.path.dirname(steps_file))
                check_rounds.extend(f"after {args.command}: {d}" for d in found)
        return result

    argv = ["--db", db, "batch", write_steps(steps_file, steps)]
    if keep_going:
        argv.insert(3, "--keep-going")
    with patch.object(cli, "_run_batch_step", step):
        code, out, err = run_cli(argv)
    lines = [json.loads(line) for line in out.splitlines() if line.strip()]
    records = [r for r in lines if "step" in r]
    final = lines[-1] if lines and "batch" in lines[-1] else None
    assert len(lines) == len(records) + 1, "standard output holds a line that is not a record"
    return code, records, final, err


# --- the store as rows ------------------------------------------------------

def dump(db, exact_clock=True, replays=None, directory=None, drop=()):
    """Every table of the store as {table: [row, ...]} in rowid order,
    those of PER_NODE_TABLES per node and SET_TABLES as sets.

    exact_clock False: the clock columns, the clock keys of network_meta
    and of a node's metadata as set or empty, nothing else changed. The
    save-time keys of network_meta are compared as set or empty always.
    replays: clock values a rebuild's run wrote put back (Replays).
    directory: the store's directory written as <dir>. drop: columns,
    as (table, column), left out.
    """
    conn = sqlite3.connect(db)
    try:
        tables = [r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")]
        result = {}
        for table in tables:
            if table in LEFT_OUT_TABLES:
                continue
            width = len(conn.execute(f'SELECT * FROM "{table}" LIMIT 0').description)
            by_value = ", ".join(str(i) for i in range(1, width + 1))
            if table in SET_TABLES:
                cur = conn.execute(f'SELECT * FROM "{table}" ORDER BY {by_value}')
            else:
                order = "node_id, rowid" if table in PER_NODE_TABLES else "rowid"
                try:
                    cur = conn.execute(f'SELECT * FROM "{table}" ORDER BY {order}')
                except sqlite3.OperationalError:
                    # a WITHOUT ROWID table
                    cur = conn.execute(f'SELECT * FROM "{table}" ORDER BY {by_value}')
            cols = [d[0] for d in cur.description]
            rows = []
            for row in cur.fetchall():
                kept = []
                for col, value in zip(cols, row):
                    if (table, col) in REASSIGNED_KEYS or (table, col) in drop:
                        continue
                    if replays is not None:
                        value = replays.unreplay(value)
                    if directory is not None and isinstance(value, str):
                        value = value.replace(directory, "<dir>")
                    if not exact_clock and (table, col) in CLOCK_COLUMNS:
                        value = bool(value)
                    elif not exact_clock and (table, col) == ("nodes", "metadata_json"):
                        value = json.dumps(clock_keys_as_set(json.loads(value or "{}")),
                                           sort_keys=True)
                    kept.append((col, value))
                if table == "network_meta" and (
                        row[0] in SAVE_TIME_META_KEYS
                        or (not exact_clock and row[0] in CLOCK_META_KEYS)):
                    kept = [("key", row[0]), ("value", bool(row[1]))]
                rows.append(tuple(kept))
            result[table] = rows
        return result
    finally:
        conn.close()


def clock_keys_as_set(value):
    """value with the value of every CLOCK_METADATA_KEYS key, at any depth,
    as set or empty."""
    if isinstance(value, dict):
        return {k: bool(v) if k in CLOCK_METADATA_KEYS and isinstance(v, str)
                else clock_keys_as_set(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clock_keys_as_set(v) for v in value]
    return value


def normal_output(text, directory, replays=None):
    """A step's output with the paths of its side, the rowids add-source
    prints and, in an export, the save-time keys of the store's meta made
    alike; replays: clock values a rebuild's run wrote put back."""
    if replays is not None:
        text = replays.unreplay(text, stored=False)
    if text.startswith("{"):
        try:
            exported = json.loads(text)
        except ValueError:
            exported = None
        if isinstance(exported, dict) and isinstance(exported.get("meta"), dict):
            for key in SAVE_TIME_META_KEYS & set(exported["meta"]):
                exported["meta"][key] = bool(exported["meta"][key])
            text = json.dumps(exported, indent=2)
    return SOURCE_ID.sub("Added source #<rowid> to ", text.replace(directory, "<dir>"))


def export_of(db, clock=None, replays=None):
    if clock is not None:
        clock.at(86400 // clock.spacing - 1)
    code, out, err = run_cli(["--db", db, "export", "--output", "-"])
    assert code == 0, err
    if replays is not None:
        out = replays.unreplay(out)
    exported = json.loads(out)
    for key in SAVE_TIME_META_KEYS & set(exported.get("meta", {})):
        exported["meta"][key] = bool(exported["meta"][key])
    return exported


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


# --- the held network against its save and load ----------------------------

def typed(value):
    """value with the type of every part kept, at every depth: a tuple is
    not a list, an integer key is not a string key, True is not 1."""
    if isinstance(value, dict):
        return ("dict", sorted(((typed(k), typed(v)) for k, v in value.items()), key=repr))
    if isinstance(value, (list, tuple, set, frozenset)):
        items = [typed(v) for v in value]
        if isinstance(value, (set, frozenset)):
            items.sort(key=repr)
        return (type(value).__name__, items)
    return (type(value).__name__, value)


def network_state(net):
    nodes = {}
    for nid, n in net.nodes.items():
        nodes[nid] = typed((
            n.text, n.truth_value, n.supporting_justification, n.source, n.source_url,
            n.source_hash, n.text_hash, n.date, n.metadata,
            n.created_at, n.updated_at, n.reviewed_at, n.verified_at, n.retracted_at,
            sorted(n.dependents),
            [(j.type, j.antecedents, j.outlist, j.label, j.content_hash, j.link_hashes)
             for j in n.justifications]))
    return {
        "node order": list(net.nodes),
        "nodes": nodes,
        "nogoods": typed([(g.id, g.nodes, g.discovered, g.resolution) for g in net.nogoods]),
        "repos": typed(net.repos),
        "log": typed(net.log),
        "meta": typed({k: v for k, v in net.meta.items() if k != "updated_at"}),
    }


def round_trip_differences(net, directory):
    """How the held network differs from a save and a load of it, and its
    built caches from what they are built from."""
    path = os.path.join(directory, "roundtrip.db")
    for suffix in ("", "-wal", "-shm"):
        if os.path.exists(path + suffix):
            os.unlink(path + suffix)
    store = Storage(path)
    store.save(net)
    store.close()
    store = Storage(path)
    again = store.load()
    store.close()
    found = []
    held, reloaded = network_state(net), network_state(again)
    for key in held:
        if held[key] != reloaded[key]:
            if key == "nodes":
                for nid in held[key]:
                    if held[key][nid] != reloaded[key].get(nid):
                        found.append(f"node {nid}: {held[key][nid]} != {reloaded[key].get(nid)}")
                        break
            else:
                found.append(f"{key} differs")
    if net._pending_refs is not None:
        fresh = {}
        for node in net.nodes.values():
            for j in node.justifications:
                for ref in (*j.antecedents, *j.outlist):
                    if ref not in net.nodes:
                        fresh.setdefault(ref, set()).add(node.id)
        if {k: v for k, v in net._pending_refs.items() if v} != fresh:
            found.append("pending references differ from the justifications")
    if net._unsettled_ids is not None:
        marks = {n for n, x in net.nodes.items() if x.metadata.get("_unsettled")}
        if net._unsettled_ids != marks:
            found.append("unsettled ids differ from the marks")
    return found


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

OK, FAILS, ANY = "ok", "fails", "any"

# Failures a step can have, each emitted on purpose: a held read check that
# reports a finding by its exit; a held write refused before its write
# context; a held write whose write context raises; an unheld step that
# fails.
FAILURE_KINDS = ("check-finds", "refused-before-write", "raised-in-write", "unheld-fails")


class Generator:
    """Seeded sequences of command lines, each with what it must do alone:
    exit 0 (OK), exit non-zero (FAILS), or either (ANY, the read checks)."""

    WEIGHTS = {
        "premise": 14, "derived": 14, "justify": 5, "unjustify": 2,
        "retract": 6, "assert": 4, "nogood": 2, "set-metadata": 4,
        "pin-lines": 3, "hash-sources": 1, "stamp-links": 1, "check-links": 1,
        "convert-to-premise": 1, "challenge": 2, "defend": 1, "supersede": 2,
        "propagate": 1, "review-link": 1, "backfill-hashes": 1,
        "status": 1, "explain": 2, "log": 1, "repos": 1, "list-nogoods": 1,
        "what-if": 1, "check-integrity": 1, "check-stale": 1,
        "record-quotes": 3, "check-quotes": 1, "check-sources": 1,
        "tag": 6, "untag": 1, "tags": 1, "add-source": 3, "show": 3,
        "export": 1, "get-metadata": 1, "stats": 1, "model-calls": 1,
        "add-then-show": 2, "metadata-tags-twice": 1, "metadata-access-twice": 1,
        "access-then-change": 1, "new-node-reads": 2, "refuse-allow": 1,
        "propose": 1,
    }
    # kinds a long sequence holds at least once: a retraction that cascades
    # down a chain, a tag-carrying metadata
    # key set twice on one node, access tags added and then replaced, reads
    # through other connections of a node just added, the refusal level of
    # model calls changed, a proposal written.
    SHAPES = ("metadata-tags-twice", "metadata-access-twice", "access-then-change",
              "new-node-reads", "refuse-allow", "propose", "tag", "untag", "chain")
    CHECKS = {"check-links", "check-integrity", "check-stale", "check-quotes",
              "check-sources"}

    def __init__(self, seed, src_dir, quotes, checks=True):
        self.rng = random.Random(seed)
        self.src_dir = src_dir
        self.quotes = quotes
        self.checks = checks
        self.nodes = []
        self.sourced = {}       # node -> document number
        self.justified = {}     # node -> number of justifications
        self.challenges = []    # (target, challenge id)
        self.tags = {}          # node -> set of tags added with tag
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

    def new_node(self, nid, step, justifications=0):
        self.nodes.append(nid)
        self.justified[nid] = justifications
        return step

    def step(self):
        kinds = [k for k in self.WEIGHTS if self.checks or k not in self.CHECKS]
        while True:
            kind = self.rng.choices(kinds, weights=[self.WEIGHTS[k] for k in kinds])[0]
            steps = self.emit(kind)
            if steps:
                return steps

    def emit(self, kind):
        """[(step, expectation)] for one kind, or None when it cannot apply."""
        rng = self.rng
        have = len(self.nodes)
        if kind == "premise" or (have < 3 and kind == "derived"):
            nid = self.fresh()
            doc = rng.randint(1, 3) if rng.random() < 0.6 else None
            step = ["add", nid, self.text(doc)]
            if doc is not None:
                step += ["--source", f"{REPO}/doc{doc}.md"]
                self.sourced[nid] = doc
            if rng.random() < 0.15:
                step += ["--access-tags", rng.choice(["team", "team,ops"])]
            return [(self.new_node(nid, step), OK)]
        if have < 3:
            return None
        if kind == "derived":
            nid = self.fresh()
            ants = self.pick(rng.randint(1, 3))
            step = ["add", nid, self.text(), "--sl", ",".join(ants)]
            count = 1
            if len(ants) > 1 and rng.random() < 0.3:
                step.append("--any")
                count = len(ants)
            if rng.random() < 0.25:
                out = [x for x in self.pick(1) if x not in ants]
                if out:
                    step += ["--unless", out[0]]
            return [(self.new_node(nid, step, count), OK)]
        if kind == "justify":
            nid, a = self.pick(2)
            step = ["add-justification", nid, "--sl", a]
            if rng.random() < 0.3:
                b = [x for x in self.pick(1) if x not in (nid, a)]
                if b:
                    step += ["--unless", b[0]]
            self.justified[nid] += 1
            return [(step, OK)]
        if kind == "unjustify":
            cands = [n for n in self.nodes if self.justified.get(n, 0) >= 2]
            if not cands:
                return None
            nid = rng.choice(cands)
            self.justified[nid] -= 1
            return [(["remove-justification", nid, "0"], OK)]
        if kind == "retract":
            return [(["retract", self.pick()[0], "--reason", "generated"], OK)]
        if kind == "assert":
            return [(["assert", self.pick()[0]], OK)]
        if kind == "nogood":
            return [(["nogood"] + self.pick(2), OK)]
        if kind == "set-metadata":
            return [(["set-metadata", self.pick()[0], rng.choice(["owner", "kind"]),
                      rng.choice(["x", "y", "z"])], OK)]
        if kind == "pin-lines":
            if not self.sourced:
                return None
            nid = rng.choice(sorted(self.sourced))
            start = rng.randint(1, 8)
            return [(["pin-lines", nid, str(start), str(start + rng.randint(0, 3))], OK)]
        if kind == "stamp-links":
            return [(["stamp-links"], OK)]
        if kind == "convert-to-premise":
            nid = self.pick()[0]
            self.justified[nid] = 0
            return [(["convert-to-premise", nid], OK)]
        if kind == "challenge":
            target = self.pick()[0]
            cid = self.fresh("c")
            self.challenges.append((target, cid))
            return [(self.new_node(cid, ["challenge", target, "a generated challenge",
                                         "--id", cid]), OK)]
        if kind == "defend":
            if not self.challenges:
                return None
            target, cid = rng.choice(self.challenges)
            did = self.fresh("d")
            return [(self.new_node(did, ["defend", target, cid, "a generated defense",
                                         "--id", did]), OK)]
        if kind == "supersede":
            old, new = self.pick(2)
            return [(["supersede", old, new], OK)]
        if kind == "what-if":
            return [(["what-if", rng.choice(["retract", "assert"]), self.pick()[0]], OK)]
        if kind in ("explain", "tags", "show", "get-metadata", "review-link"):
            return [([kind, self.pick()[0]], OK)]
        if kind == "log":
            return [(["log", "--last", "5"], OK)]
        if kind == "check-stale":
            return [(rng.choice([["check-stale"], ["check-stale", "--upgrade-hashes"]]), ANY)]
        if kind in self.CHECKS:
            return [([kind], ANY)]
        if kind == "record-quotes":
            if not self.sourced:
                return None
            nid = rng.choice(sorted(self.sourced))
            return [(rng.choice([["record-quotes", nid], ["record-quotes", nid, "--none"]]), OK)]
        if kind == "tag":
            nid = self.pick()[0]
            tag = rng.choice(["topic:a", "topic:b", "status:new"])
            self.tags.setdefault(nid, set()).add(tag)
            return [(["tag", nid, tag], OK)]
        if kind == "untag":
            cands = [n for n in sorted(self.tags) if self.tags[n]]
            if not cands:
                return None
            nid = rng.choice(cands)
            tag = rng.choice(sorted(self.tags[nid]))
            self.tags[nid].discard(tag)
            return [(["untag", nid, tag], OK)]
        if kind == "add-source":
            doc = rng.randint(1, 3)
            return [(["add-source", self.pick()[0], f"{REPO}/doc{doc}.md", "--type",
                      "document"], OK)]
        if kind == "model-calls":
            return [(["model-calls", "status"], OK)]
        if kind == "export":
            return [(["export", "--output", "-"], OK)]
        if kind == "add-then-show":
            added = self.emit("premise")
            return added + [(["show", added[0][0][1]], OK)]
        if kind == "metadata-tags-twice":
            nid = self.pick()[0]
            return [(["set-metadata", nid, "tags", rng.choice(["xy", "ab"])], OK),
                    (["set-metadata", nid, "tags", rng.choice(["zw", "cd"])], OK)]
        if kind == "metadata-access-twice":
            nid = self.pick()[0]
            return [(["set-metadata", nid, "access_tags", "q"], OK),
                    (["set-metadata", nid, "access_tags", "r"], OK)]
        if kind == "access-then-change":
            nid = self.fresh()
            return [(self.new_node(nid, ["add", nid, self.text(), "--access-tags", "team"]), OK),
                    (["set-metadata", nid, "access_tags", "q"], OK)]
        if kind == "new-node-reads":
            nid = self.fresh()
            doc = rng.randint(1, 3)
            self.sourced[nid] = doc
            steps = [(self.new_node(nid, ["add", nid, self.text(), "--source",
                                          f"{REPO}/doc{doc}.md", "--access-tags", "team"]),
                      OK)]
            return steps + [
                (["untag", nid, "access:team"], OK),
                (["export", "--output", "-"], OK),
                (["list", "--tag", "access:team"], OK)]
        if kind == "refuse-allow":
            return [(["model-calls", "refuse"], OK), (["model-calls", "allow"], OK)]
        if kind == "propose":
            nid = self.fresh()
            return [(self.new_node(nid, ["add", nid, self.text()]), OK),
                    (["propose-retract", nid, "--reason", "generated"], OK)]
        if kind == "chain":
            a, b, c = self.fresh(), self.fresh(), self.fresh()
            return [(self.new_node(a, ["add", a, self.text()]), OK),
                    (self.new_node(b, ["add", b, self.text(), "--sl", a], 1), OK),
                    (self.new_node(c, ["add", c, self.text(), "--sl", b], 1), OK),
                    (["retract", a], OK)]
        if kind == "status":
            return [(["status"], OK)]
        return [([kind], OK)]

    def failure(self, kind):
        """[(step, expectation)] that fails alone in the way named."""
        rng = self.rng
        if kind == "check-finds":
            nid = self.fresh()
            doc = rng.randint(1, 3)
            return [(self.new_node(nid, ["add", nid, "Claim citing \u00aba quotation that "
                                         "stands in no file at all\u00bb", "--source",
                                         f"{REPO}/doc{doc}.md"]), OK),
                    (["check-quotes"], FAILS)]
        if kind == "refused-before-write":
            nid = self.pick()[0]
            return [(rng.choice([["add-justification", nid],
                                 ["pin-lines", nid, "1", "2", "--sha", "abc"]]), FAILS)]
        if kind == "raised-in-write":
            nid, a = self.pick(2)
            return [(rng.choice([["retract", "missing-node"], ["add", nid, "again"],
                                 ["add-justification", "missing-node", "--sl", a],
                                 ["add", "x", "X", "-n", "ns", "--unless", "x"]]), FAILS)]
        if kind == "unheld-fails":
            return [(rng.choice([["tag", "missing-node", "topic:a"],
                                 ["show", "missing-node"]]), FAILS)]
        raise ValueError(kind)

    def sweep(self, emitted):
        """Steps for each held command not emitted yet."""
        out = []
        for name in sorted(cli.BATCH_HELD_COMMANDS - emitted):
            kind = {"add": "premise", "add-justification": "justify",
                    "remove-justification": "unjustify"}.get(name, name)
            steps = self.emit(kind)
            if steps is None:
                out += self.emit({"defend": "challenge", "unjustify": "justify",
                                  "pin-lines": "premise", "record-quotes": "premise"}[kind])
                steps = self.emit(kind)
            out += steps
        return out

    def prelude(self):
        return ([(["add-repo", REPO, self.src_dir], OK)] + self.emit("premise")
                + self.emit("premise") + self.emit("premise") + self.emit("derived"))

    def keep_going_sequence(self, length):
        """A long sequence with every kind of failure planted in it."""
        steps = self.prelude()
        plants = {self.rng.randint(10, length - 10): kind for kind in FAILURE_KINDS}
        while len(steps) < length:
            if len(steps) in plants:
                steps += self.failure(plants.pop(len(steps)))
            steps += self.step()
        for kind in plants.values():
            steps += self.failure(kind)
        steps += self.sweep({s[0] for s, _ in steps})
        # the shapes the law is about, each at least once, in a random order
        shapes = list(self.SHAPES)
        self.rng.shuffle(shapes)
        for kind in shapes:
            # untag needs a tag on some node
            steps += self.emit(kind) or (self.emit("tag") + self.emit(kind))
            steps += self.step()
        return steps

    def short_sequence(self, length):
        """Random steps, each kind of failure and the shapes, no sweep."""
        steps = self.prelude()
        while len(steps) < length:
            steps += self.step()
        kinds = list(FAILURE_KINDS) + list(self.SHAPES)
        self.rng.shuffle(kinds)
        for kind in kinds:
            steps += self.failure(kind) if kind in FAILURE_KINDS else self.emit(kind)
        return steps

    def stop_sequence(self, length, kind):
        """Held and unheld steps with no read check, the failure named in
        the middle of a run of held steps, and steps after it."""
        steps = self.prelude()
        while len(steps) < length:
            steps += self.step()
        steps += self.emit("premise") + self.emit("derived")
        steps += self.failure(kind)
        steps += self.emit("premise") + self.emit("status")
        return steps


def generate_alone(steps, db, clock):
    """Run each step alone; assert each does what it was emitted to do."""
    results = []
    for k, (step, expect) in enumerate(steps, 1):
        clock.at(k)
        result = run_cli(["--db", db] + step)
        assert result[0] != 2, f"step {k} {step} is not a valid command line: {result[2]}"
        if expect == OK:
            assert result[0] == 0, f"step {k} {step} was emitted to succeed: {result[2]}"
        elif expect == FAILS:
            assert result[0] != 0, f"step {k} {step} was emitted to fail"
        results.append(result)
    return results


# --- the law ----------------------------------------------------------------

def violations(tmp_path, steps, alone, db_a, dir_a, clock=None, keep_going=False,
               round_trips=None):
    """Run steps as one batch on a new store; how it differs from the steps
    run alone (alone: the results of each step up to where alone stopped)."""
    dir_b = str(tmp_path / "batch")
    db_b = init_store(dir_b, clock)
    replays = Replays(clock) if clock is not None else None
    code, records, last, err = run_batch(db_b, steps, str(tmp_path / "steps.jsonl"),
                                         clock=clock, keep_going=keep_going,
                                         check_rounds=round_trips, replays=replays)
    found = []
    failed_alone = [k for k, r in enumerate(alone, 1) if r[0] != 0]
    if len(records) != len(alone):
        found.append(f"batch ran {len(records)} steps, alone {len(alone)}")
    if last is None or last["failed"] != failed_alone or last["run"] != len(alone):
        found.append(f"last line {last} against failed alone {failed_alone}")
    if (code != 0) != bool(failed_alone):
        found.append(f"batch exit {code} with failed steps {failed_alone}: {err.strip()}")
    for i, (step, (a_code, a_out, a_err), rec) in enumerate(zip(steps, alone, records), 1):
        if rec["exit"] != a_code:
            found.append(f"step {i} {step}: exit {rec['exit']} in the batch, {a_code} alone")
        elif normal_output(rec["stdout"], dir_b, replays) != normal_output(a_out, dir_a):
            found.append(f"step {i} {step}: standard output differs")
        elif normal_output(rec["stderr"], dir_b, replays) != normal_output(a_err, dir_a):
            found.append(f"step {i} {step}: standard error differs")
    difference = first_difference(dump(db_a, directory=dir_a),
                                  dump(db_b, replays=replays, directory=dir_b))
    if difference:
        found.append(f"store differs: {difference}")
    if clock is not None:
        where = first_json_difference(export_of(db_a, clock),
                                      export_of(db_b, clock, replays))
        if where:
            found.append(f"export differs at {where}")
        if not replays.order_kept():
            found.append(f"putting back a rebuild's clock values changed their order: "
                         f"{replays.order_broken()}")
    return found, records, last


def first_json_difference(a, b, path=""):
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(set(a) | set(b), key=str):
            if a.get(key) != b.get(key):
                return first_json_difference(a.get(key), b.get(key), f"{path}/{key}")
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            if x != y:
                return first_json_difference(x, y, f"{path}[{i}]")
    if a != b:
        return f"{path}: {repr(a)[:160]} != {repr(b)[:160]}"
    return None


SEEDS = (0, 1)
LENGTH = 90


@pytest.mark.parametrize("seed", SEEDS)
def test_keep_going_batch_writes_what_its_steps_write_alone(tmp_path, clock, seed):
    src = str(tmp_path / "src")
    gen = Generator(seed, src, make_sources(src))
    planned = gen.keep_going_sequence(LENGTH)
    steps = [s for s, _ in planned]
    clock.fit(len(steps))
    dir_a = str(tmp_path / "alone")
    db_a = init_store(dir_a, clock)
    alone = generate_alone(planned, db_a, clock)

    rounds = []
    found, records, last = violations(tmp_path, steps, alone, db_a, dir_a, clock,
                                      keep_going=True, round_trips=rounds)
    assert found == []
    assert rounds == []
    # the sequence holds what the law is about
    commands = {s[0] for s in steps}
    assert cli.BATCH_HELD_COMMANDS <= commands
    assert {"untag", "export", "list", "propose-retract", "model-calls"} <= commands
    assert last["holds_rebuilt"] >= 1 and len(last["failed"]) >= len(FAILURE_KINDS)
    held = [r["held"] for r in records]
    assert last["saves"] >= 2 and held.count(True) > last["saves"]
    assert any(r["command"] == "retract" and r["stdout"].count("[-]") > 1 for r in records), \
        "no retraction cascaded in this sequence"
    tables = dump(db_a)
    assert tables.get("proposals") and tables.get("model_call_refusal") is not None


@pytest.mark.parametrize("kind", FAILURE_KINDS)
@pytest.mark.parametrize("seed", SEEDS)
def test_batch_stopped_at_a_failure_leaves_what_the_steps_leave_alone(tmp_path, clock,
                                                                     seed, kind):
    src = str(tmp_path / "src")
    gen = Generator(seed, src, make_sources(src), checks=False)
    planned = gen.stop_sequence(30, kind)
    steps = [s for s, _ in planned]
    clock.fit(len(steps))
    dir_a = str(tmp_path / "alone")
    db_a = init_store(dir_a, clock)
    alone = generate_alone(planned[:next(i for i, (_, e) in enumerate(planned) if e == FAILS) + 1],
                           db_a, clock)
    assert alone[-1][0] != 0 and all(r[0] == 0 for r in alone[:-1])

    found, records, last = violations(tmp_path, steps, alone, db_a, dir_a, clock)
    assert found == []
    assert last["batch"] == "stopped" and last["failed"] == [len(alone)]
    if kind == "raised-in-write":
        assert last["holds_rebuilt"] == 1


def test_every_step_the_generator_emits_is_valid_alone(tmp_path, clock):
    """Each step parses, and does alone what it was emitted to do (asserted
    in generate_alone), so the law never goes red for a wrong step."""
    src = str(tmp_path / "src")
    for seed in SEEDS:
        gen = Generator(seed + 100, src, make_sources(src))
        planned = gen.keep_going_sequence(60)
        clock.fit(len(planned))
        db = init_store(str(tmp_path / f"v{seed}"), clock)
        generate_alone(planned, db, clock)


# --- the law goes red -------------------------------------------------------

RED_CASES = {
    "tag": ("tag", [["add", "a", "A"], ["tag", "a", "topic:x"]]),
    "untag": ("untag", [["add", "a", "A"], ["untag", "a", "topic:x"]]),
    "show": ("show", [["add", "a", "A", "--source", "r/doc.md"], ["show", "a"]]),
    "export": ("export", [["add", "a", "A", "--source", "r/doc.md"],
                          ["export", "--output", "-"]]),
    "list": ("list", [["add", "x", "X", "--access-tags", "team"],
                      ["list", "--tag", "access:team"]]),
    "add-source": ("add-source", [["add", "a", "A"], ["add-source", "a", "r/doc.md"]]),
    "set-metadata tags": ("set-metadata", [["add", "a", "A"],
                                           ["set-metadata", "a", "tags", "xy"],
                                           ["set-metadata", "a", "tags", "zw"],
                                           ["status"]]),
    "set-metadata underscore": ("set-metadata", [["add", "a", "A"],
                                                 ["add", "b", "B", "--sl", "a"],
                                                 ["set-metadata", "a", "_retracted", "1"],
                                                 ["propagate"], ["status"]]),
}


@pytest.mark.parametrize("case", sorted(RED_CASES))
def test_the_law_goes_red_with_an_unheld_route_held(tmp_path, clock, monkeypatch, case):
    command, steps = RED_CASES[case]
    dir_a = str(tmp_path / "alone")
    db_a = init_store(dir_a, clock)
    alone = run_alone(db_a, steps, clock, keep_going=False)
    assert all(r[0] == 0 for r in alone)
    found, _, _ = violations(tmp_path / "plain", steps, alone, db_a, dir_a, clock)
    assert found == [], "the case must hold with the command unheld"

    real = cli._runs_held
    monkeypatch.setattr(cli, "_runs_held",
                        lambda args: args.command == command or real(args))
    found, _, _ = violations(tmp_path / "red", steps, alone, db_a, dir_a, clock)
    assert found, f"holding {case} went unnoticed"


# --- between processes ------------------------------------------------------

COMMAND = [sys.executable, "-c", "from reasons.cli import main; main()"]


def process(db, args, cwd, stdin=None):
    p = subprocess.run(COMMAND + ["--db", db] + args, capture_output=True, text=True,
                       cwd=cwd, input=stdin)
    return p.returncode, p.stdout, p.stderr


# Where a step's output prints a clock value, each as (command, pattern
# of the value): between processes the two sides read two clocks, so these
# values, and only these, are compared as set or empty there.
CLOCK_OUTPUT_FIELDS = [
    # cmd_log: f"  {entry['timestamp']}  {entry['action']:10s}  ..."
    ("log", re.compile(r"^  (\S+)  ", re.M)),
    # cmd_list_nogoods: f"    discovered: {ng['discovered']}"
    ("list-nogoods", re.compile(r"^    discovered: (.*)$", re.M)),
    # cmd_show: f"{label}: {val}" for created_at ... retracted_at
    ("show", re.compile(r"^(?:Created|Updated|Reviewed|Verified|Retracted): (.*)$", re.M)),
    # cmd_export: the JSON of api.export_network, whose clock fields are the
    # columns and keys named above
    ("export", re.compile(r'"(?:created_at|updated_at|reviewed_at|verified_at|'
                          r'retracted_at|discovered|added_at|timestamp|broken_at|'
                          r'last_premise_reviewed)": "([^"]*)"')),
]


def clock_fields_as_set(command, text):
    for name, pattern in CLOCK_OUTPUT_FIELDS:
        if name == command:
            text = pattern.sub(lambda m: m[0].replace(m[1], "<set>" if m[1] else ""), text)
    return text


@pytest.mark.parametrize("seed", SEEDS)
def test_equality_between_processes(tmp_path, clock, seed):
    """Each step alone in its own process, the batch in one process, on
    the long sequence with every kind of failure and every shape."""
    src = str(tmp_path / "src")
    gen = Generator(seed + 200, src, make_sources(src))
    planned = gen.keep_going_sequence(LENGTH)
    clock.fit(len(planned))
    generate_alone(planned, init_store(str(tmp_path / "gen"), clock), clock)
    steps = [s for s, _ in planned]

    dirs = {}
    for side in ("alone", "batch"):
        d = str(tmp_path / f"p_{side}")
        os.makedirs(d)
        dirs[side] = (d, os.path.join(d, "store.db"))
        assert process(dirs[side][1], ["init"], d)[0] == 0
    d_a, db_a = dirs["alone"]
    alone = [process(db_a, step, d_a) for step in steps]
    d_b, db_b = dirs["batch"]
    text = "".join(json.dumps(s) + "\n" for s in steps)
    code, out, err = process(db_b, ["batch", "--keep-going", "-"], d_b, stdin=text)
    lines = [json.loads(line) for line in out.splitlines()]
    records = lines[:-1]
    assert lines[-1]["run"] == len(steps)
    assert lines[-1]["failed"] == [k for k, r in enumerate(alone, 1) if r[0] != 0]
    assert lines[-1]["holds_rebuilt"] >= 1
    for k, (step, a, rec) in enumerate(zip(steps, alone, records), 1):
        assert rec["exit"] == a[0], (k, step)
        for got, want in ((rec["stdout"], a[1]), (rec["stderr"], a[2])):
            assert (clock_fields_as_set(step[0], normal_output(got, d_b))
                    == clock_fields_as_set(step[0], normal_output(want, d_a))), (k, step)
    difference = first_difference(dump(db_a, exact_clock=False, directory=d_a),
                                  dump(db_b, exact_clock=False, directory=d_b))
    assert difference is None, difference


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


def test_stop_at_a_read_failure_saves_the_hold(tmp_path):
    db = init_store(str(tmp_path / "s"))
    code, records, last, err = run_batch(
        db, [["add", "x", "X"], ["explain", "missing"], ["add", "y", "Y"]],
        str(tmp_path / "steps.jsonl"))
    assert code == 1 and "step(s) failed: 2" in err
    assert last == {"batch": "stopped", "steps": 3, "run": 2, "failed": [2],
                    "saves": 1, "holds_rebuilt": 0}
    assert node_ids(db) == ["x"]


def test_stop_at_a_raised_write_rebuilds_the_hold(tmp_path):
    db = init_store(str(tmp_path / "s"))
    code, records, last, err = run_batch(
        db, [["add", "a", "A"], ["add", "b", "B", "--sl", "a"],
             ["add", "x", "X", "-n", "ns", "--unless", "x"], ["add", "c", "C"]],
        str(tmp_path / "steps.jsonl"))
    assert code == 1
    assert last == {"batch": "stopped", "steps": 4, "run": 3, "failed": [3],
                    "saves": 1, "holds_rebuilt": 1}
    assert node_ids(db) == ["a", "b"], "ns:active, made before the error, is not kept"


def test_keep_going_after_a_raised_write(tmp_path):
    db = init_store(str(tmp_path / "s"))
    code, records, last, err = run_batch(
        db, [["add", "a", "A"], ["retract", "missing"], ["add", "c", "C", "--sl", "a"],
             ["tag", "missing", "t"], ["status"]],
        str(tmp_path / "steps.jsonl"), keep_going=True)
    assert code == 1
    assert last["failed"] == [2, 4] and last["run"] == 5 and last["holds_rebuilt"] == 1
    assert node_ids(db) == ["a", "c"]
    assert "2 IN / 0 OUT / 2 total" in records[4]["stdout"]


def test_failed_first_step_leaves_the_file_unchanged(tmp_path):
    db = init_store(str(tmp_path / "s"))
    code, _, err = run_cli(["--db", db, "add", "p", "A premise"])
    assert code == 0, err
    before = file_bytes(db)
    code, records, last, err = run_batch(
        db, [["retract", "missing"], ["add", "c", "C"]], str(tmp_path / "steps.jsonl"))
    assert code == 1 and last["failed"] == [1] and last["saves"] == 0
    assert file_bytes(db) == before


def test_a_rebuild_that_differs_saves_nothing_of_its_hold(tmp_path, monkeypatch):
    db = init_store(str(tmp_path / "s"))
    code, _, err = run_cli(["--db", db, "add", "p", "A premise"])
    assert code == 0, err
    before = file_bytes(db)
    real = cli._run_batch_step
    calls = {}

    def flaky(args):
        result = real(args)
        if args.command == "add" and args.node_id == "a":
            calls["a"] = calls.get("a", 0) + 1
            if calls["a"] == 2:
                return (5,) + result[1:]
        return result

    monkeypatch.setattr(cli, "_run_batch_step", flaky)
    code, out, err = run_cli(["--db", db, "batch", write_steps(
        tmp_path / "steps.jsonl", [["add", "a", "A"], ["retract", "missing"]])])
    last = json.loads(out.splitlines()[-1])
    assert code == 1 and last["batch"] == "stopped" and last["saves"] == 0
    assert "was run again from the store and step 1 exited 5" in err
    assert file_bytes(db) == before


def test_hold_marked_failed_by_an_exception_in_a_write_context(tmp_path):
    db = init_store(str(tmp_path / "s"))
    api.add_node("a", "A", db_path=db)
    before = file_bytes(db)
    api.begin_hold(db)
    try:
        api.add_node("b", "B", db_path=db)
        with pytest.raises(KeyError):
            api.add_justification("missing", sl="a", db_path=db)
        assert api.hold_state(db) == {"loaded": True, "dirty": True, "failed": True,
                                      "refused": None}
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


def test_what_a_subscriber_prints_stays_off_standard_output(tmp_path, monkeypatch):
    db = init_store(str(tmp_path / "s"))
    monkeypatch.setattr(api.pubsub, "has_subscribers", lambda path: True)
    monkeypatch.setattr(api.pubsub, "publish", lambda events, path: print("a subscriber"))
    code, records, last, err = run_batch(db, [["add", "a", "A"], ["status"]],
                                         str(tmp_path / "steps.jsonl"))
    assert code == 0 and last["saves"] == 1
    assert "a subscriber" in err


@pytest.mark.parametrize("encoding", ["ascii", "utf-8"])
def test_lines_are_ascii_whatever_the_output_encoding(tmp_path, encoding):
    """The batch's own lines are ASCII JSON under any output encoding; a
    step that prints what the encoding cannot hold fails as it fails alone
    (test_a_print_the_encoding_cannot_hold_fails_as_alone)."""
    d = str(tmp_path / "s")
    os.makedirs(d)
    db = os.path.join(d, "store.db")
    assert process(db, ["init"], d)[0] == 0
    env = dict(os.environ, PYTHONIOENCODING=encoding)
    text = json.dumps(["add", "a", "Caf\u00e9 \u00abquoted\u00bb"]) + "\n" + '["show", "a"]\n'
    p = subprocess.run(COMMAND + ["--db", db, "batch", "-"], input=text.encode("utf-8"),
                       capture_output=True, env=env, cwd=d)
    out = p.stdout.decode("ascii")
    show = json.loads(out.splitlines()[1])
    if encoding == "utf-8":
        assert p.returncode == 0, p.stderr
        assert "Caf\u00e9" in show["stdout"]
    else:
        assert p.returncode == 1 and show["exit"] == 1
        assert "UnicodeEncodeError" in show["stderr"]


# --- the cache and the path of a hold ---------------------------------------

def test_a_read_after_a_hold_sees_its_writes_with_another_connection_open(tmp_path):
    db = init_store(str(tmp_path / "s"))
    api.add_node("a", "A", db_path=db)
    other = sqlite3.connect(db)
    try:
        other.execute("SELECT COUNT(*) FROM nodes").fetchone()
        api.show_node("a", db_path=db)           # the cache holds the network now
        api.begin_hold(db)
        api.add_node("b", "B", db_path=db)
        assert api.end_hold(db) is True
        assert api.show_node("b", db_path=db)["id"] == "b"
    finally:
        other.close()


def test_a_hold_is_reached_through_a_symbolic_link(tmp_path):
    db = init_store(str(tmp_path / "s"))
    link = str(tmp_path / "link.db")
    os.symlink(db, link)
    api.begin_hold(link)
    try:
        assert api.hold_open(db)
        api.add_node("a", "A", db_path=db)
        api.add_node("b", "B", db_path=link)
    finally:
        assert api.end_hold(link) is True
    assert node_ids(db) == ["a", "b"]


# --- reads inside a batch ---------------------------------------------------

def test_held_read_sees_the_write_before_it(tmp_path):
    db = init_store(str(tmp_path / "s"))
    code, records, last, err = run_batch(
        db, [["add", "a", "A"], ["add", "b", "B", "--sl", "a"], ["retract", "a"],
             ["status"], ["explain", "b"]], str(tmp_path / "steps.jsonl"))
    assert code == 0, err
    assert last["saves"] == 1
    assert all(r["held"] for r in records)
    assert "0 IN / 2 OUT / 2 total" in records[3]["stdout"]
    assert "[-] b" in records[4]["stdout"]


def test_show_after_add_prints_the_node_with_its_source(tmp_path):
    db = init_store(str(tmp_path / "s"))
    code, records, last, err = run_batch(
        db, [["add", "a", "A claim", "--source", "repo/doc.md"], ["tag", "a", "topic:x"],
             ["show", "a"]], str(tmp_path / "steps.jsonl"))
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
    parser = cli._build_parser()
    for step in HELD_READS:
        args = parser.parse_args(["--db", db] + step)
        assert cli._runs_held(args), step
        api.begin_hold(db)
        try:
            with api._with_network(db) as net:
                before = snapshot(net)
            cli._run_batch_step(args)
            with api._with_network(db) as net:
                assert snapshot(net) == before, step
            assert not api.hold_state(db)["dirty"], step
        finally:
            api.end_hold(db, save=False)


@pytest.mark.parametrize("step,held", [
    (["check-stale"], True),
    (["check-stale", "--upgrade-hashes"], False),
    (["check-stale", "--git"], False),
    (["check-sources"], True),
    (["check-sources", "--retract"], False),
    (["set-metadata", "a", "owner", "x"], True),
    (["set-metadata", "a", "tags", "x"], False),
    (["set-metadata", "a", "access_tags", "x"], False),
    (["set-metadata", "a", "_retracted", "1"], False),
    (["add", "a", "A"], True),
    (["tag", "a", "t"], False),
])
def test_which_steps_run_held(step, held):
    args = cli._build_parser().parse_args(["--db", "s.db"] + step)
    assert cli._runs_held(args) is held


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
    refused_names = set(cli.BATCH_REFUSED_COMMANDS)
    assert calling | {"init", "batch", "cluster-list", "deduplicate"} <= refused_names
    assert not (refused_names & cli.BATCH_HELD_COMMANDS)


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


def test_a_positional_after_a_double_dash_names_no_store(tmp_path):
    db = init_store(str(tmp_path / "s"))
    code, records, last, err = run_batch(db, [["add", "b", "--", "--db"], ["show", "b"]],
                                         str(tmp_path / "steps.jsonl"))
    assert code == 0, err
    assert "Text:   --db" in records[1]["stdout"]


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


# --- the store's own file as a source ---------------------------------------

# The hash of a source that is the store's own file, taken alone in a
# setup: each side's store has its own bytes, so the two hashes differ
# before any batch runs. refusal_case leaves these columns out of the
# comparison of the two sides and checks that the batch left its own
# side's value as the setup wrote it.
STORE_HASH_COLUMNS = (("nodes", "source_hash"), ("node_sources", "source_hash"))


def store_hashes(db):
    """{(table, key): source_hash} of the nodes and node_sources rows."""
    conn = sqlite3.connect(db)
    try:
        found = {("nodes", r[0]): r[1] for r in conn.execute("SELECT id, source_hash FROM nodes")}
        found.update({("node_sources", (r[0], r[1])): r[2] for r in conn.execute(
            "SELECT node_id, source_ref, source_hash FROM node_sources")})
        return found
    finally:
        conn.close()


def refusal_case(tmp_path, clock, setup, steps, keep_going=False, prepare=None,
                 store_hashed=False, refused=None):
    """Run setup alone on two stores named store.db, then steps alone on
    one, up to the step before the refused one (refused, by default the
    last), and as a batch on the other.

    Returns (exit code, last line, the stores' difference). setup and
    steps may name {dir}, the store's directory. prepare(directory) runs
    before the setup on each side. store_hashed: the setup hashed the
    store's own file (STORE_HASH_COLUMNS).
    """
    clock.fit(len(setup) + len(steps) + 2)
    sides = {}
    for side in ("alone", "batch"):
        directory = str(tmp_path / side)
        db = init_store(directory, clock)
        if prepare is not None:
            prepare(directory)
        for k, step in enumerate(setup, 1):
            clock.at(k)
            code, _, err = run_cli(["--db", db] + [a.format(dir=directory) for a in step])
            assert code == 0, (step, err)
        sides[side] = (directory, db)
    d_a, db_a = sides["alone"]
    refused = len(steps) if refused is None else refused
    for k, step in enumerate(steps[:refused - 1], len(setup) + 1):
        clock.at(k)
        code, _, err = run_cli(["--db", db_a] + [a.format(dir=d_a) for a in step])
        assert code == 0, (step, err)
    d_b, db_b = sides["batch"]
    before = store_hashes(db_b)
    replays = Replays(clock)
    code, records, last, err = run_batch(
        db_b, [[a.format(dir=d_b) for a in s] for s in steps],
        str(tmp_path / "steps.jsonl"), clock=clock, keep_going=keep_going,
        replays=replays, first=len(setup) + 1)
    drop = ()
    if store_hashed:
        drop = STORE_HASH_COLUMNS
        after = store_hashes(db_b)
        assert {k: after.get(k) for k in before} == before, "the batch changed a hash"
    difference = first_difference(
        dump(db_a, directory=d_a, drop=drop),
        dump(db_b, directory=d_b, replays=replays, drop=drop))
    return code, last, difference


# Each source-reading held command, after a first step, on a node whose
# source is the store's own file (setup: the node, hashed alone).
SOURCE_READERS = {
    "hash-sources": ["hash-sources", "--force"],
    "check-stale": ["check-stale"],
    "pin-lines": ["pin-lines", "a", "1", "1"],
    "record-quotes": ["record-quotes", "a"],
    "check-quotes": ["check-quotes"],
    "check-sources": ["check-sources"],
}


def test_the_readers_case_is_refused_at_step_2(tmp_path, clock):
    code, last, difference = refusal_case(
        tmp_path, clock, [],
        [["add", "a", "A", "--source", "store.db"], ["hash-sources"],
         ["add", "b", "B"], ["check-stale"]], refused=2)
    assert code == cli.BATCH_REFUSED_EXIT
    assert last["batch"] == "refused" and last["refused_step"] == 2 and last["run"] == 1
    assert last["node"] == "a" and "depend on how many times the store was saved" in \
        last["reason"]
    assert difference is None, "the store is not what step 1 leaves alone"


@pytest.mark.parametrize("command", sorted(SOURCE_READERS))
def test_each_source_reader_is_refused_on_the_store_file(tmp_path, clock, command):
    setup = [["add", "a", "A citing «some words long enough to be checked»",
              "--source", "store.db"],
             ["hash-sources"]]
    code, last, difference = refusal_case(
        tmp_path, clock, setup, [["add", "z", "Z"], SOURCE_READERS[command]],
        store_hashed=True)
    assert code == cli.BATCH_REFUSED_EXIT, last
    assert last["refused_step"] == 2 and last["node"] == "a"
    assert difference is None


@pytest.mark.parametrize("journal", ["store.db-wal", "store.db-shm"])
def test_a_journal_file_of_the_store_is_refused(tmp_path, clock, journal):
    """Alone, a command reads its sources with the store open, so the
    store's -wal and -shm files exist then and are read; in a batch the
    hold keeps a connection open, so they exist too, and are refused."""
    code, last, difference = refusal_case(
        tmp_path, clock, [["add", "a", "A", "--source", journal]],
        [["add", "z", "Z"], ["hash-sources"]])
    assert code == cli.BATCH_REFUSED_EXIT and last["refused_step"] == 2, last
    assert journal in last["reason"]
    assert difference is None
    # alone, hash-sources reads the file
    db_a = str(tmp_path / "alone" / "store.db")
    code, out, err = run_cli(["--db", db_a, "hash-sources"])
    assert code == 0 and "a" in out, err


def test_a_symbolic_link_to_the_store_is_refused(tmp_path, clock):
    def link(directory):
        os.symlink(os.path.join(directory, "store.db"), os.path.join(directory, "link.db"))

    code, last, difference = refusal_case(
        tmp_path, clock, [["add", "a", "A", "--source", "link.db"]],
        [["add", "z", "Z"], ["hash-sources"]], prepare=link)
    assert code == cli.BATCH_REFUSED_EXIT and last["refused_step"] == 2, last
    assert difference is None


def test_a_repository_source_that_is_the_store_is_refused(tmp_path, clock):
    code, last, difference = refusal_case(
        tmp_path, clock,
        [["add-repo", "here", "{dir}"], ["add", "a", "A", "--source", "here/store.db"]],
        [["add", "z", "Z"], ["hash-sources"]])
    assert code == cli.BATCH_REFUSED_EXIT and last["refused_step"] == 2, last
    assert last["node"] == "a"
    assert difference is None


def test_a_file_of_the_same_name_elsewhere_is_read(tmp_path, clock):
    def other(directory):
        os.makedirs(os.path.join(directory, "other"))
        with open(os.path.join(directory, "other", "store.db"), "w") as f:
            f.write("not a store\n")

    code, last, difference = refusal_case(
        tmp_path, clock,
        [["add-repo", "there", "{dir}/other"], ["add", "a", "A", "--source", "there/store.db"]],
        [["add", "z", "Z"], ["hash-sources"], ["check-stale"], ["add", "y", "Y"]],
        prepare=other)
    assert code == 0 and last["batch"] == "done", last
    # refusal_case runs all but the last step alone; run the last one too
    d_a = str(tmp_path / "alone")
    clock.at(6)
    run_cli(["--db", os.path.join(d_a, "store.db"), "add", "y", "Y"])
    difference = first_difference(dump(os.path.join(d_a, "store.db"), directory=d_a),
                                  dump(str(tmp_path / "batch" / "store.db"),
                                       directory=str(tmp_path / "batch")))
    assert difference is None


def test_keep_going_does_not_pass_a_refusal(tmp_path, clock):
    code, last, difference = refusal_case(
        tmp_path, clock, [["add", "a", "A", "--source", "store.db"]],
        [["add", "z", "Z"], ["hash-sources"], ["add", "y", "Y"]], keep_going=True,
        refused=2)
    assert code == cli.BATCH_REFUSED_EXIT
    assert last["batch"] == "refused" and last["run"] == 1 and last["steps"] == 3
    assert difference is None


def test_outside_a_batch_the_store_file_is_read(tmp_path):
    db = init_store(str(tmp_path / "s"))
    code, _, err = run_cli(["--db", db, "add", "a", "A", "--source", "store.db"])
    assert code == 0, err
    code, out, err = run_cli(["--db", db, "hash-sources"])
    assert code == 0 and "a" in out, err


# --- the checker of the held network ----------------------------------------

def checked_network(tmp_path):
    db = init_store(str(tmp_path / "s"))
    for step in (["add", "a", "A"], ["add", "b", "B", "--sl", "a"],
                 ["add", "c", "C", "--sl", "later"]):
        code, _, err = run_cli(["--db", db] + step)
        assert code == 0, err
    store = Storage(db)
    try:
        return store.load()
    finally:
        store.close()


CHECKER_CASES = {
    "nothing changed": (lambda net: None, None),
    "a column a load fills": (lambda net: setattr(net.nodes["a"], "source_url", None),
                              "node a"),
    "metadata holding a tuple": (lambda net: net.nodes["a"].metadata.update(k=("x",)),
                                 "node a"),
    "metadata holding an integer key": (lambda net: net.nodes["a"].metadata.update(k={1: "x"}),
                                        "node a"),
    "metadata holding True for 1": (lambda net: net.nodes["a"].metadata.update(k=True),
                                    None),
    "the retraction mark on an IN node": (
        lambda net: net.nodes["a"].metadata.update(_retracted=True), "node a"),
    "a dependent a load would not rebuild": (
        lambda net: net.nodes["b"].dependents.add("a"), "node b"),
    "a pending reference a load would not build": (
        lambda net: net._pending_references().setdefault("ghost", set()).add("a"),
        "pending references"),
    "an unsettled mark a load would not read": (
        lambda net: net._unsettled_marks().add("a"), "unsettled ids"),
}


@pytest.mark.parametrize("case", sorted(CHECKER_CASES))
def test_the_round_trip_checker_reports_each_difference(tmp_path, case):
    change, expected = CHECKER_CASES[case]
    net = checked_network(tmp_path)
    net._pending_references()
    net._unsettled_marks()
    change(net)
    found = round_trip_differences(net, str(tmp_path))
    if case == "metadata holding True for 1":
        # True survives JSON as true; the type is kept, nothing to report
        assert found == []
        assert typed(True) != typed(1)
    elif expected is None:
        assert found == []
    else:
        assert any(expected in f for f in found), found


# --- output in the encoding of the stream -----------------------------------

@pytest.mark.parametrize("keep_going", [False, True])
def test_a_print_the_encoding_cannot_hold_fails_as_alone(tmp_path, keep_going):
    """Under an ASCII output encoding, add-justification prints an arrow and
    explain a dash: each fails at that print alone and in the batch."""
    env = dict(os.environ, PYTHONIOENCODING="ascii")
    steps = [["add", "w", "W"], ["add-justification", "w", "--sl", "u"], ["explain", "w"]]
    dirs = {}
    for side in ("alone", "batch"):
        d = str(tmp_path / side)
        os.makedirs(d)
        db = os.path.join(d, "store.db")
        for step in (["init"], ["add", "u", "U"]):
            assert process(db, step, d)[0] == 0
        dirs[side] = (d, db)
    d_a, db_a = dirs["alone"]
    alone = []
    for step in steps:
        p = subprocess.run(COMMAND + ["--db", db_a] + step, capture_output=True, env=env,
                           cwd=d_a)
        alone.append((p.returncode, p.stdout.decode("ascii"), p.stderr.decode("ascii")))
        if p.returncode != 0 and not keep_going:
            break
    assert [a[0] for a in alone] == ([0, 1, 1] if keep_going else [0, 1])
    # the arrow is printed after add-justification's save: alone's store
    # holds the justification
    conn = sqlite3.connect(db_a)
    try:
        assert conn.execute("SELECT antecedents_json FROM justifications "
                            "WHERE node_id = 'w'").fetchall() == [('["u"]',)]
    finally:
        conn.close()
    d_b, db_b = dirs["batch"]
    text = "".join(json.dumps(s) + "\n" for s in steps).encode("ascii")
    p = subprocess.run(COMMAND + ["--db", db_b, "batch", "-"]
                       + (["--keep-going"] if keep_going else []),
                       input=text, capture_output=True, env=env, cwd=d_b)
    lines = [json.loads(line) for line in p.stdout.decode("ascii").splitlines()]
    records = lines[:-1]
    assert p.returncode == 1 and len(records) == len(alone)
    for (a_code, a_out, a_err), rec in zip(alone, records):
        assert rec["exit"] == a_code
        assert rec["stdout"] == a_out
        assert normal_output(rec["stderr"], d_b) == normal_output(a_err, d_a)
    difference = first_difference(dump(db_a, exact_clock=False, directory=d_a),
                                  dump(db_b, exact_clock=False, directory=d_b))
    assert difference is None, difference


# --- the clocks of a rebuilt hold -------------------------------------------

def test_a_rebuilt_hold_writes_the_rebuild_times(tmp_path, clock):
    """The departure as it is: the steps a rebuild runs again write the
    rebuild's times, in the order alone gives, and print the first run's
    output; nothing else differs from alone."""
    steps = [["add", "a", "A"], ["tag", "a", "t"], ["add", "b", "B"],
             ["add", "c", "C", "--sl", "b"], ["retract", "missing"], ["status"]]
    clock.fit(len(steps))
    dir_a = str(tmp_path / "alone")
    db_a = init_store(dir_a, clock)
    alone = run_alone(db_a, steps, clock, keep_going=True)
    assert [r[0] for r in alone] == [0, 0, 0, 0, 1, 0]
    dir_b = str(tmp_path / "batch")
    db_b = init_store(dir_b, clock)
    replays = Replays(clock)
    code, records, last, err = run_batch(db_b, steps, str(tmp_path / "steps.jsonl"),
                                         clock=clock, keep_going=True, replays=replays)
    assert last["holds_rebuilt"] == 1 and replays.runs == {(5, 1): 3, (5, 2): 4}

    def created(db):
        conn = sqlite3.connect(db)
        try:
            return dict(conn.execute("SELECT id, created_at FROM nodes"))
        finally:
            conn.close()

    def at(seconds):
        return (Clock.BASE + _dt.timedelta(seconds=seconds)).isoformat(timespec="seconds")

    sp = clock.spacing
    assert created(db_a) == {"a": at(sp), "b": at(3 * sp), "c": at(4 * sp)}
    assert created(db_b) == {"a": at(sp), "b": at(5 * sp + 1), "c": at(5 * sp + 2)}
    for nodes in (created(db_a), created(db_b)):
        assert nodes["a"] < nodes["b"] < nodes["c"]
    assert [r["stdout"] for r in records[2:4]] == [a[1] for a in alone[2:4]]
    difference = first_difference(dump(db_a, directory=dir_a),
                                  dump(db_b, replays=replays, directory=dir_b))
    assert difference is None, difference
    assert replays.order_kept()
