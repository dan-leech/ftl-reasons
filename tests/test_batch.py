"""The batch command: many commands on one store in one process.

The contract: wherever a batch stops, the store and what each step
printed are what the steps run so far leave when each runs alone (its
own process, its own load and save). It is checked on seeded random
sequences that mix commands run under a hold (cli.BATCH_HELD_COMMANDS)
with commands run with no hold open and with steps that fail in each way
a step can fail, in stop mode (the batch and the run alone stop at the
first failed step) and in keep-going mode (both go on). The in-process
runs use one clock for both sides, advanced by step, so clock columns
are compared exactly. One test runs each step alone in its own process.

The law is shown to go red when a command whose route the hold does not
cover is put on the held list, each in a state where the difference
shows. After every held step the held network is compared with what a
save and a load of it give back.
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
# (reasons/storage.py SCHEMA and EMBEDDINGS_SCHEMA). Under the shared clock
# of the in-process tests they are compared exactly; between processes
# (test_equality_between_processes) only as set or empty, since two runs
# read two clocks.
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
# Rows of network_meta whose value is the time of a save (save() sets
# meta["updated_at"] = now; Storage() sets both for a new store): a store
# saved once per step and one saved once per hold are saved at other
# times, so these are compared as set or empty in every test.
SAVE_TIME_META_KEYS = {"created_at", "updated_at"}

# Surrogate keys that every save() reassigns: save() deletes the rows and
# inserts them again, and AUTOINCREMENT never reuses a number. Left out by
# name; the order of the rows they define is kept (ORDER BY rowid).
REASSIGNED_KEYS = {
    ("justifications", "rowid"): "rowid INTEGER PRIMARY KEY AUTOINCREMENT,",
    ("propagation_log", "rowid"): "rowid INTEGER PRIMARY KEY AUTOINCREMENT,",
    ("node_sources", "rowid"): "rowid INTEGER PRIMARY KEY AUTOINCREMENT,",
}
# The table where SQLite keeps the AUTOINCREMENT counters named above.
LEFT_OUT_TABLES = {"sqlite_sequence"}

CLOCK = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d(:\d\d(\.\d+)?)?(\+00:00|Z)?")
# add-source prints the rowid of the node_sources row it inserted, one of
# the REASSIGNED_KEYS above.
SOURCE_ID = re.compile(r"^Added source #\d+ to ", re.M)


# --- one clock for both sides ---------------------------------------------

class Clock:
    """A clock that reads step * 10 seconds after a fixed time."""

    def __init__(self):
        self.step = 0

    def now(self):
        return (_dt.datetime(2026, 1, 1, tzinfo=_dt.timezone.utc)
                + _dt.timedelta(seconds=10 * self.step))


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
            clock.step = k
        results.append(run_cli(["--db", db] + step))
        if results[-1][0] != 0 and not keep_going:
            break
    return results


def run_batch(db, steps, steps_file, clock=None, keep_going=False, check_rounds=None):
    """(exit code, step records, last line, stderr) of one batch.

    With a clock, each step reads the time of its number, also when a
    rebuilt hold runs it again. With check_rounds (a list), every held
    step that leaves a hold open is followed by a comparison of the held
    network with its save and load; differences are appended.
    """
    numbers = {}
    real = cli._run_batch_step

    def step(args):
        if clock is not None:
            clock.step = numbers.setdefault(id(args), len(numbers) + 1)
        result = real(args)
        if check_rounds is not None and api.hold_open(db):
            hold = api._holds[api._hold_key(db)]
            if hold.network is not None and not hold.failed:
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
    last = lines[-1] if lines and "batch" in lines[-1] else None
    assert len(lines) == len(records) + 1, "standard output holds a line that is not a record"
    return code, records, last, err


# --- the store as rows ------------------------------------------------------

def dump(db, exact_clock=True):
    """Every table of the store as {table: [row, ...]} in rowid order."""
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
                # a WITHOUT ROWID table (the full-text index keeps two)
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
                    if not exact_clock:
                        if (table, col) in CLOCK_COLUMNS:
                            value = bool(value)
                        elif isinstance(value, str):
                            value = CLOCK.sub("<time>", value)
                    kept.append((col, value))
                if table == "network_meta" and row[0] in SAVE_TIME_META_KEYS:
                    kept = [("key", row[0]), ("value", bool(row[1]))]
                rows.append(tuple(kept))
            result[table] = rows
        return result
    finally:
        conn.close()


def normal_output(text, directory, exact_clock=True):
    """A step's output with the paths of its side, the rowids add-source
    prints and, in an export, the save-time keys of the store's meta made
    alike."""
    if text.startswith("{"):
        try:
            exported = json.loads(text)
        except ValueError:
            exported = None
        if isinstance(exported, dict) and isinstance(exported.get("meta"), dict):
            for key in SAVE_TIME_META_KEYS & set(exported["meta"]):
                exported["meta"][key] = bool(exported["meta"][key])
            text = json.dumps(exported, indent=2)
    text = SOURCE_ID.sub("Added source #<rowid> to ", text.replace(directory, "<dir>"))
    return text if exact_clock else CLOCK.sub("<time>", text)


def export_of(db, clock=None):
    if clock is not None:
        clock.step = 100000
    code, out, err = run_cli(["--db", db, "export", "--output", "-"])
    assert code == 0, err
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

def network_state(net):
    nodes = {}
    for nid, n in net.nodes.items():
        nodes[nid] = (
            n.text, n.truth_value, n.supporting_justification, n.source, n.source_url,
            n.source_hash, n.text_hash, n.date, json.dumps(n.metadata, sort_keys=True),
            n.created_at, n.updated_at, n.reviewed_at, n.verified_at, n.retracted_at,
            sorted(n.dependents),
            [(j.type, list(j.antecedents), list(j.outlist), j.label, j.content_hash,
              sorted(j.link_hashes.items())) for j in n.justifications])
    return {
        "node order": list(net.nodes),
        "nodes": nodes,
        "nogoods": [(g.id, list(g.nodes), g.discovered, g.resolution) for g in net.nogoods],
        "repos": dict(net.repos),
        "log": [dict(e) for e in net.log],
        "meta": {k: v for k, v in net.meta.items() if k != "updated_at"},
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
            steps += self.emit(kind)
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
        clock.step = k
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
    exact = clock is not None
    dir_b = str(tmp_path / "batch")
    db_b = init_store(dir_b)
    code, records, last, err = run_batch(db_b, steps, str(tmp_path / "steps.jsonl"),
                                         clock=clock, keep_going=keep_going,
                                         check_rounds=round_trips)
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
        elif normal_output(rec["stdout"], dir_b, exact) != normal_output(a_out, dir_a, exact):
            found.append(f"step {i} {step}: standard output differs")
        elif normal_output(rec["stderr"], dir_b, exact) != normal_output(a_err, dir_a, exact):
            found.append(f"step {i} {step}: standard error differs")
    difference = first_difference(dump(db_a, exact), dump(db_b, exact))
    if difference:
        found.append(f"store differs: {difference}")
    if exact:
        where = first_json_difference(export_of(db_a, clock), export_of(db_b, clock))
        if where:
            found.append(f"export differs at {where}")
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
    dir_a = str(tmp_path / "alone")
    db_a = init_store(dir_a)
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
    dir_a = str(tmp_path / "alone")
    db_a = init_store(dir_a)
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
        db = init_store(str(tmp_path / f"v{seed}"))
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
    db_a = init_store(dir_a)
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


@pytest.mark.parametrize("seed", SEEDS)
def test_equality_between_processes(tmp_path, clock, seed):
    """Each step alone in its own process, the batch in one process."""
    src = str(tmp_path / "src")
    gen = Generator(seed + 200, src, make_sources(src))
    planned = gen.short_sequence(16)
    generate_alone(planned, init_store(str(tmp_path / "gen")), clock)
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
    for k, (step, a, rec) in enumerate(zip(steps, alone, records), 1):
        assert rec["exit"] == a[0], (k, step)
        assert normal_output(rec["stdout"], d_b, False) == normal_output(a[1], d_a, False), (k, step)
        assert normal_output(rec["stderr"], d_b, False) == normal_output(a[2], d_a, False), (k, step)
    difference = first_difference(dump(db_a, exact_clock=False), dump(db_b, exact_clock=False))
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


def test_what_a_subscriber_prints_stays_off_standard_output(tmp_path, monkeypatch):
    db = init_store(str(tmp_path / "s"))
    monkeypatch.setattr(api.pubsub, "has_subscribers", lambda path: True)
    monkeypatch.setattr(api.pubsub, "publish", lambda events, path: print("a subscriber"))
    code, records, last, err = run_batch(db, [["add", "a", "A"], ["status"]],
                                         str(tmp_path / "steps.jsonl"))
    assert code == 0 and last["saves"] == 1
    assert "a subscriber" in err


def test_lines_are_ascii_whatever_the_output_encoding(tmp_path):
    d = str(tmp_path / "s")
    os.makedirs(d)
    db = os.path.join(d, "store.db")
    assert process(db, ["init"], d)[0] == 0
    env = dict(os.environ, PYTHONIOENCODING="ascii")
    text = json.dumps(["add", "a", "Caf\u00e9 \u00abquoted\u00bb"]) + "\n" + '["show", "a"]\n'
    p = subprocess.run(COMMAND + ["--db", db, "batch", "-"], input=text.encode("utf-8"),
                       capture_output=True, env=env, cwd=d)
    assert p.returncode == 0, p.stderr
    out = p.stdout.decode("ascii")
    assert "Caf\u00e9" in json.loads(out.splitlines()[1])["stdout"]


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
