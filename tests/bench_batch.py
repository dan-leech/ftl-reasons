"""Timing of the batch command against one process per command.

Not a test (pytest collects test_*.py only). Run from the repository root:

    uv run python tests/bench_batch.py

It builds a store of about 2000 nodes in a temporary directory, then times
(1) 2000 adds: a sample of 10 run as one process each, and all 2000 as one
batch; (2) 2000 adds, 1500 tag steps and 600 set-metadata steps as one
batch, against a sample of 10 of each kind run as one process each;
(3) the cost of refusing a read of the store's own file in a batch
(api.StoreFileRead): 2000 adds citing 200 source files, then 500 pin-lines
and 100 record-quotes steps, each reading its node's file, as one batch,
with the check and with the audit hook that makes it turned off. The
numbers are this machine's, not a law.
"""

import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time

COMMAND = [sys.executable, "-c", "from reasons.cli import main; main()"]


def reasons(db, *args, stdin=None):
    result = subprocess.run(COMMAND + ["--db", db] + list(args), input=stdin,
                            capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"reasons {args[:2]} exited {result.returncode}: "
                         f"{result.stderr[-500:]}")
    return result


def batch(db, steps, command=None):
    text = "".join(json.dumps(step) + "\n" for step in steps)
    start = time.perf_counter()
    if command is None:
        reasons(db, "batch", "-", stdin=text)
    else:
        result = subprocess.run(command + ["--db", db, "batch", "-"], input=text,
                                capture_output=True, text=True)
        if result.returncode != 0:
            raise SystemExit(f"batch exited {result.returncode}: {result.stderr[-500:]}")
    return time.perf_counter() - start


# The command line with the audit hook of api.StoreFileRead turned off: the
# map of held store files it reads is replaced by one that stays empty.
UNCHECKED = [sys.executable, "-c",
             "import reasons.api as a\n"
             "class Empty(dict):\n"
             "    def __setitem__(self, key, value): pass\n"
             "a._held_store_files = Empty()\n"
             "from reasons.cli import main; main()"]


def source_reads(d):
    """A store of 2000 nodes citing 200 files, and 600 steps that read them."""
    docs = os.path.join(d, "docs")
    os.makedirs(docs)
    for k in range(200):
        with open(os.path.join(docs, f"doc{k}.md"), "w") as f:
            f.write("".join(f"Line {i} of document {k} states the value {k + i}.\n"
                            for i in range(1, 40)))
    db = os.path.join(d, "reads.db")
    reasons(db, "init")
    built = [["add-repo", "docs", docs]]
    for i in range(2000):
        k = i % 200
        built.append(["add", f"z{i}", f"Claim {i} citing \u00abLine 3 of document {k} "
                      f"states the value {k + 3}.\u00bb", "--source", f"docs/doc{k}.md"])
    batch(db, built)
    steps = [["pin-lines", f"z{i}", "2", "4"] for i in range(500)]
    steps += [["record-quotes", f"z{i}"] for i in range(500, 600)]
    return db, steps


def one_process_each(db, steps):
    start = time.perf_counter()
    for step in steps:
        reasons(db, *step)
    return (time.perf_counter() - start) / len(steps)


def adds(prefix, count, base):
    steps = []
    for i in range(count):
        nid = f"{prefix}{i}"
        if i % 3 == 0 or i < 2:
            steps.append(["add", nid, f"Premise {prefix} {i} about item {i % 97}"])
        else:
            steps.append(["add", nid, f"Derived {prefix} {i} from earlier items",
                          "--sl", f"{prefix}{i - 1},{base}{i % 1000}"])
    return steps


def main():
    with tempfile.TemporaryDirectory() as d:
        db = os.path.join(d, "store.db")
        reasons(db, "init")
        built = batch(db, adds("b", 2000, "b"))
        print(f"store of 2000 nodes built by one batch in {built:.1f} s")

        sample = one_process_each(db, adds("s", 10, "b"))
        print(f"add, one process each (sample of 10): {sample:.3f} s a call, "
              f"{sample * 2000:.0f} s for 2000 by extrapolation")
        took = batch(db, adds("x", 2000, "b"))
        print(f"2000 adds in one batch: {took:.1f} s, {took / 2000 * 1000:.1f} ms a step")

        mixed = adds("y", 2000, "b")
        mixed += [["tag", f"y{i}", f"topic:t{i % 7}"] for i in range(1500)]
        mixed += [["set-metadata", f"y{i}", "owner", f"o{i % 5}"] for i in range(600)]
        tag_each = one_process_each(db, [["tag", f"b{i}", "topic:s"] for i in range(10)])
        meta_each = one_process_each(db, [["set-metadata", f"b{i}", "owner", "s"]
                                          for i in range(10)])
        estimate = sample * 2000 + tag_each * 1500 + meta_each * 600
        print(f"tag, one process each (sample of 10): {tag_each:.3f} s a call; "
              f"set-metadata: {meta_each:.3f} s a call")
        took = batch(db, mixed)
        print(f"2000 adds, 1500 tag, 600 set-metadata in one batch: {took:.1f} s "
              f"(one process each, by extrapolation: {estimate:.0f} s)")

        conn = sqlite3.connect(db)
        try:
            total = conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
            tagged = conn.execute("SELECT COUNT(*) FROM node_tags "
                                  "WHERE node_id LIKE 'y%'").fetchone()[0]
            owned = conn.execute("SELECT COUNT(*) FROM nodes WHERE id LIKE 'y%' "
                                 "AND metadata_json LIKE '%\"owner\"%'").fetchone()[0]
        finally:
            conn.close()
        print(f"in the store at the end: {total} nodes (expected 6010), "
              f"{tagged} tags on y nodes (1500), {owned} y nodes with an owner (600)")
        if (total, tagged, owned) != (6010, 1500, 600):
            raise SystemExit("the store does not hold what the batches wrote")

        db, steps = source_reads(d)
        times = {}
        for name, command in (("checked", None), ("unchecked", UNCHECKED)):
            copy = os.path.join(d, f"{name}.db")
            shutil.copy(db, copy)
            times[name] = batch(copy, steps, command)
        print(f"500 pin-lines and 100 record-quotes on 2000 nodes citing 200 files, one "
              f"batch: {times['checked']:.2f} s with the store-file check, "
              f"{times['unchecked']:.2f} s without")


if __name__ == "__main__":
    main()
