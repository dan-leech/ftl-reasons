"""Timing of the batch command against one process per command.

Not a test (pytest collects test_*.py only). Run from the repository root:

    uv run python tests/bench_batch.py

It builds a store of about 2000 nodes in a temporary directory, then times
(1) 2000 adds: a sample of 10 run as one process each, and all 2000 as one
batch; (2) 2000 adds, 1500 tag steps and 600 set-metadata steps as one
batch, against a sample of 10 of each kind run as one process each. The
numbers are this machine's, not a law.
"""

import json
import os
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


def batch(db, steps):
    text = "".join(json.dumps(step) + "\n" for step in steps)
    start = time.perf_counter()
    reasons(db, "batch", "-", stdin=text)
    return time.perf_counter() - start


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


if __name__ == "__main__":
    main()
