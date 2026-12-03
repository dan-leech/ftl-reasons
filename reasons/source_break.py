"""Break a node whose ground in its source changed, and restore it on review.

The ground of a node is what it rests on in its source file:

    pin     the text of the node's pinned lines (pin-lines), by its lines
            hash (CRLF read as LF)
    file    the node's source file, once it was read (the node has a
            source hash or a lines hash)

Verdicts on a pinned node whose text no longer stands at its lines:

    moved     the pinned commit can be read, and git's line mapping from
              that commit to the file as it is now (the working tree) leaves
              every pinned line unchanged at other numbers, where the text
              stands; re-pinned under --retract when the file is as
              committed at HEAD
    drifted   the pinned commit cannot be read (no commit, a commit the
              repository does not hold, a file outside git), and the text
              stands exactly once elsewhere in the file; reported with the
              pin it would take, never broken and never re-pinned by itself
    broken    a pinned line was touched by the mapping, or the text stands
              nowhere or more than once without a readable commit

A source is resolved only through the store's directory and the registered
repositories. A root is trusted when it holds at least one of the sources
the store cites under it. A file that is not there under a trusted root is
gone (a break) only where git's history, reachable from HEAD, records that
it was there and was removed (see _removal_recorded); absence alone leaves it
unresolved. Under an untrusted or missing root every source is unresolved:
reported, never broken. A node with only a whole-file hash is reported when
the file changed, never broken: any edit of the file changes that hash.

A quotation in the node's text (see check_quotes) is part of its ground
once it was seen: check_sources(retract=True), an accepted review and
record_quotes record the quotations found (metadata ``quotations_seen``,
beside the pin); record_quotes also takes the record from data, so that a
store rebuilt at every build carries it. A seen quotation no longer found in
the node's sources breaks the node, whatever the pin's verdict; one never
seen is reported as unverified and breaks nothing.

``check_sources(retract=True)`` retracts each IN node whose ground is
broken, with the evidence recorded in metadata ``source_break`` and a
retraction token (see Network.restore); dependents follow by the normal
cascade. ``review_source`` shows the old and new text; with accept it
re-pins the node and restores it if this module retracted it and nothing
retracted it since.
"""

import hashlib
import re
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .check_quotes import FOUND, FOUND_ELSEWHERE, MISSING, check_quotes, extract_quotations
from .check_stale import (
    _text_lines,
    map_lines_through_hunks,
    parse_diff_hunks_full,
    parse_pinned_lines,
)
from .network import Network

AWAITING = "awaiting_review"
REVIEWED = "reviewed"
KEPT_OUT = "kept_out"
# Set by Network._clear_retraction: another command ended the retraction the
# break made (assert, add-justification, convert-to-premise, a sync that
# brings the node IN), so the record no longer awaits a review.
ENDED = "ended"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# --- Where a source is, and which roots are trusted ---


def source_root(
    source: str,
    repos: dict[str, Path] | None,
    db_dir: Path | None,
    agent: str | None = None,
) -> tuple[Path | None, Path | None, str]:
    """The root a source resolves against and the file it names there.

    Only the store's directory and the registered repositories are roots;
    the current directory is not. An absolute source's root is its own
    directory. Returns (root, path, why), root None (with
    why) when no root can be named.
    """
    repos = repos or {}
    if Path(source).is_absolute():
        path = Path(source)
        if not path.parent.is_dir():
            return None, None, f"directory {path.parent} is missing"
        return path.parent, path, ""
    if agent and agent in repos and (Path(repos[agent]) / source).is_file():
        return Path(repos[agent]), Path(repos[agent]) / source, ""
    parts = source.split("/", 1)
    if len(parts) < 2:
        if db_dir is None:
            return None, None, "the store's directory is not known"
        return db_dir, db_dir / source, ""
    name, rel = parts
    if name in repos:
        root = Path(repos[name])
        if not root.is_dir():
            return None, None, f"registered path of repository {name} is missing: {root}"
        return root, root / rel, ""
    if db_dir is not None and (db_dir / name).is_dir():
        return db_dir / name, db_dir / source, ""
    return None, None, f"repository {name} is not registered"


def _agrees(node, path: Path, reader: "_Reader") -> bool:
    """Whether the file still holds what the store recorded of the node's ground.

    The pinned text anywhere in the file (fresh, moved or drifted), a
    recorded quotation found in it, or else the whole-file hash.
    """
    meta = node.metadata or {}
    pinned = parse_pinned_lines(meta.get("pinned_lines"))
    lines_hash = meta.get("pinned_lines_hash") if pinned else None
    if lines_hash:
        lines = reader.lines(path)
        if lines is not None and reader.starts(path, lines, pinned[1] - pinned[0] + 1,
                                               lines_hash):
            return True
    seen = meta.get("quotations_seen") or []
    if seen:
        from .check_quotes import CollapsedText, split_pieces
        text = CollapsedText(reader.data(path).decode("utf-8", errors="replace"))
        for quote in seen:
            pieces = split_pieces(quote, 1) or [quote]
            if all(line is not None for line in text.find_sequence(pieces)):
                return True
    if node.source_hash:
        current = hashlib.sha256(reader.data(path)).hexdigest()
        old = node.source_hash
        return current == old or (len(old) == 16 and current.startswith(old))
    return False


def trusted_roots(network: Network, repos: dict[str, Path] | None,
                  db_dir: Path | None, reader: "_Reader | None" = None) -> set[Path]:
    """Roots holding a cited source that still agrees with what the store recorded.

    A root is trusted when one of the sources cited under it is there and
    agrees: its pinned text stands somewhere in it, or its whole-file hash
    is unchanged (see _agrees), or else the root's git repository holds the
    node's pinned commit and that commit holds the pinned text. Files that
    merely bear a cited name make no root trusted. The cost: a root outside
    git (or without readable pinned commits) in which every cited file has
    changed is not trusted, and its sources are unresolved until one of them
    is reviewed or re-pinned.
    """
    reader = reader or _Reader()
    cited: dict[Path, list[tuple]] = {}
    for node in network.nodes.values():
        if not node.source:
            continue
        root, path, _ = source_root(node.source, repos, db_dir,
                                    (node.metadata or {}).get("agent"))
        if root is not None and path.is_file():
            cited.setdefault(root, []).append((node, path))
    trusted: set[Path] = set()
    pending: dict[Path, list[tuple]] = {}
    for root, items in cited.items():
        if any(_agrees(node, path, reader) for node, path in items):
            trusted.add(root)
        else:
            pending[root] = items
    # By the pinned commit: one git process per repository.
    by_git: dict[Path, list[tuple]] = {}
    for root, items in pending.items():
        for node, path in items:
            meta = node.metadata or {}
            if meta.get("pinned_sha") and meta.get("pinned_lines_hash"):
                git_root = reader.root(path.parent)
                if git_root is not None:
                    by_git.setdefault(git_root, []).append((root, node, path))
    for git_root, items in by_git.items():
        requests = {f"{node.metadata['pinned_sha']}:{_rel(git_root, path)}"
                    for _, node, path in items}
        blobs = reader.blobs(git_root, sorted(requests))
        for root, node, path in items:
            if root in trusted:
                continue
            blob = blobs.get(f"{node.metadata['pinned_sha']}:{_rel(git_root, path)}")
            lines = _text_lines(blob) if blob is not None else None
            pinned = parse_pinned_lines(node.metadata.get("pinned_lines"))
            if lines is not None and pinned and node.metadata["pinned_lines_hash"] in \
                    reader.index_of(lines, pinned[1] - pinned[0] + 1):
                trusted.add(root)
    return trusted


def locate_source(
    source: str,
    repos: dict[str, Path] | None,
    db_dir: Path | None,
    agent: str | None,
    trusted: set[Path],
    reader: "_Reader | None" = None,
    node=None,
) -> tuple[str, Path | None, str]:
    """("found", file, ""), ("gone", root, why) or ("unresolved", None, why).

    Only under a trusted root (see trusted_roots) is a file found or gone;
    under any other root, or with no root, a source is unresolved, whether
    or not a file of its name is there. A file that is not there is gone
    only where git records the removal of the file of node, the node whose
    source this is (see _removal_recorded). Absence alone is unresolved:
    a root trusted by one agreeing file may be another directory, or an
    older checkout, in which the other cited files never were.
    """
    root, path, why = source_root(source, repos, db_dir, agent)
    if root is None:
        return "unresolved", None, why
    if root not in trusted:
        return "unresolved", None, (f"no source cited under {root} is there and agrees "
                                    "with the store")
    if path.is_file():
        return "found", path, ""
    reader = reader or _Reader()
    git_root = reader.root(path.parent)
    if git_root is not None and node is not None:
        rel = (path.parent.resolve() / path.name).relative_to(git_root).as_posix()
        recorded = _removal_recorded(node, git_root, rel, reader)
        if recorded:
            return "gone", root, f"{path.name} is not in {path.parent}"
        if recorded is None:
            return "unresolved", None, (
                f"{path.name} is absent from {path.parent}; a commit removed a file at that "
                "path, but the node's record does not show it was this file")
    return "unresolved", None, (f"{path.name} is absent from {path.parent} and no commit "
                                "reachable from HEAD records its removal")


def _removal_recorded(node, git_root: Path, rel: str, reader: "_Reader") -> bool | None:
    """Whether git records that the node's file was at rel and was removed.

    The node's pinned commit names its file: that commit must hold a file
    at rel and HEAD, its descendant, none (see _Reader.removed). Without a
    pinned commit, a file that history held at rel before its removal (see
    _Reader.once_held) must have the node's whole-file hash: only the same
    content at the same path is taken for the node's file. Pinned text is
    not asked for: one line may stand in another file by accident. None
    when a commit removed a file at rel that is not shown to be the node's
    (a file put again at a removed path and never committed; a hash of an
    older version; a node with no whole-file hash).
    """
    meta = node.metadata or {}
    if meta.get("pinned_sha"):
        return reader.removed(git_root, rel, meta["pinned_sha"])
    held = reader.once_held(git_root, rel)
    old = node.source_hash
    for blob in held:
        current = hashlib.sha256(blob).hexdigest()
        if old and (current == old or (len(old) == 16 and current.startswith(old))):
            return True
    return None if held else False


# --- Reading files and git, once per file and once per repository and commit ---


class _Reader:
    """Files read once per run, and git asked once per repository and commit."""

    def __init__(self):
        self._bytes: dict[Path, bytes] = {}
        self._index: dict[tuple, dict[str, list[int]]] = {}
        self._roots: dict[Path, Path | None] = {}
        self._heads: dict[Path, str] = {}
        self._removed: dict[tuple, bool] = {}
        self._ancestors: dict[tuple, bool] = {}
        self._once_held: dict[tuple, list[bytes]] = {}

    def data(self, path: Path) -> bytes:
        if path not in self._bytes:
            self._bytes[path] = path.read_bytes()
        return self._bytes[path]

    def lines(self, path: Path) -> list[bytes] | None:
        return _text_lines(self.data(path))

    @staticmethod
    def index_of(lines: list[bytes], width: int) -> dict[str, list[int]]:
        """hash of each window of width lines -> the 1-based starts holding it."""
        index: dict[str, list[int]] = {}
        for start in range(1, len(lines) - width + 2):
            h = hashlib.sha256(b"\n".join(lines[start - 1:start - 1 + width])).hexdigest()
            index.setdefault(h, []).append(start)
        return index

    def starts(self, key, lines: list[bytes], width: int, lines_hash: str) -> list[int]:
        if (key, width) not in self._index:
            self._index[(key, width)] = self.index_of(lines, width)
        return self._index[(key, width)].get(lines_hash, [])

    def root(self, directory: Path) -> Path | None:
        """The git work tree holding directory, found by walking up to a .git entry."""
        directory = directory.resolve()
        if directory not in self._roots:
            found = None
            for candidate in (directory, *directory.parents):
                if (candidate / ".git").exists():
                    found = candidate
                    break
            self._roots[directory] = found
        return self._roots[directory]

    def head(self, root: Path | None) -> str:
        if root is None:
            return ""
        if root not in self._heads:
            try:
                result = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                        text=True, cwd=str(root), timeout=30)
                self._heads[root] = result.stdout.strip() if result.returncode == 0 else ""
            except (subprocess.TimeoutExpired, OSError):
                self._heads[root] = ""
        return self._heads[root]

    @staticmethod
    def _batch(root: Path, mode: str, requests: list[str]) -> bytes | None:
        try:
            result = subprocess.run(["git", "cat-file", mode], cwd=str(root),
                                    input="".join(r + "\n" for r in requests).encode(),
                                    capture_output=True, timeout=300)
        except (subprocess.TimeoutExpired, OSError):
            return None
        return result.stdout

    def commits(self, root: Path, shas: list[str]) -> set[str]:
        """Those of shas that name a commit the repository holds (one git process)."""
        shas = sorted(set(shas))
        out = self._batch(root, "--batch-check", [f"{s}^{{commit}}" for s in shas]) if shas else b""
        valid = set()
        for sha, line in zip(shas, (out or b"").decode(errors="replace").splitlines()):
            parts = line.split()
            if len(parts) == 3 and parts[1] == "commit":
                valid.add(sha)
        return valid

    def blobs(self, root: Path, requests: list[str]) -> dict[str, bytes | None]:
        """Contents of "rev:path" objects, by one git cat-file --batch process."""
        found: dict[str, bytes | None] = {r: None for r in requests}
        out = self._batch(root, "--batch", requests) if requests else None
        if out is None:
            return found
        pos = 0
        for request in requests:
            end = out.find(b"\n", pos)
            if end < 0:
                break
            header = out[pos:end].split()
            pos = end + 1
            if len(header) == 3 and header[1] not in (b"missing", b"ambiguous"):
                size = int(header[2])
                found[request] = out[pos:pos + size] if header[1] == b"blob" else None
                pos += size + 1
        return found

    def removed(self, root: Path, rel: str, sha: str) -> bool:
        """Whether commit sha records that rel was there and HEAD that it is not now.

        rel is a file in the tree of commit sha, sha is an ancestor of HEAD,
        and rel is not in HEAD's tree: the file was removed, or renamed
        away, by a commit since. A file deleted in the working tree alone
        is still in HEAD's tree, so its removal is not recorded; nor is
        that of a path sha never held, or of a commit HEAD does not descend
        from. False when git cannot be asked. Asked once per path and
        commit: one cat-file process, then at most one ancestry query (one
        per commit).
        """
        key = (root, rel, sha)
        if key not in self._removed:
            self._removed[key] = (
                self._kinds(root, [f"HEAD:{rel}", f"{sha}:{rel}"]) == [None, b"blob"]
                and self._is_ancestor(root, sha))
        return self._removed[key]

    def _is_ancestor(self, root: Path, sha: str) -> bool:
        if (root, sha) not in self._ancestors:
            self._ancestors[(root, sha)] = self._git(
                root, "merge-base", "--is-ancestor", sha, "HEAD") is not None
        return self._ancestors[(root, sha)]

    def once_held(self, root: Path, rel: str) -> list[bytes]:
        """The files that history last held at rel, where HEAD's tree holds nothing there.

        The newest commit reachable from HEAD that touched rel, and its
        parents: each file one of them holds at exactly rel, the file as it
        was before its removal (commits that touched only files under a
        directory of that name hold none). [] when HEAD's tree holds rel,
        when no commit touched it, or when git cannot be asked. Asked once
        per path: one log query and at most three cat-file processes (rel
        at HEAD, what the commits hold at rel, the files).
        """
        if (root, rel) not in self._once_held:
            files: list[str] = []
            if self._kinds(root, [f"HEAD:{rel}"]) == [None]:
                touched = self._git(root, "--literal-pathspecs", "log", "--full-history", "-1",
                                    "--format=%H %P", "HEAD", "--", rel)
                at = [f"{commit}:{rel}" for commit in (touched or b"").decode().split()]
                kinds = self._kinds(root, at) if at else []
                files = [request for request, kind in zip(at, kinds) if kind == b"blob"]
            self._once_held[(root, rel)] = [
                blob for blob in self.blobs(root, files).values() if blob is not None]
        return self._once_held[(root, rel)]

    def _kinds(self, root: Path, requests: list[str]) -> list[bytes | None]:
        """The kind of object (b"blob", b"tree", ...) at each "rev:path", None where
        there is none; [] when git cannot be asked. One cat-file process."""
        lines = (self._batch(root, "--batch-check", requests) or b"").splitlines()
        if len(lines) != len(requests):
            return []
        held = [re.fullmatch(rb"[0-9a-f]+ (\w+) \d+", line) for line in lines]
        return [match.group(1) if match else None for match in held]

    @staticmethod
    def _git(root: Path, *command: str) -> bytes | None:
        """What one git command printed, stripped; None when it failed."""
        try:
            run = subprocess.run(["git", *command], cwd=str(root), capture_output=True,
                                 timeout=300)
        except (subprocess.TimeoutExpired, OSError):
            return None
        return run.stdout.strip() if run.returncode == 0 else None

    @staticmethod
    def diffs(root: Path, sha: str, rels: list[str]) -> dict[str, list | None] | None:
        """Hunks of each file between commit sha and the working tree (git diff -U0).

        A file the diff does not list is unchanged ([]); a file added since
        sha, deleted, or binary has None. None for all when git fails.
        """
        result: dict[str, list | None] = {rel: [] for rel in rels}
        for i in range(0, len(rels), 500):
            chunk = rels[i:i + 500]
            try:
                run = subprocess.run(
                    ["git", "-c", "core.quotepath=false", "diff", "--no-color",
                     "--no-ext-diff", "--no-renames", "-U0", sha, "--", *chunk],
                    cwd=str(root), capture_output=True, timeout=300)
            except (subprocess.TimeoutExpired, OSError):
                return None
            if run.returncode != 0:
                return None
            text = run.stdout.decode("utf-8", errors="replace")
            for section in re.split(r"^diff --git ", text, flags=re.MULTILINE)[1:]:
                first, _, body = section.partition("\n")
                # With --no-renames the line is "a/<rel> b/<rel>".
                rel = first[2:2 + (len(first) - 5) // 2]
                if rel not in result:
                    continue
                header = body.split("\n@@", 1)[0]
                if ("new file mode" in header or "deleted file mode" in header
                        or "Binary files" in header):
                    result[rel] = None
                else:
                    result[rel] = parse_diff_hunks_full(body)
        return result


# --- Judging a ground ---


def _window_hash(lines: list[bytes], start: int, end: int) -> str:
    return hashlib.sha256(b"\n".join(lines[start - 1:end])).hexdigest()


def _rel(root: Path, path: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def judge_ground(node, located: tuple[str, Path | None, str], reader: _Reader) -> dict:
    """Judge a node's ground, all but the move rule, which judge_pins decides.

    Returns {"node_id", "source", "status", ...}, status one of "broken"
    (with "evidence"), "candidate" (the pinned text is not at its lines:
    judge_pins decides), "unresolved" (with "why"), "file_changed", "fresh",
    or "none" (a source never read).
    """
    meta = node.metadata or {}
    pinned = parse_pinned_lines(meta.get("pinned_lines"))
    lines_hash = meta.get("pinned_lines_hash") if pinned else None
    verdict = {"node_id": node.id, "source": node.source, "status": "fresh",
               "evidence": []}
    state, path, why = located
    if state == "found":
        verdict["path"] = path
    if not node.source or not (node.source_hash or lines_hash):
        verdict["status"] = "none"
        return verdict
    if state == "unresolved":
        verdict.update({"status": "unresolved", "why": why})
        return verdict
    if state == "gone":
        verdict.update({"status": "broken", "path": path / ".gone"})
        verdict["evidence"].append({
            "kind": "source_gone", "source": node.source, "why": why,
            "old_hash": node.source_hash, "lines": meta.get("pinned_lines", ""),
            "old_lines_hash": lines_hash or ""})
        return verdict

    lines = reader.lines(path) if lines_hash else None
    if lines is not None:
        start, end = pinned
        width = end - start + 1
        if end <= len(lines) and start in reader.starts(path, lines, width, lines_hash):
            verdict["pinned_fresh"] = True
            return verdict
        verdict.update({"status": "candidate", "evidence": [{
            "kind": "pinned_text_changed", "source": node.source,
            "lines": f"{start}-{end}", "old_hash": lines_hash,
            "new_hash": _window_hash(lines, start, end) if end <= len(lines) else None,
            "pinned_sha": meta.get("pinned_sha", ""),
            "found": len(reader.starts(path, lines, width, lines_hash)),
            "file_lines": len(lines), "note": "",
        }]})
        return verdict

    current = hashlib.sha256(reader.data(path)).hexdigest()
    old = node.source_hash
    if old and current != old and not (len(old) == 16 and current.startswith(old)):
        verdict.update({"status": "file_changed", "old_hash": old, "new_hash": current})
    return verdict


def judge_pins(candidates: list[dict], reader: _Reader) -> None:
    """Decide moved, drifted or broken for each candidate (see the module docstring).

    Git is asked once per repository for the commits, once per repository
    and pinned commit for the diff, and once per repository for HEAD's
    files. Updates each verdict in place.
    """
    by_root: dict[Path | None, list[dict]] = {}
    for v in candidates:
        by_root.setdefault(reader.root(v["path"].parent), []).append(v)
    for root, group in by_root.items():
        mapping: dict[tuple[str, str], list | None] = {}
        head_blobs: dict[str, bytes | None] = {}
        if root is not None:
            for v in group:
                v["_rel"] = _rel(root, v["path"])
            valid = reader.commits(root, [v["evidence"][0]["pinned_sha"] for v in group
                                          if v["evidence"][0]["pinned_sha"]])
            by_sha: dict[str, set[str]] = {}
            for v in group:
                sha = v["evidence"][0]["pinned_sha"]
                if sha in valid:
                    by_sha.setdefault(sha, set()).add(v["_rel"])
            for sha, rels in sorted(by_sha.items()):
                hunks = reader.diffs(root, sha, sorted(rels))
                for rel in rels:
                    mapping[(sha, rel)] = hunks[rel] if hunks is not None else "unread"
            head_blobs = reader.blobs(root, sorted({f"HEAD:{v['_rel']}" for v in group}))
        head = reader.head(root)
        for v in group:
            _decide(v, root, mapping, head_blobs, head, reader)
            v.pop("_rel", None)


def _decide(v, root, mapping, head_blobs, head, reader) -> None:
    evidence = v["evidence"][0]
    path = v["path"]
    lines = reader.lines(path)
    start, end = (int(x) for x in evidence["lines"].split("-"))
    width, lines_hash, sha = end - start + 1, evidence["old_hash"], evidence["pinned_sha"]
    committed = (root is not None
                 and head_blobs.get(f"HEAD:{v.get('_rel')}") == reader.data(path))
    key = (sha, v.get("_rel"))
    if key in mapping and mapping[key] != "unread":
        hunks = mapping[key]
        mapped = None if hunks is None else map_lines_through_hunks(hunks, start, end)
        if mapped is None:
            evidence["note"] = f"lines changed since {sha[:12]}"
            v["status"] = "broken"
            return
        if mapped[1] <= len(lines) and _window_hash(lines, *mapped) == lines_hash:
            v.update({"status": "moved", "old_lines": evidence["lines"],
                      "new_lines": f"{mapped[0]}-{mapped[1]}", "lines_hash": lines_hash,
                      "committed": committed, "head": head, "evidence": []})
            return
        why = f"the pinned lines do not number the file at {sha[:12]}"
    elif root is None:
        why = "the file is not in a git repository"
    elif not sha:
        why = "the pin has no commit"
    else:
        why = f"the pinned commit {sha[:12]} cannot be read"
    found = reader.starts(path, lines, width, lines_hash)
    if len(found) == 1:
        new = f"{found[0]}-{found[0] + width - 1}"
        now_at_old = (b"\n".join(lines[start - 1:end]).decode("utf-8", errors="replace")
                      if end <= len(lines) else None)
        v.update({"status": "drifted", "old_lines": evidence["lines"], "new_lines": new,
                  "why": why, "evidence": [], "text_at_old_lines": now_at_old,
                  "pin": {"node_id": v["node_id"], "pinned_lines": new,
                          "pinned_lines_hash": lines_hash,
                          "pinned_sha": head if committed else ""}})
        return
    evidence["note"] = (f"{why}, and the text stands {len(found)} times in the file"
                        if found else f"{why}, and the text stands nowhere in the file")
    v["status"] = "broken"


def describe(evidence: dict) -> str:
    """One line for one piece of evidence."""
    if evidence["kind"] == "quotation_missing":
        return f'quotation not found in {evidence["source"]}: "{evidence["quote"]}"'
    if evidence["kind"] == "source_gone":
        return f"{evidence['source']} is gone ({evidence['why']})"
    if evidence.get("new_hash") is None and evidence.get("file_lines") is not None:
        text = (f"lines {evidence['lines']} are past the end of {evidence['source']} "
                f"({evidence['file_lines']} lines)")
    else:
        text = f"text of lines {evidence['lines']} of {evidence['source']} changed"
    if evidence.get("note"):
        text += f" ({evidence['note']})"
    return text


# --- Breaking and re-pinning ---


def break_ground(network: Network, verdict: dict, commit_seen: str = "") -> list[str]:
    """Retract the node of a broken verdict, recording why. Returns the nodes changed.

    The one place this module breaks a node. The retraction carries a new
    token (break_id), by which review_source restores this retraction and
    no later one.
    """
    nid = verdict["node_id"]
    node = network.nodes[nid]
    reason = "source ground broken: " + "; ".join(describe(e) for e in verdict["evidence"])
    break_id = uuid.uuid4().hex
    changed = network.retract(nid, reason=reason, token=break_id)
    node.metadata["source_break"] = {
        "status": AWAITING,
        "break_id": break_id,
        "reason": reason,
        "broken_at": node.retracted_at,
        "source": node.source,
        "commit_seen": commit_seen,
        "evidence": verdict["evidence"],
    }
    return changed


def repin_moved(network: Network, verdict: dict) -> dict:
    """Move a node's pin to the lines git maps it to, at HEAD; log it."""
    node = network.nodes[verdict["node_id"]]
    node.metadata["pinned_lines"] = verdict["new_lines"]
    node.metadata["pinned_lines_hash"] = verdict["lines_hash"]
    node.metadata["pinned_sha"] = verdict["head"]
    node.metadata.pop("pinned_sha_unverified", None)
    network.record_event("repin", node.id, f"{verdict['old_lines']} -> {verdict['new_lines']} "
                                           f"at {verdict['head'][:12]}")
    return {"node_id": node.id, "pinned_lines": verdict["new_lines"],
            "pinned_lines_hash": verdict["lines_hash"], "pinned_sha": verdict["head"]}


def _advance_fresh_pins(network: Network, fresh: list[dict], reader: _Reader) -> list[dict]:
    """Set the commit of fresh pins to HEAD where the file is as committed there.

    The pinned text stands at its lines and HEAD holds the file as it is, so
    HEAD holds the pin; the next line mapping then spans only the changes
    since this check, not every commit since the pin was taken (over many
    commits git's mapping can match an old line to a later copy). One git
    process per repository. Returns the advanced pins, in node id order.
    """
    by_root: dict[Path, list[dict]] = {}
    for v in fresh:
        root = reader.root(v["_path"].parent)
        if root is not None:
            by_root.setdefault(root, []).append(v)
    advanced = []
    for root, group in by_root.items():
        head = reader.head(root)
        if not head:
            continue
        rels = {v["node_id"]: _rel(root, v["_path"]) for v in group}
        blobs = reader.blobs(root, sorted({f"HEAD:{r}" for r in rels.values()}))
        for v in group:
            meta = network.nodes[v["node_id"]].metadata
            if (meta.get("pinned_sha") != head
                    and blobs.get(f"HEAD:{rels[v['node_id']]}") == reader.data(v["_path"])):
                meta["pinned_sha"] = head
                meta.pop("pinned_sha_unverified", None)
                advanced.append({"node_id": v["node_id"], "pinned_lines": meta["pinned_lines"],
                                 "pinned_lines_hash": meta["pinned_lines_hash"],
                                 "pinned_sha": head})
    return sorted(advanced, key=lambda pin: pin["node_id"])


def _in_repo(node, name: str) -> bool:
    agent = (node.metadata or {}).get("agent")
    return agent == name or node.source.split("/", 1)[0] == name


def judge_nodes(network: Network, ids: list[str], repos: dict[str, Path] | None,
                db_dir: Path | None, reader: _Reader) -> list[dict]:
    """Verdicts for the given nodes, whatever their truth value, in the given order."""
    trusted = trusted_roots(network, repos, db_dir, reader)
    verdicts = []
    for nid in ids:
        node = network.nodes[nid]
        meta = node.metadata or {}
        located = (locate_source(node.source, repos, db_dir, meta.get("agent"), trusted,
                                 reader, node)
                   if node.source else ("unresolved", None, "the node has no source"))
        verdicts.append(judge_ground(node, located, reader))
    judge_pins([v for v in verdicts if v["status"] == "candidate"], reader)
    return verdicts


def apply_quotations(verdict: dict, node, quotations: list[dict], retract: bool) -> None:
    """Add the evidence of seen quotations that are gone; record the found ones.

    Sets verdict["unverified"] to the quotations never seen and not found.
    """
    seen = set(node.metadata.get("quotations_seen", []))
    gone = [q for q in quotations if q["status"] == MISSING and q["quote"] in seen]
    verdict["unverified"] = [q["quote"] for q in quotations
                             if q["status"] == MISSING and q["quote"] not in seen]
    if gone and verdict["status"] != "unresolved":
        verdict["evidence"] = [{"kind": "quotation_missing", "quote": q["quote"],
                                "source": q["source"]} for q in gone] + verdict["evidence"]
        verdict["status"] = "broken"
    found = {q["quote"] for q in quotations if q["status"] in (FOUND, FOUND_ELSEWHERE)}
    if retract and not found <= seen:
        node.metadata["quotations_seen"] = sorted(seen | found)


def _quote_at_commit(node, quote: str, repos, db_dir) -> tuple[bool | None, str]:
    """Whether quote stood in the node's source at its pinned commit.

    (True/False, where) when that file can be read from git; (None, "") when
    the node has no readable pinned commit, so the claim cannot be checked.
    """
    from .check_quotes import CollapsedText, split_pieces
    sha = (node.metadata or {}).get("pinned_sha", "")
    if not sha or not node.source:
        return None, ""
    trusted = {root for root in [source_root(node.source, repos, db_dir)[0]] if root}
    state, path, _ = locate_source(node.source, repos, db_dir,
                                   (node.metadata or {}).get("agent"), trusted)
    if state != "found":
        return None, ""
    reader = _Reader()
    root = reader.root(path.parent)
    if root is None or sha not in reader.commits(root, [sha]):
        return None, ""
    request = f"{sha}:{_rel(root, path)}"
    blob = reader.blobs(root, [request])[request]
    if blob is None:
        return False, f"{node.source} at {sha[:12]}"
    text = CollapsedText(blob.decode("utf-8", errors="replace"))
    pieces = split_pieces(quote, 1) or [quote]
    found = all(line is not None for line in text.find_sequence(pieces))
    return found, f"{node.source} at {sha[:12]}"


def record_quotes(network: Network, node_id: str, quotations: list[dict],
                  given: list[str] | None = None, was_seen: bool = False,
                  repos: dict[str, Path] | None = None,
                  db_dir: Path | None = None) -> dict:
    """Record which quotations of a node were found: as found now, or as given.

    quotations: check_quotes results for the node. given: the record from
    data, [] for a record of none; each must be a quotation in the node's
    text and found in its sources now, or, with was_seen, one the caller
    says was found at an earlier read (checked against the file at the
    node's pinned commit where that can be read). ValueError otherwise.
    Returns {"node_id", "quotations_seen", "never_found"}.
    """
    node = network.nodes[node_id]
    found_now = {q["quote"] for q in quotations if q["status"] in (FOUND, FOUND_ELSEWHERE)}
    if given is None:
        seen = sorted(found_now)
    else:
        in_text = set(extract_quotations(node.text))
        for quote in given:
            if quote not in in_text:
                raise ValueError(f"{quote!r} is not a quotation in the text of {node_id!r}")
            if quote in found_now:
                continue
            if not was_seen:
                raise ValueError(f"{quote!r} is not found in the sources of {node_id!r} now; "
                                 "pass --was-seen if it was found at an earlier read")
            if repos is None and network.repos:
                repos = {k: Path(v) for k, v in network.repos.items()}
            stood, where = _quote_at_commit(node, quote, repos, db_dir)
            if stood is False:
                raise ValueError(f"{quote!r} is not in {where} either")
        seen = sorted(set(given))
    node.metadata["quotations_seen"] = seen
    return {"node_id": node_id, "quotations_seen": seen,
            "never_found": sorted(q["quote"] for q in quotations
                                  if q["status"] == MISSING and q["quote"] not in seen)}


def _why_unresolved(node, repos, db_dir, trusted, reader) -> str:
    # Asked as judge_nodes asked, so that the reader answers for an absent
    # file from what git already said.
    state, _, why = locate_source(node.source, repos, db_dir,
                                  (node.metadata or {}).get("agent"), trusted, reader, node)
    return why or f"{node.source} is not found"


def check_sources(
    network: Network,
    repos: dict[str, Path] | None = None,
    db_dir: Path | None = None,
    node_ids: list[str] | None = None,
    repo: str | None = None,
    retract: bool = False,
    sources: dict[str, list[tuple[str, str]]] | None = None,
) -> dict:
    """Judge the ground of IN nodes; with retract, break the broken and re-pin the moved.

    Args:
        node_ids: judge only these nodes (each still only when IN)
        repo: judge only nodes whose source lies in this registered repository
            (its first path component, or the node's agent)
        sources: node_id -> [(source_ref, pinned_lines)] beyond node.source,
            searched for quotations as check_quotes does

    Returns {"broken", "moved", "drifted", "unresolved", "file_changed", "unverified":
             list[dict], "checked": int, "repinned": list[dict], "advanced":
             list[dict], "went_out": list[str], "went_in": list[str]}, each list in
    node id order. With retract, a fresh pin whose file is as committed has
    its commit advanced to HEAD ("advanced"; see _advance_fresh_pins).
    """
    if repos is None and network.repos:
        repos = {k: Path(v) for k, v in network.repos.items()}
    ids = sorted(network.nodes) if node_ids is None else sorted(node_ids)
    ids = [nid for nid in ids if network.nodes[nid].truth_value == "IN"
           and (repo is None or _in_repo(network.nodes[nid], repo))]
    reader = _Reader()
    result = {"broken": [], "moved": [], "drifted": [], "unresolved": [],
              "file_changed": [], "unverified": [], "checked": 0, "repinned": [],
              "advanced": [], "went_out": [], "went_in": []}
    quoted = check_quotes(network, sources=sources, repos=repos, db_dir=db_dir,
                          node_ids=ids)
    quotations = {r["node_id"]: r["quotations"] for r in quoted["nodes"]}
    verdicts = []
    for verdict in judge_nodes(network, ids, repos, db_dir, reader):
        nid = verdict["node_id"]
        node = network.nodes[nid]
        if nid in quotations:
            if verdict["status"] == "none" and node.source and "path" not in verdict:
                # Never read, and not found under a trusted root: its quotations
                # are not judged either.
                verdict.update({"status": "unresolved", "why": _why_unresolved(
                    node, repos, db_dir, trusted_roots(network, repos, db_dir, reader),
                    reader)})
            elif verdict["status"] == "none":
                verdict["status"] = "fresh"
            apply_quotations(verdict, network.nodes[nid], quotations[nid], retract)
            if verdict.pop("unverified"):
                result["unverified"].append(
                    {"node_id": nid, "quotes": [q["quote"] for q in quotations[nid]
                                                if q["status"] == MISSING]})
        if verdict["status"] != "none":
            verdicts.append(verdict)

    before = {nid: n.truth_value for nid, n in network.nodes.items()}
    for verdict in verdicts:
        result["checked"] += 1
        status = verdict["status"]
        path = verdict.pop("path", None)
        verdict["_path"] = path
        if status in ("broken", "drifted", "unresolved", "file_changed"):
            result[status].append(verdict)
        elif status == "moved":
            result["moved"].append(verdict)
            if retract and verdict["committed"] and verdict["head"]:
                result["repinned"].append(repin_moved(network, verdict))
        if status == "broken" and retract:
            root = reader.root(path.parent) if path is not None else None
            break_ground(network, verdict, reader.head(root))
    if retract:
        result["advanced"] = _advance_fresh_pins(
            network, [v for v in verdicts if v.get("pinned_fresh") and v["status"] == "fresh"],
            reader)
    for verdict in verdicts:
        verdict.pop("pinned_fresh", None)
        verdict.pop("_path", None)
    for verdict in result["moved"]:
        verdict.pop("lines_hash", None)
    after = {nid: n.truth_value for nid, n in network.nodes.items()}
    result["went_out"] = sorted(n for n in after if before[n] == "IN" and after[n] == "OUT")
    result["went_in"] = sorted(n for n in after if before[n] == "OUT" and after[n] == "IN")
    return result


def awaiting_review(network: Network) -> list[dict]:
    """Nodes broken by check_sources and not reviewed since, in node id order."""
    return [
        {"node_id": nid, "truth_value": node.truth_value,
         "broken_at": node.metadata["source_break"]["broken_at"],
         "reason": node.metadata["source_break"]["reason"]}
        for nid, node in sorted(network.nodes.items())
        if (node.metadata or {}).get("source_break", {}).get("status") == AWAITING
    ]


# --- Review ---


def old_pinned_text(reader: _Reader, path: Path, sha: str, line_start: int,
                    line_end: int, lines_hash: str) -> tuple[str | None, str]:
    """The pinned text as it stood at sha, and why it is None when it is.

    Looked for at the pinned numbers first, then anywhere in the file at
    sha, since a pin taken over uncommitted edits numbers a newer file.
    """
    if not sha:
        return None, "the pin has no commit"
    root = reader.root(path.parent)
    if root is None:
        return None, "the source is not in a git repository"
    blob = reader.blobs(root, [f"{sha}:{_rel(root, path)}"])[f"{sha}:{_rel(root, path)}"]
    lines = _text_lines(blob) if blob is not None else None
    if lines is None:
        return None, f"the pinned commit {sha[:12]} cannot be read"
    width = line_end - line_start + 1
    starts = reader.index_of(lines, width).get(lines_hash, [])
    if not starts:
        return None, f"the pinned text is not in the file at {sha[:12]}"
    start = line_start if line_start in starts else starts[0]
    return b"\n".join(lines[start - 1:start - 1 + width]).decode("utf-8"), ""


def why_not_restored(node, record: dict | None) -> str | None:
    """Why accepting a review would not restore the node; None when it would."""
    meta = node.metadata or {}
    if record is None:
        return "it was not retracted by check-sources"
    if record.get("status") == ENDED:
        return "the retraction its break made was ended by another command"
    if record.get("status") != AWAITING:
        return f"its break was already {record.get('status', '').replace('_', ' ')}"
    if node.truth_value == "IN" and not meta.get("_retracted"):
        return "it is IN"
    if not meta.get("_retracted") or meta.get("retract_token") != record.get("break_id"):
        reason = meta.get("retract_reason") or "no reason given"
        return f"it was retracted again after the break ({reason})"
    return None


def review_source(
    network: Network,
    node_id: str,
    repos: dict[str, Path] | None = None,
    db_dir: Path | None = None,
    lines: tuple[int, int] | None = None,
    accept: bool = False,
    keep_out: bool = False,
    reviewer: str = "",
    note: str = "",
    quotations: list[dict] | None = None,
) -> dict:
    """Show a node's ground as pinned and as it stands; with accept or keep_out, act.

    Without a flag nothing is written: the result shows the evidence, the
    old text (from git at the pinned commit), the new text at the lines a
    re-pin would take (``lines``, or the pinned numbers when the old text
    could be read), the pin, and whether accepting would restore the node.

    accept: re-pin to those lines at HEAD and restore the node when
    check_sources retracted it and nothing retracted it since (its
    retraction token is still the break id); otherwise say why not. Refused
    (ValueError) when the source is not found, or when there are no lines to
    pin (the old text unreadable and no ``lines``).

    keep_out: the person found that the node no longer holds; it is
    retracted (again, if OUT) with a reason saying so, and its record is no
    longer awaiting review.

    Returns {"node_id", "status" ("preview", "reviewed", "kept_out"),
             "evidence", "old_text", "old_text_why", "new_text", "pin",
             "would_restore", "not_restored_why", "restored", "changed",
             "uncommitted"}.
    """
    if accept and keep_out:
        raise ValueError("give either accept or keep_out, not both")
    if node_id not in network.nodes:
        raise KeyError(f"Node '{node_id}' not found")
    if repos is None and network.repos:
        repos = {k: Path(v) for k, v in network.repos.items()}
    node = network.nodes[node_id]
    meta = node.metadata
    record = meta.get("source_break")
    reader = _Reader()
    trusted = trusted_roots(network, repos, db_dir, reader)
    state, path, where = (locate_source(node.source, repos, db_dir, meta.get("agent"), trusted,
                                        reader, node)
                          if node.source else ("unresolved", None, "the node has no source"))
    if state != "found":
        path = None
    pinned = parse_pinned_lines(meta.get("pinned_lines"))
    lines_hash = meta.get("pinned_lines_hash") if pinned else None
    current = reader.lines(path) if path is not None else None

    old_text, old_why = None, ""
    drift = None
    if pinned and lines_hash and current is not None:
        [verdict] = judge_nodes(network, [node_id], repos, db_dir, reader)
        if verdict["status"] == "drifted":
            drift = parse_pinned_lines(verdict["new_lines"])
            old_text = b"\n".join(current[drift[0] - 1:drift[1]]).decode("utf-8")
        else:
            old_text, old_why = old_pinned_text(reader, path, meta.get("pinned_sha", ""),
                                                *pinned, lines_hash)
    target = lines or drift or (pinned if old_text is not None else None)
    text_at_old_lines = None
    if pinned and current is not None and pinned[1] <= len(current):
        text_at_old_lines = b"\n".join(current[pinned[0] - 1:pinned[1]]).decode(
            "utf-8", errors="replace")
    new_text = None
    if target and current is not None and target[1] <= len(current):
        new_text = b"\n".join(current[target[0] - 1:target[1]]).decode("utf-8")
    root = reader.root(path.parent) if path is not None else None
    pin = None
    if new_text is not None:
        pin = {"node_id": node_id, "pinned_lines": f"{target[0]}-{target[1]}",
               "pinned_lines_hash": _window_hash(current, *target),
               "pinned_sha": reader.head(root)}
    why_not = why_not_restored(node, record)
    result = {"node_id": node_id, "status": "preview",
              "evidence": list(record["evidence"]) if record else [],
              "old_text": old_text, "old_text_why": old_why, "new_text": new_text,
              "text_at_old_lines": text_at_old_lines, "drifted": drift is not None,
              "pinned_lines": meta.get("pinned_lines", ""),
              "pin": pin, "would_restore": why_not is None, "not_restored_why": why_not,
              "restored": False, "changed": [], "uncommitted": False}
    who = reviewer or "unknown"
    now = _now()

    if keep_out:
        reason = f"source reviewed by {who}: the node no longer holds"
        if note:
            reason += f" ({note})"
        result["changed"] = network.retract(node_id, reason=reason)
        _close(meta, record, KEPT_OUT, who, now, note)
        network.record_event("review-source", node_id, f"kept out by {who}")
        result.update({"status": KEPT_OUT, "would_restore": False,
                       "not_restored_why": "kept out"})
        return result
    if not accept:
        return result

    if path is None:
        raise ValueError(f"source of {node_id!r} ({node.source or 'none'}) is not found "
                         f"({where}); re-source the node, or review with --keep-out")
    if pinned and pin is None:
        why = old_why or "no old text"
        if target:
            raise ValueError(f"lines {target[0]}-{target[1]} are outside {node.source}; "
                             "give the lines to pin with --lines START END")
        raise ValueError(f"the old text cannot be shown ({why}); read the file and give "
                         "the lines to pin with --lines START END")
    if pin is not None:
        meta["pinned_lines"] = pin["pinned_lines"]
        meta["pinned_lines_hash"] = pin["pinned_lines_hash"]
        meta["pinned_sha"] = pin["pinned_sha"]
        meta.pop("pinned_sha_unverified", None)
        rel = _rel(root, path) if root is not None else None
        head = reader.blobs(root, [f"HEAD:{rel}"])[f"HEAD:{rel}"] if root is not None else None
        result["uncommitted"] = head != reader.data(path)
    node.source_hash = hashlib.sha256(reader.data(path)).hexdigest()
    if quotations:
        meta["quotations_seen"] = sorted(q["quote"] for q in quotations
                                         if q["status"] in (FOUND, FOUND_ELSEWHERE))
        result["quotations_seen"] = meta["quotations_seen"]
    if why_not is None:
        if meta.get("retract_reason") == record["reason"]:
            meta.pop("retract_reason", None)
        result["changed"] = network.restore(node_id, record["break_id"])
        result["restored"] = True
    _close(meta, record, REVIEWED, who, now, note)
    node.reviewed_at = now
    network.record_event("review-source", node_id, f"reviewed by {who}")
    result["status"] = REVIEWED
    return result


def _close(meta: dict, record: dict | None, status: str, reviewer: str,
           now: str, note: str) -> None:
    """Mark the node's break record reviewed (or kept out), by whom and when."""
    record = dict(record) if record else {"evidence": []}
    record.update({"status": status, "reviewed_by": reviewer, "reviewed_at": now})
    if note:
        record["note"] = note
    meta["source_break"] = record
