"""Break a node whose ground in its source changed, and restore it on review.

The ground of a node is what it rests on in its source file:

    pin     the text of the node's pinned lines (pin-lines), by its lines
            hash (CRLF read as LF)
    file    the node's source file, once it was read (the node has a
            source hash or a lines hash)

A ground is broken when the pinned text no longer stands at its lines and
has not moved, or when the file is gone. The text has moved only when it
stood exactly once in the file at the pinned commit and stands exactly once
in the file now, at other lines; where the pinned commit cannot be read, or
the text is not unique in either version, it is changed. A node with only a
whole-file hash is reported when the file changed, never broken: any edit
of the file changes that hash.

A quotation in the node's text (see check_quotes) is part of its ground
once it was seen: check_sources(retract=True), an accepted review and
record_quotes record the quotations found (metadata ``quotations_seen``,
beside the pin); record_quotes also takes the record from data, so that a
store rebuilt at every build carries it. A seen quotation no
longer found in the node's sources breaks the node; one never found is
reported as unverified and never breaks it.

A source is gone only when the root it resolves against exists and the file
is absent under it. Where the root itself cannot be resolved (a repository
not registered, a registered path missing or not a git repository) the
source is unresolved: reported, never broken.

``check_sources(retract=True)`` retracts each IN node whose ground is
broken, with the evidence recorded in metadata ``source_break`` and a
retraction token (see Network.restore); dependents fall by the normal
cascade. A move is re-pinned when the file is as committed at HEAD.
``review_source`` shows the old and new text; with accept it re-pins the
node and restores it if this module retracted it and nothing retracted it
since.
"""

import hashlib
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .check_quotes import FOUND, FOUND_ELSEWHERE, MISSING, check_quotes, extract_quotations
from .check_stale import _text_lines, parse_pinned_lines
from .network import Network

AWAITING = "awaiting_review"
REVIEWED = "reviewed"
KEPT_OUT = "kept_out"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# --- Where a source is ---


def _is_git_root(path: Path) -> bool:
    return (path / ".git").exists()


def locate_source(
    source: str,
    repos: dict[str, Path] | None,
    db_dir: Path | None,
    agent: str | None = None,
) -> tuple[str, Path | None, str]:
    """Resolve a source as check_stale.resolve_source_path does, and say how.

    Returns (state, path, why): ("found", file, ""), ("gone", root, why)
    when the root the source resolves against exists and the file is absent
    under it, or ("unresolved", None, why) when no root can be resolved.
    """
    repos = repos or {}
    if agent and agent in repos:
        root = Path(repos[agent])
        if (root / source).is_file():
            return "found", root / source, ""
        if not root.is_dir():
            return "unresolved", None, f"registered path of repository {agent} is missing: {root}"
    if db_dir and (db_dir / source).is_file():
        return "found", db_dir / source, ""

    parts = source.split("/", 1)
    if len(parts) < 2:
        if Path(source).is_file():
            return "found", Path(source), ""
        if db_dir and db_dir.is_dir():
            return "gone", db_dir, f"{source} is not in {db_dir}"
        return "unresolved", None, "the store's directory is not known"

    name, rel = parts
    if name in repos:
        root = Path(repos[name])
        if not root.is_dir():
            return "unresolved", None, f"registered path of repository {name} is missing: {root}"
        if not _is_git_root(root):
            return "unresolved", None, f"registered path of repository {name} is not a git repository: {root}"
        if (root / rel).is_file():
            return "found", root / rel, ""
        return "gone", root, f"{rel} is not in repository {name} ({root})"
    if db_dir and (db_dir / name).is_dir():
        return "gone", db_dir, f"{source} is not in {db_dir}"
    fallback = Path.home() / "git" / name / rel
    if fallback.is_file():
        return "found", fallback, ""
    return "unresolved", None, f"repository {name} is not registered"


# --- Reading files and git, once per file and once per repository ---


class _Reader:
    """Files read once per run, and git asked once per repository."""

    def __init__(self):
        self._bytes: dict[Path, bytes] = {}
        self._index: dict[tuple, dict[str, list[int]]] = {}
        self._roots: dict[Path, Path | None] = {}
        self._heads: dict[Path, str] = {}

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
    def blobs(root: Path, requests: list[str]) -> dict[str, bytes | None]:
        """Contents of "rev:path" objects, by one git cat-file --batch process."""
        found: dict[str, bytes | None] = {r: None for r in requests}
        if not requests:
            return found
        try:
            result = subprocess.run(["git", "cat-file", "--batch"], cwd=str(root),
                                    input="".join(r + "\n" for r in requests).encode(),
                                    capture_output=True, timeout=300)
        except (subprocess.TimeoutExpired, OSError):
            return found
        out, pos = result.stdout, 0
        for request in requests:
            end = out.find(b"\n", pos)
            if end < 0:
                break
            header = out[pos:end].split()
            pos = end + 1
            if len(header) == 3 and header[1] != b"missing":
                size = int(header[2])
                found[request] = out[pos:pos + size] if header[1] == b"blob" else None
                pos += size + 1
        return found


# --- Judging a ground ---


def _window_hash(lines: list[bytes], start: int, end: int) -> str:
    return hashlib.sha256(b"\n".join(lines[start - 1:end])).hexdigest()


def _rel(root: Path, path: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def judge_ground(node, located: tuple[str, Path | None, str], reader: _Reader) -> dict:
    """Judge a node's ground, all but the move rule's look at the pinned commit.

    Returns {"node_id", "source", "status", ...}, status one of "broken"
    (with "evidence"), "candidate" (the pinned text stands exactly once at
    other lines now: judge_move decides), "unresolved" (with "why"),
    "file_changed", "fresh", or "none" (a source never read).
    """
    meta = node.metadata or {}
    pinned = parse_pinned_lines(meta.get("pinned_lines"))
    lines_hash = meta.get("pinned_lines_hash") if pinned else None
    verdict = {"node_id": node.id, "source": node.source, "status": "fresh",
               "evidence": []}
    if not node.source or not (node.source_hash or lines_hash):
        verdict["status"] = "none"
        return verdict
    state, path, why = located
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

    verdict["path"] = path
    lines = reader.lines(path) if lines_hash else None
    if lines is not None:
        start, end = pinned
        width = end - start + 1
        if end <= len(lines) and start in reader.starts(path, lines, width, lines_hash):
            return verdict
        found = reader.starts(path, lines, width, lines_hash)
        evidence = {
            "kind": "pinned_text_changed", "source": node.source,
            "lines": f"{start}-{end}", "old_hash": lines_hash,
            "new_hash": _window_hash(lines, start, end) if end <= len(lines) else None,
            "pinned_sha": meta.get("pinned_sha", ""), "found": len(found),
            "file_lines": len(lines), "note": "",
        }
        if len(found) == 1:
            verdict.update({"status": "candidate", "new_start": found[0],
                            "evidence": [evidence]})
            return verdict
        if found:
            evidence["note"] = f"the text stands {len(found)} times in the file now"
        verdict.update({"status": "broken", "evidence": [evidence]})
        return verdict

    current = hashlib.sha256(reader.data(path)).hexdigest()
    old = node.source_hash
    if old and current != old and not (len(old) == 16 and current.startswith(old)):
        verdict.update({"status": "file_changed", "old_hash": old, "new_hash": current})
    return verdict


def judge_moves(candidates: list[dict], network: Network, reader: _Reader) -> None:
    """Decide moved or changed for each candidate, by the file at its pinned commit.

    Moved only when the pinned text stood exactly once in the file at the
    pinned commit (and, by being a candidate, stands exactly once now, at
    other lines). Reads the old files with one git process per repository.
    Updates each verdict in place: status "moved" (with "old_lines",
    "new_lines", "path", "committed") or "broken".
    """
    by_root: dict[Path | None, list[dict]] = {}
    for v in candidates:
        by_root.setdefault(reader.root(v["path"].parent), []).append(v)
    for root, group in by_root.items():
        requests = []
        if root is not None:
            for v in group:
                sha = v["evidence"][0]["pinned_sha"]
                rel = _rel(root, v["path"])
                v["_old"] = f"{sha}:{rel}" if sha else None
                v["_head"] = f"HEAD:{rel}"
                requests += [r for r in (v["_old"], v["_head"]) if r]
        blobs = reader.blobs(root, sorted(set(requests))) if root is not None else {}
        for v in group:
            evidence = v["evidence"][0]
            old = blobs.get(v.pop("_old", None) or "")
            head = blobs.get(v.pop("_head", None) or "")
            old_lines = _text_lines(old) if old is not None else None
            start, end = (int(x) for x in evidence["lines"].split("-"))
            width = end - start + 1
            if old_lines is None:
                why = ("no pinned commit" if not evidence["pinned_sha"]
                       else f"the pinned commit {evidence['pinned_sha'][:12]} cannot be read")
                evidence["note"] = f"the text stands once at other lines, but {why}"
                v["status"] = "broken"
                continue
            count = len(reader.index_of(old_lines, width).get(evidence["old_hash"], []))
            if count != 1:
                evidence["note"] = (f"the text stands once at other lines now, but "
                                    f"{count} times at the pinned commit")
                v["status"] = "broken"
                continue
            new_start = v.pop("new_start")
            v.update({
                "status": "moved", "old_lines": evidence["lines"],
                "new_lines": f"{new_start}-{new_start + width - 1}",
                "lines_hash": evidence["old_hash"],
                "committed": head is not None and head == reader.data(v["path"]),
                "head": reader.head(root),
            })
            v["evidence"] = []
        for v in group:
            v.pop("new_start", None)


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
    """Move a node's pin to the lines its text stands at now, at HEAD; log it."""
    node = network.nodes[verdict["node_id"]]
    node.metadata["pinned_lines"] = verdict["new_lines"]
    node.metadata["pinned_lines_hash"] = verdict["lines_hash"]
    node.metadata["pinned_sha"] = verdict["head"]
    node.metadata.pop("pinned_sha_unverified", None)
    network.record_event("repin", node.id, f"{verdict['old_lines']} -> {verdict['new_lines']} "
                                           f"at {verdict['head'][:12]}")
    return {"node_id": node.id, "pinned_lines": verdict["new_lines"],
            "pinned_lines_hash": verdict["lines_hash"], "pinned_sha": verdict["head"]}


def _in_repo(node, name: str) -> bool:
    agent = (node.metadata or {}).get("agent")
    return agent == name or node.source.split("/", 1)[0] == name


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


def record_quotes(network: Network, node_id: str, quotations: list[dict],
                  given: list[str] | None = None) -> dict:
    """Record which quotations of a node were found: as found now, or as given.

    quotations: check_quotes results for the node. given: the record from
    data (each must be a quotation in the node's text; ValueError otherwise),
    [] for a record of none. Returns {"node_id", "quotations_seen",
    "never_found"}.
    """
    node = network.nodes[node_id]
    if given is None:
        seen = sorted(q["quote"] for q in quotations if q["status"] in (FOUND, FOUND_ELSEWHERE))
    else:
        in_text = set(extract_quotations(node.text))
        for quote in given:
            if quote not in in_text:
                raise ValueError(f"{quote!r} is not a quotation in the text of {node_id!r}")
        seen = sorted(set(given))
    node.metadata["quotations_seen"] = seen
    return {"node_id": node_id, "quotations_seen": seen,
            "never_found": sorted(q["quote"] for q in quotations
                                  if q["status"] == MISSING and q["quote"] not in seen)}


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
        searched for quotations as check_quotes does.

    Returns {"broken", "moved", "unresolved", "file_changed", "unverified": list[dict],
             "checked": int, "repinned": list[dict], "went_out": list[str],
             "went_in": list[str]}, each list in node id order.
    """
    if repos is None and network.repos:
        repos = {k: Path(v) for k, v in network.repos.items()}
    ids = sorted(network.nodes) if node_ids is None else sorted(node_ids)
    ids = [nid for nid in ids if network.nodes[nid].truth_value == "IN"
           and (repo is None or _in_repo(network.nodes[nid], repo))]
    reader = _Reader()
    result = {"broken": [], "moved": [], "unresolved": [], "file_changed": [],
              "unverified": [], "checked": 0, "repinned": [], "went_out": [],
              "went_in": []}
    quoted = check_quotes(network, sources=sources, repos=repos, db_dir=db_dir,
                          node_ids=ids)
    quotations = {r["node_id"]: r["quotations"] for r in quoted["nodes"]}

    verdicts = []
    for nid in ids:
        node = network.nodes[nid]
        agent = (node.metadata or {}).get("agent")
        if node.source:
            verdict = judge_ground(
                node, locate_source(node.source, repos, db_dir, agent), reader)
        else:
            verdict = {"node_id": nid, "source": "", "status": "none", "evidence": []}
        if nid in quotations:
            if verdict["status"] == "none":
                verdict["status"] = "fresh"
            apply_quotations(verdict, node, quotations[nid], retract)
            if verdict.pop("unverified"):
                result["unverified"].append(
                    {"node_id": nid, "quotes": [q["quote"] for q in quotations[nid]
                                                if q["status"] == MISSING]})
        if verdict["status"] != "none":
            verdicts.append(verdict)
    judge_moves([v for v in verdicts if v["status"] == "candidate"], network, reader)

    before = {nid: n.truth_value for nid, n in network.nodes.items()}
    for verdict in verdicts:
        result["checked"] += 1
        status = verdict["status"]
        path = verdict.pop("path", None)
        if status == "broken":
            result["broken"].append(verdict)
        elif status == "moved":
            result["moved"].append(verdict)
            if retract and verdict["committed"] and verdict["head"]:
                result["repinned"].append(repin_moved(network, verdict))
        elif status in ("unresolved", "file_changed"):
            result[status].append(verdict)
        if status == "broken" and retract:
            break_ground(network, verdict, reader.head(reader.root(path.parent)))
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
    state, path, where = (locate_source(node.source, repos, db_dir, meta.get("agent"))
                          if node.source else ("unresolved", None, "the node has no source"))
    if state != "found":
        path = None
    pinned = parse_pinned_lines(meta.get("pinned_lines"))
    lines_hash = meta.get("pinned_lines_hash") if pinned else None

    old_text, old_why = None, ""
    if pinned and lines_hash and path is not None:
        old_text, old_why = old_pinned_text(reader, path, meta.get("pinned_sha", ""),
                                            *pinned, lines_hash)
    target = lines or (pinned if old_text is not None else None)
    current = reader.lines(path) if path is not None else None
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
