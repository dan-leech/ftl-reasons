"""Detect stale nodes by comparing source file hashes.

A node is stale when the file it was sourced from has changed since
the node was created. This is detected by comparing the stored
source_hash against the current SHA-256 hash of the source file.

A node pinned to lines of its source (metadata ``pinned_lines``,
"start-end") also stores ``pinned_lines_hash``, a hash of those lines'
text. Such a node is stale only when the text of its lines changed; when
the text is intact but stands at other line numbers, it is reported as
moved (reason ``lines_moved``) with the new numbers.
"""

import hashlib
import re
import subprocess
from datetime import date
from pathlib import Path

from .command_scope import cache
from .network import Network


def hash_file(path: Path) -> str:
    """Full SHA-256 hash of file content (64 hex chars)."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _split_lines(data: bytes) -> list[bytes]:
    """Lines without their newline, numbered as git numbers them."""
    lines = data.split(b"\n")
    if lines and lines[-1] == b"":
        lines.pop()
    return lines


def _text_lines(data: bytes) -> list[bytes] | None:
    """The lines of data, or None when it is binary (holds a NUL) or not UTF-8.

    A CRLF line ending is read as LF, so that a checkout that converts line
    endings (core.autocrlf) does not change the hash of any line.
    """
    if b"\0" in data:
        return None
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return None
    return [line[:-1] if line.endswith(b"\r") else line for line in _split_lines(data)]


def _hash_slice(lines: list[bytes], line_start: int, line_end: int) -> str:
    return hashlib.sha256(b"\n".join(lines[line_start - 1:line_end])).hexdigest()


def _range_hash(lines: list[bytes] | None, line_start: int, line_end: int) -> str | None:
    if lines is None or line_end > len(lines):
        return None
    return _hash_slice(lines, line_start, line_end)


def count_lines(path: Path) -> int:
    """Number of lines in a file, as git numbers them."""
    return len(_split_lines(path.read_bytes()))


def hash_lines(path: Path, line_start: int, line_end: int) -> str | None:
    """SHA-256 of the text of lines line_start..line_end (1-based, inclusive).

    Line terminators are left out (CRLF read as LF), so appending to a
    file that ends without a newline does not change the hash of its last
    line, and neither does converting line endings.
    Returns None when the range runs past the end of the file or the
    file is binary or not UTF-8; such a pin has no lines hash and is
    checked against the whole file.
    """
    return _range_hash(_text_lines(path.read_bytes()), line_start, line_end)


def parse_pinned_lines(value: str | None) -> tuple[int, int] | None:
    """Parse a pinned_lines value "start-end"; None when absent or malformed."""
    if not value:
        return None
    try:
        parts = value.split("-")
        line_start, line_end = int(parts[0]), int(parts[1])
    except (ValueError, IndexError):
        return None
    if line_start < 1 or line_end < line_start:
        return None
    return line_start, line_end


def locate_pinned_lines(
    path: Path, line_start: int, line_end: int, lines_hash: str,
) -> dict:
    """Find the pinned text in the current file.

    Returns {"status": "fresh" | "moved" | "changed", "line_start",
    "line_end", "matches"}. "fresh": the text stands at its pinned lines.
    "moved": it stands elsewhere; line_start/line_end give the place
    nearest the old one and "matches" how many places hold it.
    "changed": the text is nowhere in the file. Returns None when the
    file is binary or not UTF-8, so that the whole file decides.
    """
    lines = _text_lines(path.read_bytes())
    if lines is None:
        return None
    if _range_hash(lines, line_start, line_end) == lines_hash:
        return {"status": "fresh", "line_start": line_start,
                "line_end": line_end, "matches": 1}
    width = line_end - line_start + 1
    found = [
        start for start in range(1, len(lines) - width + 2)
        if _hash_slice(lines, start, start + width - 1) == lines_hash
    ]
    if not found:
        return {"status": "changed", "line_start": line_start,
                "line_end": line_end, "matches": 0}
    nearest = min(found, key=lambda start: (abs(start - line_start), start))
    return {"status": "moved", "line_start": nearest,
            "line_end": nearest + width - 1, "matches": len(found)}


def store_source_hashes(node, path: Path) -> None:
    """Store the file's hash and, for a node pinned to lines, the lines' hash.

    Where no lines hash can be taken (see hash_lines), a stored one is
    dropped, so the whole file decides.
    """
    node.source_hash = hash_file(path)
    pinned = parse_pinned_lines((node.metadata or {}).get("pinned_lines"))
    if pinned:
        lines_hash = hash_lines(path, *pinned)
        if lines_hash:
            node.metadata["pinned_lines_hash"] = lines_hash
        else:
            node.metadata.pop("pinned_lines_hash", None)


def count_unhashed_pins(network: Network) -> int:
    """IN nodes with a source hash and pinned lines but no lines hash."""
    return sum(
        1 for n in network.nodes.values()
        if n.truth_value == "IN" and n.source and n.source_hash
        and parse_pinned_lines((n.metadata or {}).get("pinned_lines"))
        and not n.metadata.get("pinned_lines_hash")
    )


def resolve_source_path(
    source: str,
    repos: dict[str, Path] | None = None,
    db_dir: Path | None = None,
    agent: str | None = None,
) -> Path | None:
    """Resolve a source string like 'repo-name/path/to/file.md' to an absolute path.

    Tries agent repo first (for agent-imported beliefs where source is relative
    to the agent's repo), then db_dir (for expert repos where sources live next
    to reasons.db), then repos dict by first path component, then ~/git/ fallback.
    """
    if not source:
        return None

    if agent and repos and agent in repos:
        p = repos[agent] / source
        if p.exists():
            return p

    if db_dir:
        p = db_dir / source
        if p.exists():
            return p

    parts = source.split("/", 1)
    if len(parts) < 2:
        p = Path(source)
        return p if p.exists() else None

    repo_name, rel_path = parts

    if repos and repo_name in repos:
        p = repos[repo_name] / rel_path
    else:
        p = Path.home() / "git" / repo_name / rel_path

    return p if p.exists() else None


def check_stale(
    network: Network,
    repos: dict[str, Path] | None = None,
    db_dir: Path | None = None,
    upgrade_hashes: bool = False,
    git_aware: bool = False,
) -> tuple[list[dict], int, int]:
    """Check all IN nodes for source staleness.

    If upgrade_hashes=True, truncated hashes that are a prefix of the
    current full hash are upgraded in place (caller must save the network).

    If git_aware=True, nodes with pinned_sha in metadata skip content
    hashing when no commits touched the file since the pinned SHA.

    A node pinned to lines is judged by the text of those lines when it
    has a lines hash (``pinned_lines_hash``): fresh when the text stands
    at its lines, a ``lines_moved`` result with ``old_lines``,
    ``new_lines`` and ``matches`` when it stands elsewhere, and a
    ``content_changed`` result when it is nowhere in the file.

    A node pinned before lines hashes existed has none. Without
    git_aware the whole file decides for it, as before, until
    upgrade_hashes=True stores one (only when the file is unchanged).
    With git_aware=True and a pinned_sha, the pinned text is read from
    the file as it stood at pinned_sha (``git show``); where it stands
    at the pinned numbers now, the node is fresh and that hash is
    stored. Otherwise nothing is stored and the whole file decides, as
    before, because an older pin's numbers may refer to a file newer
    than pinned_sha. So the two paths give the same verdict once a
    lines hash exists; for an older pin --git differs from the hash
    path only in reading unchanged lines as fresh. A file or
    pinned version that is binary or not UTF-8, or shorter than the
    pinned range, gets no lines hash: the whole file decides.

    Returns (stale_results, upgraded_count, sha_bumped_count). The
    results include the ``lines_moved`` entries, which are not stale.
    """
    if repos is None and network.repos:
        repos = {k: Path(v) for k, v in network.repos.items()}

    results = []
    upgraded = 0
    sha_bumped = 0

    for nid, node in sorted(network.nodes.items()):
        if node.truth_value != "IN":
            continue
        if not node.source or not node.source_hash:
            continue

        agent = node.metadata.get("agent") if node.metadata else None
        path = resolve_source_path(node.source, repos, db_dir, agent=agent)
        if path is None:
            results.append({
                "node_id": nid,
                "old_hash": node.source_hash,
                "new_hash": None,
                "source": node.source,
                "source_path": None,
                "reason": "source_deleted",
            })
            continue

        meta = node.metadata or {}
        pinned_sha = meta.get("pinned_sha")
        pinned = parse_pinned_lines(meta.get("pinned_lines"))
        lines_hash = meta.get("pinned_lines_hash") if pinned else None

        if git_aware and pinned_sha:
            if pinned:
                if lines_hash:
                    verdict = locate_pinned_lines(path, *pinned, lines_hash)
                else:
                    # An older pin: its numbers may refer to a file newer
                    # than pinned_sha, so the text read from pinned_sha is
                    # trusted only where it stands at those numbers now.
                    old_hash = git_pinned_lines_hash(path, pinned_sha, *pinned)
                    verdict = (locate_pinned_lines(path, *pinned, old_hash)
                               if old_hash else None)
                    if verdict is not None and verdict["status"] == "fresh":
                        node.metadata["pinned_lines_hash"] = old_hash
                    else:
                        verdict = None
                if verdict is not None and verdict["status"] == "fresh":
                    new_sha = get_file_commit_sha(path)
                    if new_sha and new_sha != pinned_sha:
                        node.metadata["pinned_sha"] = new_sha
                        node.metadata["verified_at"] = date.today().isoformat()
                        store_source_hashes(node, path)
                        sha_bumped += 1
                    continue
                if verdict is not None:
                    results.append(_pinned_result(nid, node, path, pinned, verdict))
                    continue
                # An older pin not read fresh, or no lines hash to be had
                # (git error, binary or non-UTF-8 text, range past the
                # end): the whole file decides below, as before.
            elif not file_changed_since(path, pinned_sha):
                continue

        current_hash = hash_file(path)
        unchanged = current_hash == node.source_hash or (
            len(node.source_hash) == 16 and current_hash.startswith(node.source_hash))
        if pinned and not lines_hash and unchanged and upgrade_hashes:
            lines_hash = hash_lines(path, *pinned)
            if lines_hash:
                node.metadata["pinned_lines_hash"] = lines_hash
        if pinned and lines_hash and not unchanged:
            verdict = locate_pinned_lines(path, *pinned, lines_hash)
            if verdict is not None:
                if verdict["status"] != "fresh":
                    results.append(_pinned_result(nid, node, path, pinned, verdict,
                                                  current_hash))
                continue

        if current_hash != node.source_hash:
            if len(node.source_hash) == 16 and current_hash.startswith(node.source_hash):
                if upgrade_hashes:
                    node.source_hash = current_hash
                    upgraded += 1
                    continue
                results.append({
                    "node_id": nid,
                    "old_hash": node.source_hash,
                    "new_hash": current_hash,
                    "source": node.source,
                    "source_path": str(path),
                    "reason": "truncated_hash",
                })
                continue
            results.append({
                "node_id": nid,
                "old_hash": node.source_hash,
                "new_hash": current_hash,
                "source": node.source,
                "source_path": str(path),
                "reason": "content_changed",
            })
        elif git_aware and pinned_sha:
            new_sha = get_file_commit_sha(path)
            if new_sha and new_sha != pinned_sha:
                node.metadata["pinned_sha"] = new_sha
                node.metadata["verified_at"] = date.today().isoformat()
                sha_bumped += 1

    return results, upgraded, sha_bumped


def _pinned_result(nid, node, path, pinned, verdict, current_hash=None) -> dict:
    """A check_stale result for a node pinned to lines: moved or changed."""
    old_lines = f"{pinned[0]}-{pinned[1]}"
    result = {
        "node_id": nid,
        "old_hash": node.source_hash,
        "new_hash": current_hash or hash_file(path),
        "source": node.source,
        "source_path": str(path),
        "pinned_lines": old_lines,
    }
    if verdict["status"] == "moved":
        result.update({
            "reason": "lines_moved",
            "old_lines": old_lines,
            "new_lines": f"{verdict['line_start']}-{verdict['line_end']}",
            "matches": verdict["matches"],
        })
    else:
        result["reason"] = "content_changed"
    return result


def hash_sources(
    network: Network,
    repos: dict[str, Path] | None = None,
    force: bool = False,
    db_dir: Path | None = None,
) -> list[dict]:
    """Backfill source hashes for nodes that have a source path but no stored hash.

    If force=True, re-hashes all nodes with sources (even those that already
    have a hash). Use after confirming a source change is expected.

    Returns a list of dicts for each node that was hashed:
        {"node_id": str, "source": str, "hash": str, "was_empty": bool}
    """
    if repos is None and network.repos:
        repos = {k: Path(v) for k, v in network.repos.items()}

    results = []

    for nid, node in sorted(network.nodes.items()):
        if not node.source:
            continue
        if node.source_hash and not force:
            continue

        agent = node.metadata.get("agent") if node.metadata else None
        path = resolve_source_path(node.source, repos, db_dir, agent=agent)
        if path is None:
            continue

        was_empty = not node.source_hash
        store_source_hashes(node, path)
        new_hash = node.source_hash
        results.append({
            "node_id": nid,
            "source": node.source,
            "hash": new_hash,
            "was_empty": was_empty,
        })

    return results


# --- Git-aware pinning ---


def get_file_commit_sha(filepath: Path) -> str | None:
    """Get the last commit SHA that touched this file."""
    result = subprocess.run(
        ["git", "log", "-1", "--format=%H", "--", str(filepath.name)],
        capture_output=True, text=True,
        cwd=str(filepath.parent),
        timeout=30,
    )
    if result.returncode == 0 and result.stdout.strip():
        return result.stdout.strip()
    return None


def file_changed_since(filepath: Path, since_sha: str) -> bool:
    """Check if file was modified since since_sha (committed or uncommitted).

    Returns True on git errors to force fallback to content hashing.
    """
    try:
        # Check committed changes
        result = subprocess.run(
            ["git", "log", "--format=%H", f"{since_sha}..HEAD",
             "--", str(filepath.name)],
            capture_output=True, text=True,
            cwd=str(filepath.parent),
            timeout=30,
        )
        if result.returncode != 0:
            return True
        if result.stdout.strip():
            return True
        # Check uncommitted changes (staged + unstaged)
        result = subprocess.run(
            ["git", "diff", "--quiet", "HEAD", "--", str(filepath.name)],
            capture_output=True, text=True,
            cwd=str(filepath.parent),
            timeout=30,
        )
        if result.returncode != 0:
            return True
        return False
    except subprocess.TimeoutExpired:
        return True


def parse_diff_hunks(diff_output: str) -> list[tuple[int, int]]:
    """Parse unified diff hunk headers, return OLD-side (start, end) ranges.

    Skips hunks with count=0 (pure insertions that don't affect old lines).
    """
    hunks = []
    for m in re.finditer(r'^@@ -(\d+)(?:,(\d+))? \+\d+(?:,\d+)? @@', diff_output, re.MULTILINE):
        start = int(m.group(1))
        count = int(m.group(2)) if m.group(2) is not None else 1
        if count == 0:
            continue
        hunks.append((start, start + count - 1))
    return hunks


def parse_diff_hunks_full(diff_output: str) -> list[tuple[int, int, int, int]]:
    """Parse unified diff hunk headers into (old_start, old_count, new_start, new_count).

    Unlike parse_diff_hunks, pure insertions (old_count 0) are kept: for
    them old_start is the old line the new lines follow.
    """
    hunks = []
    pattern = r'^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@'
    for m in re.finditer(pattern, diff_output, re.MULTILINE):
        old_count = int(m.group(2)) if m.group(2) is not None else 1
        new_count = int(m.group(4)) if m.group(4) is not None else 1
        hunks.append((int(m.group(1)), old_count, int(m.group(3)), new_count))
    return hunks


def map_lines_through_hunks(
    hunks: list[tuple[int, int, int, int]], line_start: int, line_end: int,
) -> tuple[int, int] | None:
    """New numbers of old lines line_start..line_end, or None if a hunk touches them.

    A hunk touches the range when it changes or deletes one of its lines,
    or inserts lines between two of them; hunks above the range shift it.
    """
    offset = 0
    for old_start, old_count, _new_start, new_count in hunks:
        if old_count == 0:
            if line_start <= old_start < line_end:
                return None
            if old_start < line_start:
                offset += new_count
            continue
        old_end = old_start + old_count - 1
        if old_end >= line_start and old_start <= line_end:
            return None
        if old_end < line_start:
            offset += new_count - old_count
    return line_start + offset, line_end + offset


def git_locate_pinned_lines(
    filepath: Path, since_sha: str, line_start: int, line_end: int,
) -> dict | None:
    """Where pinned lines stand now, by the diff since since_sha.

    Diffs since_sha against the working tree (committed + uncommitted) in
    a single call; the pinned lines number the file at since_sha. Returns
    the same shape as locate_pinned_lines ("fresh", "moved" with the new
    numbers, or "changed"), or None on git errors.
    """
    try:
        result = subprocess.run(
            ["git", "diff", "-U0", since_sha, "--", str(filepath.name)],
            capture_output=True,
            cwd=str(filepath.parent),
            timeout=30,
        )
    except subprocess.TimeoutExpired:
        return None
    if result.returncode != 0:
        return None
    diff = result.stdout.decode("utf-8", errors="replace")
    if re.search(r"^Binary files ", diff, re.MULTILINE):
        return None
    mapped = map_lines_through_hunks(
        parse_diff_hunks_full(diff), line_start, line_end)
    if mapped is None:
        return {"status": "changed", "line_start": line_start,
                "line_end": line_end, "matches": 0}
    status = "fresh" if mapped == (line_start, line_end) else "moved"
    return {"status": status, "line_start": mapped[0],
            "line_end": mapped[1], "matches": 1}


def git_pinned_lines_hash(
    filepath: Path, since_sha: str, line_start: int, line_end: int,
) -> str | None:
    """Hash of lines line_start..line_end of the file as it stood at since_sha.

    None on git errors, or when that version is binary, not UTF-8 or
    shorter than the range.
    """
    try:
        result = subprocess.run(
            ["git", "show", f"{since_sha}:./{filepath.name}"],
            capture_output=True,
            cwd=str(filepath.parent),
            timeout=30,
        )
    except subprocess.TimeoutExpired:
        return None
    if result.returncode != 0:
        return None
    return _range_hash(_text_lines(result.stdout), line_start, line_end)


def file_lines_changed_since(
    filepath: Path, since_sha: str, line_start: int, line_end: int,
) -> bool:
    """Check if the text of specific lines was modified since since_sha.

    Lines that only moved (text inserted or removed above them) are not
    modified; lines inserted between them are. Returns True on git errors
    to force content hash fallback.
    """
    verdict = git_locate_pinned_lines(filepath, since_sha, line_start, line_end)
    return verdict is None or verdict["status"] == "changed"


def pin_source_url(url: str, sha: str, source_path: str = "") -> str:
    """Rewrite GitHub blob URL from branch ref to commit SHA.

    If source_path is provided, uses it to locate the file path portion
    of the URL (handles branch names containing slashes).
    """
    m = re.match(r'(https://github\.com/[^/]+/[^/]+/blob/).+', url)
    if not m:
        return url
    prefix = m.group(1)
    if source_path and url.endswith(source_path):
        return f"{prefix}{sha}/{source_path}"
    rest = url[len(prefix):]
    parts = rest.split("/", 1)
    if len(parts) == 2:
        return f"{prefix}{sha}/{parts[1]}"
    return url


def pin_sources(
    network: Network,
    repos: dict[str, Path] | None = None,
    db_dir: Path | None = None,
    force: bool = False,
    pin_urls: bool = False,
) -> list[dict]:
    """Pin IN nodes to their current git commit SHA.

    Stores pinned_sha and verified_at in node metadata. Also backfills
    source_hash if missing.

    Returns list of dicts: {"node_id", "source", "pinned_sha", "was_empty"}
    """
    if repos is None and network.repos:
        repos = {k: Path(v) for k, v in network.repos.items()}

    today = date.today().isoformat()
    results = []

    for nid, node in sorted(network.nodes.items()):
        if node.truth_value != "IN":
            continue
        if not node.source:
            continue
        if not force and node.metadata.get("pinned_sha"):
            continue

        agent = node.metadata.get("agent") if node.metadata else None
        path = resolve_source_path(node.source, repos, db_dir, agent=agent)
        if path is None:
            continue

        sha = get_file_commit_sha(path)
        if sha is None:
            continue

        was_empty = not node.metadata.get("pinned_sha")
        node.metadata["pinned_sha"] = sha
        node.metadata["verified_at"] = today

        if not node.source_hash:
            store_source_hashes(node, path)

        if pin_urls and node.source_url:
            node.source_url = pin_source_url(node.source_url, sha, node.source)

        results.append({
            "node_id": nid,
            "source": node.source,
            "pinned_sha": sha,
            "was_empty": was_empty,
        })

    return results


def pin_update(
    network: Network,
    node_ids: list[str],
    repos: dict[str, Path] | None = None,
    db_dir: Path | None = None,
) -> list[dict]:
    """Bump pinned_sha to current HEAD for specified nodes.

    Returns list of dicts: {"node_id", "old_sha", "new_sha", "source"}
    """
    if repos is None and network.repos:
        repos = {k: Path(v) for k, v in network.repos.items()}

    today = date.today().isoformat()
    results = []

    for nid in node_ids:
        node = network.nodes.get(nid)
        if node is None:
            results.append({
                "node_id": nid, "error": "not found",
            })
            continue

        if not node.source:
            results.append({
                "node_id": nid, "error": "no source",
            })
            continue

        agent = node.metadata.get("agent") if node.metadata else None
        path = resolve_source_path(node.source, repos, db_dir, agent=agent)
        if path is None:
            results.append({
                "node_id": nid, "error": "source not found",
            })
            continue

        sha = get_file_commit_sha(path)
        if sha is None:
            results.append({
                "node_id": nid, "error": "not in git repo",
            })
            continue

        old_sha = node.metadata.get("pinned_sha", "")
        node.metadata["pinned_sha"] = sha
        node.metadata["verified_at"] = today
        store_source_hashes(node, path)

        results.append({
            "node_id": nid,
            "old_sha": old_sha,
            "new_sha": sha,
            "source": node.source,
        })

    return results


def pin_lines(
    network: Network,
    node_id: str,
    line_start: int,
    line_end: int,
    repos: dict[str, Path] | None = None,
    db_dir: Path | None = None,
    lines_hash: str | None = None,
    sha: str | None = None,
) -> dict:
    """Set pinned_lines on a node, auto-pinning SHA if not already set.

    Raises ValueError when the source file can be read and the range
    runs past its end. Stores the file's hash and pinned_lines_hash, the
    hash of the lines' current text, which check_stale compares against
    (no lines hash for a binary or non-UTF-8 file: see hash_lines).

    With lines_hash (and optionally sha) the pin is stored as given, from
    data written when the lines were read, and the current file is not
    read for it: a store rebuilt from such data keeps the old pin, so that
    a later check finds it stale when the lines' text has changed since.
    lines_hash must have the form hash_lines gives (64 lowercase hex
    characters; ValueError otherwise). A sha that the source's repository
    does not hold, or that cannot be checked, is kept with metadata
    ``pinned_sha_unverified`` and "sha_verified" False in the result.
    """
    if line_start < 1:
        raise ValueError(f"line_start must be >= 1, got {line_start}")
    if line_end < line_start:
        raise ValueError(f"line_end ({line_end}) must be >= line_start ({line_start})")

    node = network.nodes.get(node_id)
    if node is None:
        raise KeyError(f"node {node_id!r} not found")
    if not node.source:
        raise ValueError(f"node {node_id!r} has no source")

    if repos is None and network.repos:
        repos = {k: Path(v) for k, v in network.repos.items()}

    if not node.metadata:
        node.metadata = {}
    agent = node.metadata.get("agent")
    path = resolve_source_path(node.source, repos, db_dir, agent=agent)
    if lines_hash is not None:
        return _pin_from_data(node, line_start, line_end, lines_hash, sha, path)
    if path is not None:
        total = count_lines(path)
        if line_end > total:
            raise ValueError(
                f"lines {line_start}-{line_end} are outside {node.source} "
                f"({total} lines)")
    node.metadata["pinned_lines"] = f"{line_start}-{line_end}"

    auto_pinned = False
    if path is not None:
        if not node.metadata.get("pinned_sha"):
            sha = get_file_commit_sha(path)
            if sha:
                node.metadata["pinned_sha"] = sha
                node.metadata["verified_at"] = date.today().isoformat()
                auto_pinned = True
        store_source_hashes(node, path)

    return {
        "node_id": node_id,
        "pinned_lines": node.metadata["pinned_lines"],
        "pinned_sha": node.metadata.get("pinned_sha", ""),
        "auto_pinned": auto_pinned,
        "lines_hash": bool(node.metadata.get("pinned_lines_hash")),
        "pinned_lines_hash": node.metadata.get("pinned_lines_hash", ""),
    }


_LINES_HASH = re.compile(r"[0-9a-f]{64}")


_FULL_COMMIT_NAME = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")


def _repository_of(directory: Path) -> tuple[str, int, int] | None:
    """The repository git finds for directory, as the path of the nearest
    .git at or above it and that entry's device and inode (a repository
    removed and made again at one path is another); None where there is
    none. Read with file stats only, as git looks for it."""
    for d in (directory, *directory.parents):
        try:
            st = (d / ".git").stat()
        except OSError:
            continue
        return str(d / ".git"), st.st_dev, st.st_ino
    return None


def commit_exists(path: Path, sha: str) -> bool:
    """Whether the git repository holding path has commit sha (False on any error).

    Inside a command scope (command_scope.py: one command, or one batch)
    a commit found and named in full is kept for the repository the
    directory resolves to, found again on every call: a repository made
    at or below a directory since is another key. Rebuilding the map
    store asked git 1755 times about 55 pairs, about 10 ms each. A commit
    not found may arrive with a fetch, and a name in part may become
    ambiguous as objects arrive; neither is kept. What remains is the
    race of any check followed by a use: a gc after a rewrite of history
    during the scope.
    """
    kept = cache("commits_found")
    key = None
    if kept is not None and _FULL_COMMIT_NAME.fullmatch(sha):
        repository = _repository_of(path.parent.resolve())
        if repository is not None:
            key = (repository, sha)
            if key in kept:
                return True
    try:
        result = subprocess.run(
            ["git", "cat-file", "-e", f"{sha}^{{commit}}"],
            capture_output=True, cwd=str(path.parent), timeout=30)
    except (subprocess.TimeoutExpired, OSError):
        return False
    if result.returncode != 0:
        return False
    if key is not None:
        kept[key] = True
    return True


def _pin_from_data(node, line_start, line_end, lines_hash, sha, path) -> dict:
    """Store a pin given in data, without reading the lines (see pin_lines)."""
    if not _LINES_HASH.fullmatch(lines_hash):
        raise ValueError(f"lines hash must be 64 lowercase hex characters "
                         f"(a SHA-256 as pin-lines prints it), got {lines_hash!r}")
    node.metadata["pinned_lines"] = f"{line_start}-{line_end}"
    node.metadata["pinned_lines_hash"] = lines_hash
    verified = True
    sha_missing = False
    if not sha and path is not None:
        sha_missing = any((d / ".git").exists() for d in (path.resolve().parent,
                                                         *path.resolve().parent.parents))
    if sha:
        node.metadata["pinned_sha"] = sha
        verified = path is not None and commit_exists(path, sha)
        if verified:
            node.metadata.pop("pinned_sha_unverified", None)
        else:
            node.metadata["pinned_sha_unverified"] = True
    return {
        "node_id": node.id,
        "pinned_lines": node.metadata["pinned_lines"],
        "pinned_sha": node.metadata.get("pinned_sha", ""),
        "auto_pinned": False,
        "lines_hash": True,
        "pinned_lines_hash": lines_hash,
        "sha_verified": verified,
        "sha_missing": sha_missing,
    }
