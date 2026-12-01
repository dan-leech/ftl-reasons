"""Check that the quotations in a belief's text stand in its source.

A literal check, with no model. The text between «…», “…” or straight
double quotes is taken as a quotation and looked up in the file the
belief names as its source, with whitespace collapsed on both sides.
A quotation holding an ellipsis is checked as its pieces.

Statuses, per quotation:
    FOUND            found (within the pinned lines, where the source has them)
    FOUND ELSEWHERE  not within the pinned lines, but elsewhere in the file
    MISSING          not in any resolved source file
    UNRESOLVED       no source of the node resolves to a file
"""

import bisect
import re
from pathlib import Path

from .check_stale import resolve_source_path
from .network import Network

FOUND = "FOUND"
FOUND_ELSEWHERE = "FOUND ELSEWHERE"
MISSING = "MISSING"
UNRESOLVED = "UNRESOLVED"

STATUSES = (FOUND, FOUND_ELSEWHERE, MISSING, UNRESOLVED)

DEFAULT_MIN_LENGTH = 12

# Opening mark -> closing mark. A straight quote closes itself.
_PAIRS = {"«": "»", "“": "”", '"': '"'}

# "...", "…", optionally in brackets ("[...]", "(…)"), with any spacing.
_ELLIPSIS = re.compile(r"\s*[\[(]?\s*(?:\.{3,}|…)\s*[\])]?\s*")

# "path/to/file.md:12" or "path/to/file.md:12-40"
_LINE_SUFFIX = re.compile(r"^(?P<path>.+?):(?P<first>\d+)(?:-(?P<last>\d+))?$")

_RANK = {FOUND: 0, FOUND_ELSEWHERE: 1, MISSING: 2}


def collapse_whitespace(text: str) -> str:
    """Replace every run of whitespace with one space and strip the ends."""
    return " ".join(re.findall(r"\S+", text))


def _closing_index(text: str, start: int) -> int | None:
    """Index of the mark closing the quotation opened at text[start].

    Quotations may nest («a “b” c»). A closing mark that belongs to an
    outer quotation also closes any inner one left open.
    """
    stack = [_PAIRS[text[start]]]
    for j in range(start + 1, len(text)):
        ch = text[j]
        if ch in stack:
            while stack.pop() != ch:
                pass
            if not stack:
                return j
        elif ch in _PAIRS:
            stack.append(_PAIRS[ch])
    return None


def extract_quotations(text: str, min_length: int = DEFAULT_MIN_LENGTH) -> list[str]:
    """Return the outermost quotations in text, whitespace collapsed.

    Quotations shorter than min_length (after collapsing) are skipped.
    A nested quotation is part of its outer one and is not returned
    on its own. An opening mark that is never closed is ignored.
    """
    quotes = []
    i = 0
    while i < len(text):
        if text[i] in _PAIRS:
            end = _closing_index(text, i)
            if end is not None:
                quote = collapse_whitespace(text[i + 1:end])
                if len(quote) >= min_length:
                    quotes.append(quote)
                i = end + 1
                continue
        i += 1
    return quotes


def split_pieces(quote: str, min_length: int = DEFAULT_MIN_LENGTH) -> list[str]:
    """Split a quotation at ellipses; keep pieces of at least min_length."""
    pieces = [p.strip() for p in _ELLIPSIS.split(quote)]
    return [p for p in pieces if len(p) >= min_length]


def parse_line_range(value: str | None) -> tuple[int, int] | None:
    """Parse "12" or "12-40" into (first, last); None if absent or malformed."""
    if not value:
        return None
    m = re.fullmatch(r"\s*(\d+)\s*(?:-\s*(\d+)\s*)?", value)
    if not m:
        return None
    first = int(m.group(1))
    last = int(m.group(2)) if m.group(2) else first
    if first < 1 or last < first:
        return None
    return first, last


def split_source_lines(source: str) -> tuple[str, tuple[int, int] | None]:
    """Split a trailing ":<line>" or ":<first>-<last>" off a source path."""
    m = _LINE_SUFFIX.match(source)
    if not m:
        return source, None
    first = int(m.group("first"))
    last = int(m.group("last")) if m.group("last") else first
    if first < 1 or last < first:
        return source, None
    return m.group("path"), (first, last)


class CollapsedText:
    """A text with whitespace collapsed that maps positions back to lines."""

    def __init__(self, text: str, first_line: int = 1):
        parts = []
        self._collapsed_starts = []
        self._original_starts = []
        pos = 0
        for m in re.finditer(r"\S+", text):
            self._collapsed_starts.append(pos)
            self._original_starts.append(m.start())
            parts.append(m.group())
            pos += len(m.group()) + 1
        self.text = " ".join(parts)
        self._newlines = [m.start() for m in re.finditer("\n", text)]
        self._first_line = first_line

    def find_line(self, piece: str) -> int | None:
        """Line number where piece starts, or None if piece is not in the text."""
        i = self.text.find(piece)
        if i < 0 or not piece:
            return None
        k = bisect.bisect_right(self._collapsed_starts, i) - 1
        original = self._original_starts[k] + (i - self._collapsed_starts[k])
        return self._first_line + bisect.bisect_right(self._newlines, original)


class _FileIndex:
    """Collapsed texts of one file: whole, and per pinned line range."""

    def __init__(self, path: Path):
        self.raw = path.read_text(encoding="utf-8", errors="replace")
        self.whole = CollapsedText(self.raw)
        self._ranges: dict[tuple[int, int], CollapsedText] = {}

    def lines(self, first: int, last: int) -> CollapsedText:
        key = (first, last)
        if key not in self._ranges:
            selected = self.raw.split("\n")[first - 1:last]
            self._ranges[key] = CollapsedText("\n".join(selected), first_line=first)
        return self._ranges[key]


def _check_piece(piece: str, index: _FileIndex, pin: tuple[int, int] | None) -> tuple[str, int | None]:
    if pin is not None:
        line = index.lines(*pin).find_line(piece)
        if line is not None:
            return FOUND, line
    line = index.whole.find_line(piece)
    if line is None:
        return MISSING, None
    return (FOUND_ELSEWHERE if pin is not None else FOUND), line


def _format_range(pin: tuple[int, int] | None) -> str | None:
    if pin is None:
        return None
    first, last = pin
    return str(first) if first == last else f"{first}-{last}"


def check_quotes(
    network: Network,
    sources: dict[str, list[tuple[str, str]]] | None = None,
    repos: dict[str, Path] | None = None,
    db_dir: Path | None = None,
    node_ids: list[str] | None = None,
    include_out: bool = False,
    min_length: int = DEFAULT_MIN_LENGTH,
) -> dict:
    """Check the quotations of nodes against their source files.

    Args:
        network: the belief network
        sources: node_id -> [(source_ref, pinned_lines)] of sources beyond
            node.source (e.g. those added with add-source)
        repos: registered repo name -> path (defaults to network.repos)
        db_dir: directory of the database, for sources relative to it
        node_ids: check only these nodes (whatever their truth value)
        include_out: also check OUT nodes (ignored when node_ids is given)
        min_length: shortest quotation or piece checked, after collapsing whitespace

    Returns: {"nodes": list[dict], "counts": dict[str, int],
              "nodes_checked": int, "min_length": int}
    """
    if min_length < 1:
        raise ValueError(f"min_length must be >= 1, got {min_length}")
    if repos is None and network.repos:
        repos = {k: Path(v) for k, v in network.repos.items()}
    sources = sources or {}

    if node_ids is not None:
        selected = [(nid, network.nodes[nid]) for nid in node_ids]
    else:
        selected = [
            (nid, node) for nid, node in sorted(network.nodes.items())
            if include_out or node.truth_value == "IN"
        ]

    indexes: dict[Path, _FileIndex] = {}
    counts = {status: 0 for status in STATUSES}
    reports = []

    for nid, node in selected:
        quotes = []
        for quote in extract_quotations(node.text, min_length):
            pieces = split_pieces(quote, min_length)
            if pieces:
                quotes.append((quote, pieces))
        if not quotes:
            continue

        refs: list[tuple[str, str]] = []
        if node.source:
            pinned = node.metadata.get("pinned_lines", "") if node.metadata else ""
            refs.append((node.source, pinned or ""))
        for ref, pinned in sources.get(nid, []):
            if ref and all(ref != r for r, _ in refs):
                refs.append((ref, pinned or ""))

        agent = node.metadata.get("agent") if node.metadata else None
        resolved = []
        unresolved = []
        for ref, pinned in refs:
            path_part, pin = split_source_lines(ref)
            path = None
            if pin is not None:
                path = resolve_source_path(path_part, repos, db_dir, agent=agent)
            if path is None:
                pin = parse_line_range(pinned)
                path = resolve_source_path(ref, repos, db_dir, agent=agent)
            if path is None or not path.is_file():
                unresolved.append(ref)
                continue
            if path not in indexes:
                try:
                    indexes[path] = _FileIndex(path)
                except OSError:
                    unresolved.append(ref)
                    continue
            resolved.append((ref, path, pin))

        results = []
        for quote, pieces in quotes:
            if not resolved:
                result = {
                    "quote": quote, "status": UNRESOLVED, "source": None,
                    "path": None, "line": None, "pinned_lines": None,
                }
            else:
                best = None
                for ref, path, pin in resolved:
                    checked = [(p, *_check_piece(p, indexes[path], pin)) for p in pieces]
                    status = max((c[1] for c in checked), key=_RANK.__getitem__)
                    candidate = (_RANK[status], ref, path, pin, status, checked)
                    if best is None or candidate[0] < best[0]:
                        best = candidate
                _, ref, path, pin, status, checked = best
                result = {
                    "quote": quote,
                    "status": status,
                    "source": ref,
                    "path": str(path),
                    "line": checked[0][2],
                    "pinned_lines": _format_range(pin),
                }
                if len(pieces) > 1:
                    result["pieces"] = [
                        {"text": p, "status": s, "line": line} for p, s, line in checked
                    ]
            counts[result["status"]] += 1
            results.append(result)

        reports.append({
            "node_id": nid,
            "truth_value": node.truth_value,
            "sources": [ref for ref, _ in refs],
            "unresolved_sources": unresolved,
            "quotations": results,
        })

    return {
        "nodes": reports,
        "counts": counts,
        "nodes_checked": len(selected),
        "min_length": min_length,
    }
