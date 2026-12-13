"""Check that the quotations in a belief's text stand in its source.

A literal check, with no model. The text between «…», “…” or straight
double quotes is taken as a quotation and looked up in the file the
belief names as its source, with whitespace collapsed on both sides.

How quotation marks pair:
    1. Typographic pairs («…», “…”) are found first, on their own terms:
       they nest among themselves, straight quotes inside them are part of
       their text, and an opening mark never closed is ignored. Only the
       outermost typographic quotation is checked.
    2. Straight quotes pair only in the text outside the typographic
       quotations, so a straight-quote span can neither swallow nor hide a
       typographic quotation. A straight quote opens a quotation only where
       it is preceded by the start of the text or a character that is not a
       letter or digit, and followed by a character that is not whitespace;
       it closes one only where it is preceded by a character that is not
       whitespace, and followed by the end of the text or a character that is
       not a letter or digit. A mark that can do neither (the inch mark in
       `12" ruler`, a dangling `"`) is ignored and shifts no other pairing.

How a quotation is matched:
    - Case and every character count; whitespace runs are collapsed on both
      sides.
    - A quotation holding an ellipsis is checked as its pieces, which must
      stand in the source in their order, each after the one before.
    - Where a piece begins (ends) with a letter or digit, the source must not
      have a letter or digit just before (after) it: no match inside a word.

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
from .command_scope import cache
from .network import Network

FOUND = "FOUND"
FOUND_ELSEWHERE = "FOUND ELSEWHERE"
MISSING = "MISSING"
UNRESOLVED = "UNRESOLVED"

STATUSES = (FOUND, FOUND_ELSEWHERE, MISSING, UNRESOLVED)

DEFAULT_MIN_LENGTH = 12

# Typographic opening mark -> closing mark.
_PAIRS = {"«": "»", "“": "”"}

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


def _typographic_spans(text: str) -> list[tuple[int, int]]:
    """(open, close) indexes of the outermost typographic quotations."""
    spans = []
    i = 0
    while i < len(text):
        if text[i] in _PAIRS:
            end = _closing_index(text, i)
            if end is not None:
                spans.append((i, end))
                i = end + 1
                continue
        i += 1
    return spans


def _can_open(text: str, j: int) -> bool:
    before = text[j - 1] if j > 0 else ""
    after = text[j + 1] if j + 1 < len(text) else ""
    return (not before or not before.isalnum()) and bool(after) and not after.isspace()


def _can_close(text: str, j: int) -> bool:
    before = text[j - 1] if j > 0 else ""
    after = text[j + 1] if j + 1 < len(text) else ""
    return bool(before) and not before.isspace() and (not after or not after.isalnum())


def _straight_spans(text: str, lo: int, hi: int) -> list[tuple[int, int]]:
    """(open, close) indexes of straight-quoted quotations within text[lo:hi]."""
    spans = []
    opened = None
    for j in range(lo, hi):
        if text[j] != '"':
            continue
        if opened is not None and _can_close(text, j):
            spans.append((opened, j))
            opened = None
        elif _can_open(text, j):
            opened = j
    return spans


def extract_quotations(text: str, min_length: int = DEFAULT_MIN_LENGTH) -> list[str]:
    """Return the outermost quotations in text, in order, whitespace collapsed.

    See the module docstring for how quotation marks pair. Quotations
    shorter than min_length (after collapsing) are skipped.
    """
    typographic = _typographic_spans(text)
    spans = list(typographic)
    lo = 0
    for start, end in typographic + [(len(text), len(text))]:
        spans.extend(_straight_spans(text, lo, start))
        lo = end + 1
    quotes = []
    for start, end in sorted(spans):
        quote = collapse_whitespace(text[start + 1:end])
        if len(quote) >= min_length:
            quotes.append(quote)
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

    def find(self, piece: str, start: int = 0) -> int | None:
        """Index of piece at or after start, not inside a word; None if absent.

        Where piece begins (ends) with a letter or digit, the character just
        before (after) the match must not be a letter or digit.
        """
        if not piece:
            return None
        text = self.text
        left = piece[0].isalnum()
        right = piece[-1].isalnum()
        i = text.find(piece, start)
        while i >= 0:
            end = i + len(piece)
            if ((not left or i == 0 or not text[i - 1].isalnum())
                    and (not right or end == len(text) or not text[end].isalnum())):
                return i
            i = text.find(piece, i + 1)
        return None

    def line_at(self, i: int) -> int:
        """Line number of the original text at collapsed index i."""
        k = bisect.bisect_right(self._collapsed_starts, i) - 1
        original = self._original_starts[k] + (i - self._collapsed_starts[k])
        return self._first_line + bisect.bisect_right(self._newlines, original)

    def find_line(self, piece: str) -> int | None:
        """Line number where piece starts, or None if piece is not in the text."""
        i = self.find(piece)
        return None if i is None else self.line_at(i)

    def find_sequence(self, pieces: list[str]) -> list[int | None]:
        """Line of each piece, each searched after the end of the one before.

        A piece not found is None, and the next is searched after the last
        piece found.
        """
        lines: list[int | None] = []
        pos = 0
        for piece in pieces:
            i = self.find(piece, pos)
            if i is None:
                lines.append(None)
            else:
                lines.append(self.line_at(i))
                pos = i + len(piece)
        return lines


class _FileIndex:
    """Collapsed texts of one file's text: whole, and per pinned line range."""

    def __init__(self, raw: str):
        self.raw = raw
        self.whole = CollapsedText(raw)
        self._ranges: dict[tuple[int, int], CollapsedText] = {}

    def lines(self, first: int, last: int) -> CollapsedText:
        key = (first, last)
        if key not in self._ranges:
            selected = self.raw.split("\n")[first - 1:last]
            self._ranges[key] = CollapsedText("\n".join(selected), first_line=first)
        return self._ranges[key]


def _file_index(path: Path) -> _FileIndex:
    """The index of path's current text (OSError where it cannot be read).

    Inside a command scope (command_scope.py: one command, or one batch)
    the index is kept with the text it was built from, and served again
    only when the text read now equals that text. The index is a function
    of the text alone, so a changed file is never served stale, whatever
    its modification time and size say (a write within the clock's
    resolution, or a copy that keeps them, leaves both). Reading is 2 ms
    on a 2.2 MB file against 30 ms for building its index, which
    record-quotes did once per node in a batch. Outside a scope nothing
    is kept.
    """
    raw = path.read_text(encoding="utf-8", errors="replace")
    kept = cache("quotation_indexes")
    held = kept.get(path) if kept is not None else None
    if held is not None and held[0] == raw:
        return held[1]
    index = _FileIndex(raw)
    if kept is not None:
        kept[path] = (raw, index)
    return index


def _check_pieces(
    pieces: list[str], index: _FileIndex, pin: tuple[int, int] | None,
) -> tuple[str, list[tuple[str, str, int | None]]]:
    """Status of a quotation's pieces in one file, and (piece, status, line) of each.

    FOUND when all pieces stand in order within the pinned lines (or the
    whole file, where there is no pin); FOUND ELSEWHERE when they do so only
    in the whole file; MISSING otherwise.
    """
    if pin is not None:
        lines = index.lines(*pin).find_sequence(pieces)
        if all(line is not None for line in lines):
            return FOUND, [(p, FOUND, line) for p, line in zip(pieces, lines)]
    lines = index.whole.find_sequence(pieces)
    found = FOUND_ELSEWHERE if pin is not None else FOUND
    checked = [(p, found if line is not None else MISSING, line) for p, line in zip(pieces, lines)]
    status = found if all(line is not None for line in lines) else MISSING
    return status, checked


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
                    indexes[path] = _file_index(path)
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
                    status, checked = _check_pieces(pieces, indexes[path], pin)
                    candidate = (_RANK[status], ref, path, pin, status, checked)
                    if best is None or candidate[0] < best[0]:
                        best = candidate
                _, ref, path, pin, status, checked = best
                result = {
                    "quote": quote,
                    "status": status,
                    "source": ref,
                    "path": str(path),
                    "line": checked[0][2] if status != MISSING else None,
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
