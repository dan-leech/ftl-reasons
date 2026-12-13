"""Caches that live for one command, or one batch of commands, and no longer.

A cache here answers for the state of files and repositories outside the
store, which another process may change at any time; holding an answer
for the life of a process (a library caller, a server) would let it
outlive what it answers for, and would keep its memory (an index of a
1.9 MB file with 200 pinned ranges took about 45 MB). The CLI opens one
scope per command it dispatches; a batch's steps run inside the batch's
scope, so they share it. Outside a scope cache() gives None and callers
keep nothing between calls.
"""

from contextlib import contextmanager

_scopes: list[dict[str, dict]] = []


@contextmanager
def command_scope():
    """Open a scope, or join the one already open (a batch step joins its
    batch's); every cache of a scope opened here is dropped when it ends."""
    if _scopes:
        yield
        return
    _scopes.append({})
    try:
        yield
    finally:
        _scopes.pop()


def cache(name: str) -> dict | None:
    """The scope's cache of that name, made empty on first use; None
    outside a scope."""
    if not _scopes:
        return None
    return _scopes[-1].setdefault(name, {})
