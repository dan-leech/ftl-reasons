"""Refusing model calls: an environment variable and a key of the store.

Several commands send the text of a store to a language model through
``llm.invoke_model``. Either of two switches makes every such call refuse
before anything is sent:

- the environment variable ``REASONS_NO_MODEL``, set to anything other
  than empty or ``0``;
- the key ``model_calls`` in the store's own metadata (``network_meta`` in
  SQLite, ``rms_network_meta`` in PostgreSQL), so the refusal travels with
  every copy of the store file. ``reasons model-calls refuse`` sets it to
  ``refuse``; ``reasons model-calls allow`` removes it.

``invoke_model`` checks both switches before it spawns a process or builds
a client. It learns the store from ``using_store``, which the CLI enters
once the store is known and which ``refuses_model_calls`` enters at the
entry of each function handed a store that calls a model; a call made with
no store in use consults the environment alone.

This module imports nothing heavy, so the CLI can load it for every command.
"""

import functools
import inspect
import os
import shlex
import sqlite3
from contextlib import contextmanager
from typing import NamedTuple


NO_MODEL_ENV = "REASONS_NO_MODEL"
STORE_KEY = "model_calls"
STORE_REFUSE = "refuse"


class PgStore(NamedTuple):
    """A PostgreSQL store: a connection string and a domain."""
    conninfo: str
    domain_id: str


class ModelCallsRefused(Exception):
    """Raised instead of calling a model when a switch refuses model calls.

    ``switch`` is "environment" or "store"; ``store`` is the store whose
    key refused (None for the environment).
    """

    def __init__(self, message, switch, store=None):
        super().__init__(message)
        self.switch = switch
        self.store = store


def env_refuses() -> bool:
    """True when REASONS_NO_MODEL is set to anything but empty or 0."""
    return os.environ.get(NO_MODEL_ENV, "") not in ("", "0")


def _read_sqlite_key(db_path):
    # A store that does not exist yet has no key; it is not created here.
    path = os.fspath(db_path)
    if not os.path.isfile(path):
        return None
    conn = sqlite3.connect(path)
    try:
        has_meta = conn.execute(
            "SELECT 1 FROM sqlite_master "
            "WHERE type = 'table' AND name = 'network_meta'"
        ).fetchone()
        if not has_meta:
            return None
        row = conn.execute(
            "SELECT value FROM network_meta WHERE key = ?", (STORE_KEY,)
        ).fetchone()
    finally:
        conn.close()
    return row[0] if row else None


def read_store_key(store):
    """Return the store's model_calls value, or None when it is not set."""
    if store is None:
        return None
    if isinstance(store, PgStore):
        from .pg import PgApi
        with PgApi(store.conninfo, store.domain_id) as pg:
            return pg.get_network_meta(STORE_KEY)
    return _read_sqlite_key(store)


def value_refuses(value) -> bool:
    """The key refuses when it holds the value `model-calls refuse` writes."""
    return value == STORE_REFUSE


def describe_store(store) -> str:
    """Name a store for a message; never shows a PostgreSQL conninfo."""
    if isinstance(store, PgStore):
        return f"PostgreSQL domain {store.domain_id}"
    return os.fspath(store)


def _allow_command(store) -> str:
    if isinstance(store, PgStore):
        return (f"reasons --pg CONNINFO --domain-id "
                f"{shlex.quote(str(store.domain_id))} model-calls allow")
    return f"reasons --db {shlex.quote(os.fspath(store))} model-calls allow"


def refusal(store=None):
    """Return a ModelCallsRefused for the first switch that refuses, or None.

    The environment is consulted first, so a refusal by it never opens the
    store.
    """
    if env_refuses():
        return ModelCallsRefused(
            f"model calls are refused by the environment variable "
            f"{NO_MODEL_ENV} (set to {os.environ[NO_MODEL_ENV]!r}); nothing "
            f"was sent to a model. To allow them, unset {NO_MODEL_ENV} or "
            f"set it to 0.",
            switch="environment",
        )
    if store is not None and value_refuses(read_store_key(store)):
        return ModelCallsRefused(
            f"model calls are refused by the store {describe_store(store)} "
            f"(its metadata key {STORE_KEY} is set); nothing was sent to a "
            f"model. To allow them, run: {_allow_command(store)}",
            switch="store", store=store,
        )
    return None


def check_model_calls(store=None) -> None:
    """Raise ModelCallsRefused if a switch refuses model calls."""
    refused = refusal(store)
    if refused is not None:
        raise refused


# The store whose text is being worked on, as invoke_model sees it. A plain
# module global rather than a context variable, so that worker threads a
# command starts (the --parallel options) see the store of the call that
# started them.
_store_in_use = None


def store_in_use():
    return _store_in_use


@contextmanager
def using_store(store):
    """Make invoke_model consult this store's key; None keeps the outer one."""
    global _store_in_use
    if store is None:
        yield
        return
    previous = _store_in_use
    _store_in_use = store
    try:
        yield
    finally:
        _store_in_use = previous


def store_from_arguments(arguments):
    """The store named by a call's db_path, or pg_conninfo and domain_id."""
    conninfo = arguments.get("pg_conninfo")
    if conninfo:
        domain_id = arguments.get("domain_id")
        return PgStore(conninfo, domain_id) if domain_id else None
    return arguments.get("db_path")


def refuses_model_calls(when=None):
    """Decorate a function that is handed a store and calls a model.

    At entry, before the store is read, the switches are checked against
    the store named by the call's arguments, and the call raises
    ModelCallsRefused if one refuses. ``when(arguments)`` says whether this
    call would reach a model (a mode such as dry_run may not); a call that
    would not is let through. Either way the store is put in use for the
    duration of the call, so invoke_model sees it.
    """
    def decorate(fn):
        signature = inspect.signature(fn)

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            store = store_from_arguments(bound.arguments)
            if when is None or when(bound.arguments):
                check_model_calls(store)
            with using_store(store):
                return fn(*args, **kwargs)
        return wrapper
    return decorate
