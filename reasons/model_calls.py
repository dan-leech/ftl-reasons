"""Refusing model calls: an environment variable and a key of the store.

Several commands send the text of a store to a model: a language model
through ``llm.invoke_model``, or an embedding endpoint. Two switches make
such calls refuse before anything is sent:

- the environment variable ``REASONS_NO_MODEL``, set to anything other
  than empty or ``0``, refuses every model call, embeddings included;
- the key ``model_calls`` in the store's own metadata (``network_meta`` in
  SQLite, ``rms_network_meta`` in PostgreSQL). Its value is the level:
  ``refuse`` refuses every model call, embeddings included;
  ``refuse-language-models`` refuses language-model calls and leaves
  embedding calls to their configured endpoint. Any other value refuses
  every model call (fail closed); only a missing key allows.
  ``reasons model-calls refuse [--except-embeddings]`` sets it and
  ``reasons model-calls allow`` removes it.

The key is written and removed by one statement of its own (never by
rewriting the network) and then checkpointed into the main database file,
so a copy of that file carries it; ``Storage.save`` never touches it.

``invoke_model`` (and ``check_embedding_calls`` for an embedding module)
checks both switches before anything is spawned or sent. It learns the
store from ``using_store``, which the CLI enters once the store is known
and which ``refuses_model_calls`` enters at the entry of each function
handed a store that calls a model. The record is a context variable, so
each thread of execution has its own; code that starts worker threads runs
them through ``in_context`` so they see the record of the call that started
them. The key is read once per record and kept with it: a change made by
another process is seen by the next command, a change made in this process
through ``note_key_written`` (``api.refuse_model_calls`` calls it) at once.
A call made with no store in use consults the environment alone.

This module imports nothing heavy, so the CLI can load it for every command.
"""

import contextvars
import functools
import inspect
import os
import re
import shlex
import sqlite3
from contextlib import contextmanager
from typing import NamedTuple
from urllib.parse import urlsplit


NO_MODEL_ENV = "REASONS_NO_MODEL"
STORE_KEY = "model_calls"

LEVEL_ALL = "refuse"
LEVEL_LANGUAGE_MODELS = "refuse-language-models"
KNOWN_LEVELS = {
    LEVEL_ALL: "every model call, embeddings included",
    LEVEL_LANGUAGE_MODELS:
        "language-model calls; embedding calls go to their endpoint",
}
STORE_REFUSE = LEVEL_ALL

# The kinds of model call a level can refuse.
LANGUAGE_MODEL = "language-model"
EMBEDDING = "embedding"


class PgStore(NamedTuple):
    """A PostgreSQL store: a connection string and a domain.

    Its repr names the domain only: a connection string can hold a password.
    """
    conninfo: str
    domain_id: str

    def __repr__(self):
        return f"PgStore(domain_id={self.domain_id!r})"

    __str__ = __repr__


class ModelCallsRefused(BaseException):
    """Raised instead of calling a model when a switch refuses the call.

    It derives from BaseException, not Exception, for the reason task
    cancellation does: it must end the whole run. The per-batch
    ``except Exception`` handlers that let a run go on past one failed
    model call would otherwise swallow it, and the command would finish
    with exit 0. ``finally`` blocks and ``with`` exits still run.

    ``switch`` is "environment" or "store"; ``store`` names the store whose
    key refused (a path, or a PostgreSQL domain; never a connection string);
    ``level`` is the key's value.
    """

    def __init__(self, message, switch, store=None, level=None):
        super().__init__(message)
        self.switch = switch
        self.store = store
        self.level = level


def env_refuses() -> bool:
    """True when REASONS_NO_MODEL is set to anything but empty or 0."""
    return os.environ.get(NO_MODEL_ENV, "") not in ("", "0")


def level_refuses(value, kind=LANGUAGE_MODEL) -> bool:
    """Whether a key value refuses a call of this kind (fail closed)."""
    if value is None:
        return False
    if value == LEVEL_LANGUAGE_MODELS:
        return kind == LANGUAGE_MODEL
    return True


def describe_store(store) -> str:
    """Name a store for a message; never shows a PostgreSQL conninfo."""
    if isinstance(store, PgStore):
        return f"PostgreSQL domain {store.domain_id}"
    return os.fspath(store)


def redact(text, store) -> str:
    """Remove a PostgreSQL store's connection string and password from text."""
    text = str(text)
    if not isinstance(store, PgStore) or not store.conninfo:
        return text
    conninfo = str(store.conninfo)
    secrets = [conninfo]
    try:
        password = urlsplit(conninfo).password
    except ValueError:
        password = None
    if password:
        secrets.append(password)
    for match in re.finditer(r"password\s*=\s*('(?:[^'\\]|\\.)*'|\S+)",
                             conninfo):
        secrets.append(match.group(1).strip("'"))
    for secret in sorted(set(secrets), key=len, reverse=True):
        if secret:
            text = text.replace(secret, "***")
    return text


def _has_meta_table(conn) -> bool:
    return conn.execute(
        "SELECT 1 FROM sqlite_master "
        "WHERE type = 'table' AND name = 'network_meta'"
    ).fetchone() is not None


def _read_sqlite_key(db_path):
    # A store that does not exist yet has no key; it is not created here.
    path = os.fspath(db_path)
    if not os.path.isfile(path):
        return None
    conn = sqlite3.connect(path)
    try:
        if not _has_meta_table(conn):
            return None
        row = conn.execute(
            "SELECT value FROM network_meta WHERE key = ?", (STORE_KEY,)
        ).fetchone()
    finally:
        conn.close()
    return row[0] if row else None


def read_store_key(store):
    """Return the store's model_calls value, or None when it is not set.

    An unreadable store raises; callers refuse (fail closed).
    """
    if store is None:
        return None
    if isinstance(store, PgStore):
        from .pg import PgApi
        with PgApi(store.conninfo, store.domain_id) as pg:
            return pg.get_network_meta(STORE_KEY)
    return _read_sqlite_key(store)


def write_sqlite_key(db_path, value, only_if_absent=False) -> bool:
    """Set (value) or remove (None) the key by one statement of its own.

    The statement runs in its own transaction, so it neither waits for nor
    rewrites the rest of the network. The write-ahead log is then
    checkpointed into the main file. Returns True when the main file holds
    the change, False when another connection kept the checkpoint from
    completing (the change is made, but a copy of the main file alone taken
    now may not show it).
    """
    path = os.fspath(db_path)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Store not found: {path}")
    conn = sqlite3.connect(path)
    try:
        if not _has_meta_table(conn):
            raise LookupError(
                f"{path} is not a reasons store (it has no network_meta table)")
        with conn:
            if value is None:
                conn.execute("DELETE FROM network_meta WHERE key = ?",
                             (STORE_KEY,))
            else:
                verb = "INSERT OR IGNORE" if only_if_absent else "INSERT OR REPLACE"
                conn.execute(
                    f"{verb} INTO network_meta (key, value) VALUES (?, ?)",
                    (STORE_KEY, value),
                )
        # A reader holding an older snapshot keeps the checkpoint from
        # completing; wait for it a little, then report instead of hanging.
        conn.execute("PRAGMA busy_timeout = 1000")
        busy, log_frames, done = conn.execute(
            "PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
    finally:
        conn.close()
    return busy == 0 and log_frames == done


def _env_refusal():
    if not env_refuses():
        return None
    return ModelCallsRefused(
        f"model calls are refused by the environment variable "
        f"{NO_MODEL_ENV} (set to {os.environ[NO_MODEL_ENV]!r}); nothing "
        f"was sent to a model. To allow them, unset {NO_MODEL_ENV} or "
        f"set it to 0.",
        switch="environment",
    )


def _allow_command(store) -> str:
    if isinstance(store, PgStore):
        return (f"reasons --pg CONNINFO --domain-id "
                f"{shlex.quote(str(store.domain_id))} model-calls allow")
    return f"reasons --db {shlex.quote(os.fspath(store))} model-calls allow"


def store_refusal(store, value, kind=LANGUAGE_MODEL):
    """A ModelCallsRefused when this key value refuses this kind, or None."""
    if store is None or not level_refuses(value, kind):
        return None
    name = describe_store(store)
    return ModelCallsRefused(
        f"model calls are refused by the store {name} (its metadata key "
        f"{STORE_KEY} is {value!r}); nothing was sent to a model. To allow "
        f"them, run: {_allow_command(store)}",
        switch="store", store=name, level=value,
    )


def refusal(store=None, kind=LANGUAGE_MODEL):
    """Return a ModelCallsRefused for the first switch that refuses, or None.

    The environment is consulted first, so a refusal by it never opens the
    store.
    """
    refused = _env_refusal()
    if refused is not None or store is None:
        return refused
    return store_refusal(store, read_store_key(store), kind)


# The record of the store in use: which store, and its key once read.

_UNREAD = object()
UNREAD = _UNREAD  # for callers that pass along a key they did not read


class _Record:
    __slots__ = ("store", "value", "outer")

    def __init__(self, store, value, outer):
        self.store = store
        self.value = value
        self.outer = outer

    def read(self):
        if self.value is _UNREAD:
            self.value = read_store_key(self.store)
        return self.value


_record = contextvars.ContextVar("reasons_store_in_use", default=None)


def _same_store(a, b) -> bool:
    def identity(store):
        if isinstance(store, PgStore):
            return ("pg", store.conninfo, store.domain_id)
        return ("sqlite", os.path.realpath(os.fspath(store)))
    return identity(a) == identity(b)


def store_in_use():
    """The store of the call this thread of execution is in, or None."""
    record = _record.get()
    return record.store if record is not None else None


@contextmanager
def using_store(store, value=_UNREAD):
    """Make invoke_model consult this store's key; None keeps the outer one.

    ``value`` is the key as already read, so it is not read again.
    """
    if store is None:
        yield
        return
    current = _record.get()
    if (current is not None and value is _UNREAD
            and _same_store(current.store, store)):
        yield
        return
    token = _record.set(_Record(store, value, current))
    try:
        yield
    finally:
        _record.reset(token)


def note_key_written(store, value) -> None:
    """Tell the records of this store in use that its key is now value."""
    record = _record.get()
    while record is not None:
        if _same_store(record.store, store):
            record.value = value
        record = record.outer


def check_model_calls(kind=LANGUAGE_MODEL) -> None:
    """Raise ModelCallsRefused if a switch refuses a call of this kind.

    Consults the environment, then the key of the store in use. A key that
    cannot be read refuses (fail closed).
    """
    refused = _env_refusal()
    if refused is not None:
        raise refused
    record = _record.get()
    if record is None:
        return
    try:
        value = record.read()
    except Exception as e:  # noqa: BLE001 - any failure to read refuses
        name = describe_store(record.store)
        raise ModelCallsRefused(
            f"model calls are refused because the {STORE_KEY} key of the "
            f"store {name} cannot be read ({redact(e, record.store)}); "
            f"nothing was sent to a model.",
            switch="store", store=name,
        ) from None
    refused = store_refusal(record.store, value, kind)
    if refused is not None:
        raise refused


def check_embedding_calls() -> None:
    """Raise ModelCallsRefused if embedding calls are refused.

    For a module that sends text to an embedding endpoint: the environment
    variable refuses them; so does the key of the store in use at any level
    but ``refuse-language-models``.
    """
    check_model_calls(EMBEDDING)


def in_context(fn):
    """Wrap fn to run, in any thread, in a copy of the caller's context.

    Worker threads start with an empty context; code that hands work to a
    thread pool wraps the work with this so the record of the store in use
    goes with it. Each call runs in its own copy, so calls may overlap.
    """
    context = contextvars.copy_context()

    @functools.wraps(fn)
    def run(*args, **kwargs):
        return context.copy().run(fn, *args, **kwargs)
    return run


def store_from_arguments(arguments):
    """The store named by a call's db_path, or pg_conninfo and domain_id."""
    conninfo = arguments.get("pg_conninfo")
    if conninfo:
        domain_id = arguments.get("domain_id")
        return PgStore(conninfo, domain_id) if domain_id else None
    return arguments.get("db_path")


def refuses_model_calls(when=None, kind=LANGUAGE_MODEL):
    """Decorate a function that is handed a store and calls a model.

    At entry, before the store is read, the switches are checked against
    the store named by the call's arguments, and the call raises
    ModelCallsRefused if one refuses. ``when(arguments)`` says whether this
    call would reach a model (a mode such as dry_run may not); a call that
    would not is let through. Either way the store is put in use for the
    duration of the call, with its key as read at entry, so invoke_model
    sees it without reading it again.
    """
    def decorate(fn):
        signature = inspect.signature(fn)

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            store = store_from_arguments(bound.arguments)
            value = _UNREAD
            if when is None or when(bound.arguments):
                refused = _env_refusal()
                if refused is not None:
                    raise refused
                if store is not None:
                    current = _record.get()
                    if (current is not None and current.value is not _UNREAD
                            and _same_store(current.store, store)):
                        value = current.value
                    else:
                        value = read_store_key(store)
                    refused = store_refusal(store, value, kind)
                    if refused is not None:
                        raise refused
            with using_store(store, value):
                return fn(*args, **kwargs)
        return wrapper
    return decorate
