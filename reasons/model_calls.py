"""Refusing model calls: an environment variable and a key of the store.

Several commands send the text of a store to a model: a language model
through ``llm.invoke_model``, or an embedding endpoint. Two switches make
such calls refuse before anything is sent:

- the environment variable ``REASONS_NO_MODEL``, set to anything other
  than empty or ``0``, refuses every model call, embeddings included;
- the store's model_calls level. Its value ``refuse`` refuses every model
  call, embeddings included; ``refuse-language-models`` refuses
  language-model calls and leaves embedding calls to their configured
  endpoint. Any other value refuses every model call (fail closed); only a
  missing level allows. ``reasons model-calls refuse [--except-embeddings]``
  sets it and ``reasons model-calls allow`` removes it.

Where the level lives: in SQLite, the one-row table ``model_call_refusal``,
created by the first write of the level and read and written by single
statements, so that no save of the network, by this version or by a version
that does not know the level, touches it. (Unreleased earlier builds kept it
under the key ``model_calls`` of ``network_meta``; such a store is read as
holding that value, and the value moves to the table at the next write of
the level.) In PostgreSQL, the key ``model_calls`` of ``rms_network_meta``:
no writer of that table, in this version or earlier ones, deletes keys it
did not write. After a write in SQLite the write-ahead log is checkpointed
into the main database file, so a copy of that file carries the level.

``invoke_model`` (and ``check_embedding_calls`` for an embedding module)
checks both switches before anything is spawned or sent. It learns the
store from ``using_store``, which the CLI enters once the store is known
and which ``refuses_model_calls`` enters at the entry of each function
handed a store that calls a model. The record is a context variable, so
each thread of execution has its own; code that starts worker threads runs
them through ``in_context`` so they see the record of the call that started
them. The level is read from the store at every check, so a level set
during a run, by another process or thread, stops the rest of the run; once
a record has been refused, it stays refused without another read. A store
that was a file when its record was made refuses at a later call when that
file is gone, replaced by another file, or no longer a store (fail closed);
a file written over in place cannot be told from it, and its level is the
one obeyed. A call made with no store in use consults the environment alone.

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
REFUSAL_TABLE = "model_call_refusal"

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
    level refused (a path, or a PostgreSQL domain; never a connection
    string); ``level`` is the level's value.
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
    """Whether a level refuses a call of this kind (fail closed)."""
    if value is None:
        return False
    if value == LEVEL_LANGUAGE_MODELS:
        return kind == LANGUAGE_MODEL
    return True


def _strictness(value) -> int:
    if value is None:
        return 0
    if value == LEVEL_LANGUAGE_MODELS:
        return 1
    return 2  # refuse, or an unknown value, which counts as refuse


def stricter_level(current, incoming):
    """The level to keep where a store's level meets another one.

    ``refuse`` over ``refuse-language-models`` over none; an unknown value
    counts as ``refuse``. On a tie the current value stays; an unknown
    incoming value that wins is written as ``refuse``.
    """
    if _strictness(incoming) > _strictness(current):
        return incoming if incoming in KNOWN_LEVELS else LEVEL_ALL
    return current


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


def _tables(conn):
    return {row[0] for row in conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' "
        "AND name IN (?, ?)", (REFUSAL_TABLE, "network_meta"))}


def _read_level(conn):
    tables = _tables(conn)
    own = legacy = None
    if REFUSAL_TABLE in tables:
        row = conn.execute(
            f"SELECT level FROM {REFUSAL_TABLE} WHERE id = 1").fetchone()
        own = row[0] if row else None
    if "network_meta" in tables:
        row = conn.execute(
            "SELECT value FROM network_meta WHERE key = ?", (STORE_KEY,)
        ).fetchone()
        legacy = row[0] if row else None
    return stricter_level(own, legacy) if legacy is not None else own


def _read_sqlite_level(db_path, as_store=False):
    # A store that does not exist yet has no level; it is not created here.
    # The read is one connection, SELECTs only, closed at once. With
    # as_store, a path that holds no file, or a file with no network_meta
    # table, raises instead: the store a run started on is gone.
    path = os.fspath(db_path)
    if not os.path.isfile(path):
        if as_store:
            raise FileNotFoundError(f"the store {path} is no longer there")
        return None
    conn = sqlite3.connect(path)
    try:
        if as_store and "network_meta" not in _tables(conn):
            raise LookupError(f"{path} is no longer a reasons store")
        return _read_level(conn)
    finally:
        conn.close()


def _file_identity(path):
    """The (device, inode) of the file at path, or None when there is none."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_dev, st.st_ino) if os.path.isfile(path) else None


def read_store_key(store):
    """Return the store's model_calls level, or None when it is not set.

    An unreadable store raises; callers refuse (fail closed).
    """
    if store is None:
        return None
    if isinstance(store, PgStore):
        from .pg import PgApi
        with PgApi(store.conninfo, store.domain_id) as pg:
            return pg.get_network_meta(STORE_KEY)
    return _read_sqlite_level(store)


def update_sqlite_level(db_path, update):
    """Set the level to ``update(current level)`` in one transaction.

    ``update`` returns the new level, or None to remove it. The level is
    written by single statements of its own, never by rewriting the
    network; a value left by an earlier build in network_meta is moved to
    the table. The write-ahead log is then checkpointed into the main file.
    Returns (in_main_file, new level): in_main_file is False when another
    connection kept the checkpoint from completing (the change is made, but
    a copy of the main file alone taken now may not show it).
    """
    path = os.fspath(db_path)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Store not found: {path}")
    conn = sqlite3.connect(path, isolation_level=None)
    try:
        if "network_meta" not in _tables(conn):
            raise LookupError(
                f"{path} is not a reasons store (it has no network_meta table)")
        conn.execute(
            f"CREATE TABLE IF NOT EXISTS {REFUSAL_TABLE} ("
            "id INTEGER PRIMARY KEY CHECK (id = 1), level TEXT NOT NULL)")
        # IMMEDIATE takes the write lock before the level is read, so a
        # second writer waits (busy timeout) instead of reading the same
        # level; under a deferred BEGIN that writer's commit would make
        # this write fail with a busy-snapshot error.
        conn.execute("BEGIN IMMEDIATE")
        try:
            new = update(_read_level(conn))
            conn.execute("DELETE FROM network_meta WHERE key = ?",
                         (STORE_KEY,))
            if new is None:
                conn.execute(f"DELETE FROM {REFUSAL_TABLE}")
            else:
                conn.execute(
                    f"INSERT OR REPLACE INTO {REFUSAL_TABLE} (id, level) "
                    "VALUES (1, ?)", (str(new),))
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        # A reader holding an older snapshot keeps the checkpoint from
        # completing; wait for it a little, then report instead of hanging.
        conn.execute("PRAGMA busy_timeout = 1000")
        busy, log_frames, done = conn.execute(
            "PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
    finally:
        conn.close()
    return busy == 0 and log_frames == done, new


def write_sqlite_key(db_path, value) -> bool:
    """Set (value) or remove (None) the level; True when a copy carries it."""
    return update_sqlite_level(db_path, lambda current: value)[0]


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
    """A ModelCallsRefused when this level refuses this kind, or None."""
    if store is None or not level_refuses(value, kind):
        return None
    name = describe_store(store)
    return ModelCallsRefused(
        f"model calls are refused by the store {name} (its {STORE_KEY} "
        f"level is {value!r}); nothing was sent to a model. To allow "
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


# The record of the store in use, and the refusals it has met.

class _Record:
    __slots__ = ("store", "outer", "refused", "file")

    def __init__(self, store, outer):
        self.store = store
        self.outer = outer
        self.refused = {}  # kind -> the level that refused it
        # The SQLite file the store was when the record was made, or None
        # (PostgreSQL, or a store a command is about to create). A later
        # model call refuses when that file is no longer at the path.
        self.file = (None if isinstance(store, PgStore)
                     else _file_identity(os.fspath(store)))

    def read(self):
        """The level now; raises when the store's file is gone or replaced."""
        if self.file is None:
            return read_store_key(self.store)
        path = os.fspath(self.store)
        moved = FileNotFoundError(
            f"the store {path} is no longer the file it was when the "
            f"command started (moved, removed or replaced)")
        if _file_identity(path) != self.file:
            raise moved
        try:
            level = _read_sqlite_level(path, as_store=True)
        except Exception:
            # Another worker of the run can move the file between the check
            # above and the read; the read then fails with an I/O error.
            # Name the move, as the check would have; either way it refuses.
            if _file_identity(path) != self.file:
                raise moved from None
            raise
        # A read that succeeded may have opened another file, put at the path
        # after the check above: its level is used only if the path holds the
        # run's file now as well. A file put there later meets the next
        # call's check. Not seen: another file there only while the read
        # opened it, the run's file back by now (two replacements within one
        # read); sqlite3 does not tell which file it opened. A run that must
        # not call a model whatever happens to the file sets REASONS_NO_MODEL.
        if _file_identity(path) != self.file:
            raise moved
        return level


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
def using_store(store):
    """Make invoke_model consult this store's level; None keeps the outer one."""
    if store is None:
        yield
        return
    current = _record.get()
    if current is not None and _same_store(current.store, store):
        yield
        return
    token = _record.set(_Record(store, current))
    try:
        yield
    finally:
        _record.reset(token)


def check_model_calls(kind=LANGUAGE_MODEL) -> None:
    """Raise ModelCallsRefused if a switch refuses a call of this kind.

    Consults the environment, then reads the level of the store in use;
    a refusal is kept with the record, so a refused run stays refused. A
    level that cannot be read refuses (fail closed).
    """
    refused = _env_refusal()
    if refused is not None:
        raise refused
    record = _record.get()
    if record is None:
        return
    if kind in record.refused:
        raise store_refusal(record.store, record.refused[kind], kind)
    try:
        value = record.read()
    except Exception as e:  # noqa: BLE001 - any failure to read refuses
        name = describe_store(record.store)
        raise ModelCallsRefused(
            f"model calls are refused because the {STORE_KEY} level of the "
            f"store {name} cannot be read ({redact(e, record.store)}); "
            f"nothing was sent to a model.",
            switch="store", store=name,
        ) from None
    refused = store_refusal(record.store, value, kind)
    if refused is not None:
        record.refused[kind] = value
        raise refused


def check_embedding_calls() -> None:
    """Raise ModelCallsRefused if embedding calls are refused.

    For a module that sends text to an embedding endpoint: the environment
    variable refuses them; so does the level of the store in use at any
    value but ``refuse-language-models``.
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
    duration of the call, and its level is read again at every model call.
    """
    def decorate(fn):
        signature = inspect.signature(fn)

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            store = store_from_arguments(bound.arguments)
            if when is None or when(bound.arguments):
                refused = refusal(store, kind)
                if refused is not None:
                    raise refused
            with using_store(store):
                return fn(*args, **kwargs)
        return wrapper
    return decorate
