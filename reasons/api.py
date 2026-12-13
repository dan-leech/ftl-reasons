"""Functional Python API for the Reason Maintenance System.

This module provides standalone functions that any Python caller can use
(CLI, LangGraph tools, scripts) without dealing with Storage lifecycle
or argparse. A function that reads or changes a network takes db_path
(or a PostgreSQL connection) and loads the network through _with_network,
which keeps the last network loaded from each path in memory while the
file is unchanged; a function that changes the network saves it before
returning. The what-if functions work on a copy and save nothing;
clear_network_cache only drops that memory; the functions whose names
start with an underscore are helpers.

Most functions return dicts suitable for JSON serialization; a few return
a string (export_markdown, export_card, compact, lookup, search, and the
writers of plan files), a list (get_belief_set, list_nogoods, the plan
parsers) or nothing (clear_network_cache), as their annotations state.
"""

import copy
import json
import logging
import os
import re
import sqlite3
import sys
from collections.abc import Callable
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

from . import Justification
from . import pubsub
from .model_calls import EMBEDDING, refuses_model_calls
from .metadata import build_meta
from .network import Network
from .storage import PROPOSALS_SCHEMA, Storage


logger = logging.getLogger(__name__)

DEFAULT_DB = "reasons.db"

_network_cache: dict[str, tuple[float, Network]] = {}


class _Hold:
    """One store held open: loaded at its first use, saved once at its end.

    While a hold on a path is open, every _with_network call on that path,
    reading or writing, receives the same network and nothing is saved.
    "dirty" says a write context ended normally (the end saves); "failed"
    says a write context ended by an exception, which left the network in
    a state no single command would have saved (the end does not save;
    cli.cmd_batch runs the hold's earlier steps again from the store).
    """

    def __init__(self, db_path: str):
        self.db_path = db_path
        self.network: Network | None = None
        self.before: dict[str, str] | None = None
        self.dirty = False
        self.failed = False
        self.refused: str | None = None
        # A connection kept open on the store while the hold is: alone, a
        # command reads its sources with the store open (_Ctx), and SQLite
        # keeps the store's -wal and -shm files only while a connection is
        # open, so whether those files exist is then what it is alone.
        self.connection: sqlite3.Connection | None = None


class StoreFileRead(BaseException):
    """A command under a hold opened the held store's own file, or one of
    its journal files, as a file to read (as a node's source, for one).

    The bytes of those files depend on how many times the store was
    saved, and a hold saves fewer times than the same commands run one
    process each, so what such a read finds under a hold is not what it
    finds alone. Derived from BaseException so that a command's own
    "except Exception" does not take it for an error of its own.
    """


# The suffixes SQLite gives the files of a store beside the store's own.
_STORE_FILE_SUFFIXES = ("", "-wal", "-shm", "-journal")

# Real path of each file of each held store -> its hold. Read by the audit
# hook _refuse_store_file_open, installed at the first begin_hold.
_held_store_files: dict[str, "_Hold"] = {}
_open_hook_installed = False


def _refuse_store_file_open(event: str, args: tuple) -> None:
    """Audit hook: refuse an open of a held store's file (StoreFileRead).

    Every open of a file through Python (open, io.open, os.open, Path's
    read_bytes and read_text) raises the "open" audit event with the path
    first; SQLite opens the store in C and raises no such event. With no
    hold open the hook returns at the first test.
    """
    if not _held_store_files or event != "open":
        return
    path = args[0]
    if not isinstance(path, (str, bytes, os.PathLike)):
        return
    real = os.path.realpath(os.fsdecode(path))
    hold = _held_store_files.get(real)
    if hold is not None:
        hold.refused = real
        raise StoreFileRead(real)


# Open holds by the store's real path, so that every path naming the same
# file (a symbolic link, a relative path) reaches the one hold. A hold binds
# only the routes through _with_network; a command that reaches the store by
# its own connection must run with no hold open on that store (see
# begin_hold), and no other process may write the store while a hold is
# open, since the hold's save rewrites every table.
_holds: dict[str, _Hold] = {}


def _hold_key(db_path) -> str:
    return os.path.realpath(os.fspath(db_path))


def begin_hold(db_path: str) -> None:
    """Open a hold on a store: from now on _with_network loads it once.

    The caller must run only commands that reach the store through
    _with_network alone while the hold is open, and end it with
    end_hold before any other access to the store. While it is open, an
    open of the store's file or of its journal files through Python
    raises StoreFileRead.
    """
    global _open_hook_installed
    key = _hold_key(db_path)
    if key in _holds:
        raise RuntimeError(f"a hold on {db_path} is already open")
    hold = _holds[key] = _Hold(db_path)
    if not _open_hook_installed:
        sys.addaudithook(_refuse_store_file_open)
        _open_hook_installed = True
    for suffix in _STORE_FILE_SUFFIXES:
        _held_store_files[key + suffix] = hold
    if os.path.exists(db_path):
        hold.connection = sqlite3.connect(os.fspath(db_path))
        hold.connection.execute("SELECT COUNT(*) FROM sqlite_master").fetchone()


def hold_open(db_path: str) -> bool:
    return _hold_key(db_path) in _holds


def hold_state(db_path: str) -> dict:
    """{"loaded", "dirty", "failed", "refused"} of the open hold on a store;
    "refused" is the real path of a store file a command opened (see
    StoreFileRead), or None."""
    hold = _holds[_hold_key(db_path)]
    return {"loaded": hold.network is not None, "dirty": hold.dirty,
            "failed": hold.failed, "refused": hold.refused}


def end_hold(db_path: str, save: bool = True) -> bool:
    """Close the hold on a store; returns True when it saved.

    With save and a hold that is dirty and not failed: one save and the
    subscribers notified once of the change over the whole hold. Otherwise
    nothing is written. Either way the cached networks of every path that
    names the store are dropped, so the next reader loads what the file
    holds (a save does not always change the file's mtime: with another
    connection open it may stay in the write-ahead log).
    """
    key = _hold_key(db_path)
    hold = _holds.pop(key)
    for suffix in _STORE_FILE_SUFFIXES:
        _held_store_files.pop(key + suffix, None)
    for path in [p for p in _network_cache if _hold_key(p) == key]:
        del _network_cache[path]
    try:
        if not (save and hold.dirty and not hold.failed):
            return False
        store = Storage(db_path)
        try:
            store.save(hold.network)
        finally:
            store.close()
    finally:
        if hold.connection is not None:
            hold.connection.close()
    if hold.before is not None:
        after = {nid: n.truth_value for nid, n in hold.network.nodes.items()}
        pubsub.publish(pubsub.compute_changes(hold.before, after, db_path),
                       db_path)
    return True


def _is_visible(node, visible_to: list[str]) -> bool:
    """Check if a node is visible given the caller's access tags.

    A node is visible if its access_tags are all contained in visible_to.
    Nodes with no access_tags are always visible.
    """
    tags = node.metadata.get("access_tags", [])
    if not tags:
        return True
    visible_set = set(visible_to)
    return all(t in visible_set for t in tags)


def _get_node_tags(db_path: str, node_ids: list[str] | None = None) -> dict[str, list[str]]:
    """Load tags from node_tags table. Returns {node_id: [tag, ...]}."""
    conn = sqlite3.connect(db_path)
    try:
        if node_ids is not None and len(node_ids) > 0:
            placeholders = ",".join("?" * len(node_ids))
            rows = conn.execute(
                f"SELECT node_id, tag FROM node_tags WHERE node_id IN ({placeholders})",
                node_ids,
            ).fetchall()
        elif node_ids is not None:
            return {}
        else:
            rows = conn.execute("SELECT node_id, tag FROM node_tags").fetchall()
        result: dict[str, list[str]] = {}
        for nid, tag in rows:
            result.setdefault(nid, []).append(tag)
        return result
    finally:
        conn.close()


def _filter_by_tags(node_ids: list[str], tag_filters: dict[str, list[str]], db_path: str) -> list[str]:
    """Filter node IDs by tag criteria.

    tag_filters maps filter keys to value lists:
      {"topic": ["networking"], "status": ["needs-review"], "tag": ["topic:networking"]}

    For "tag" key: exact match (user provides full prefixed tag).
    For prefix keys: auto-prefixes and does contains match.
    All filter groups are ANDed. Within a group, values are ORed.
    """
    if not tag_filters:
        return node_ids

    all_tags = _get_node_tags(db_path, node_ids)

    result = []
    for nid in node_ids:
        node_tags = all_tags.get(nid, [])
        match = True
        for filter_key, filter_values in tag_filters.items():
            if filter_key == "tag":
                if not any(v in node_tags for v in filter_values):
                    match = False
                    break
            else:
                prefixed = [f"{filter_key}:{v}" for v in filter_values]
                if not any(p in node_tags for p in prefixed):
                    match = False
                    break
        if match:
            result.append(nid)
    return result


def _resolve_namespace(node_id: str, namespace: str | None) -> str:
    """Prefix node_id with namespace if provided and not already namespaced.

    Skips prefixing if the node_id already contains a ':' (already namespaced,
    possibly from a different namespace for cross-namespace references).
    """
    if namespace and ":" not in node_id:
        return f"{namespace}:{node_id}"
    return node_id


def _with_network(db_path: str, write: bool = False):
    """Context manager pattern for load/operate/save.

    Caches the Network object keyed by (db_path, mtime). Read-only calls
    reuse the cached network when the file hasn't changed. Write calls
    always load fresh, save, then update the cache.

    While a hold is open on db_path (begin_hold), the hold's network is
    given instead, loaded at its first use, and nothing is saved here.
    """
    hold = _holds.get(_hold_key(db_path))
    if hold is not None:
        return _HeldCtx(hold, write)

    class _Ctx:
        def __init__(self):
            self.store = None
            try:
                mtime = os.path.getmtime(db_path)
            except OSError:
                mtime = None
            cached = _network_cache.get(db_path)
            if cached and mtime is not None and cached[0] == mtime and not write:
                self.network = cached[1]
            else:
                self.store = Storage(db_path)
                self.network = self.store.load()
            self._before: dict[str, str] | None = None

        def __enter__(self):
            if write and pubsub.has_subscribers(db_path):
                self._before = {
                    nid: n.truth_value
                    for nid, n in self.network.nodes.items()
                }
            return self.network

        def __exit__(self, exc_type, exc_val, exc_tb):
            if write and exc_type is None:
                if self.store:
                    self.store.save(self.network)
                    if self._before is not None:
                        after = {
                            nid: n.truth_value
                            for nid, n in self.network.nodes.items()
                        }
                        events = pubsub.compute_changes(
                            self._before, after, db_path
                        )
                        pubsub.publish(events, db_path)
            if self.store:
                self.store.close()
            if not (write and exc_type is not None):
                try:
                    mtime = os.path.getmtime(db_path)
                    _network_cache[db_path] = (mtime, self.network)
                except OSError:
                    pass
            return False

    return _Ctx()


class _HeldCtx:
    """The store's context under a hold: the held network, never a save."""

    def __init__(self, hold: _Hold, write: bool):
        self.hold = hold
        self.write = write
        if hold.network is None:
            store = Storage(hold.db_path)
            try:
                hold.network = store.load()
            finally:
                store.close()
            if pubsub.has_subscribers(hold.db_path):
                hold.before = {nid: n.truth_value
                               for nid, n in hold.network.nodes.items()}

    def __enter__(self):
        return self.hold.network

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.write:
            if exc_type is None:
                self.hold.dirty = True
            else:
                self.hold.failed = True
        return False


def clear_network_cache(db_path: str | None = None) -> None:
    """Clear the in-memory network cache.

    Args:
        db_path: If given, clear only that path. Otherwise clear all.
    """
    if db_path is None:
        _network_cache.clear()
    else:
        _network_cache.pop(db_path, None)


def _pg_dispatch(pg_conninfo, domain_id, method_name, **kwargs):
    """Dispatch a call to the PostgreSQL backend."""
    from .pg import PgApi
    with PgApi(pg_conninfo, domain_id) as pg:
        return getattr(pg, method_name)(**kwargs)


def init_db(db_path: str = DEFAULT_DB, force: bool = False,
            project_name: str = "",
            pg_conninfo=None, domain_id=None) -> dict:
    """Initialize a new RMS database.

    Args:
        db_path: Path to the database file.
        force: Overwrite existing database if True.
        project_name: Name for this belief network (defaults to DB filename stem).

    Returns: {"db_path": str, "created": bool}
    """
    if pg_conninfo:
        return _pg_dispatch(pg_conninfo, domain_id, "init_db",
                            project_name=project_name)
    p = Path(db_path)
    if p.exists() and not force:
        raise FileExistsError(f"Database already exists: {db_path}")
    if p.exists() and force:
        p.unlink()
    store = Storage(db_path, project_name=project_name)
    store.close()
    return {"db_path": str(p), "created": True}


def ensure_namespace(namespace: str, db_path: str = DEFAULT_DB,
                     pg_conninfo=None, domain_id=None) -> dict:
    """Ensure a namespace premise node exists (namespace:active).

    Creates the premise if it doesn't exist. This is the node that all
    beliefs in this namespace depend on — retracting it cascades OUT
    every belief from this namespace.

    Returns: {"namespace": str, "active_node": str, "created": bool}
    """
    if pg_conninfo:
        return _pg_dispatch(pg_conninfo, domain_id, "ensure_namespace",
                            namespace=namespace)
    active_id = f"{namespace}:active"
    with _with_network(db_path, write=True) as net:
        created = False
        if active_id not in net.nodes:
            net.add_node(
                id=active_id,
                text=f"Agent '{namespace}' beliefs are trusted",
                metadata={"agent": namespace, "role": "agent_premise"},
            )
            created = True
        return {"namespace": namespace, "active_node": active_id, "created": created}


def list_namespaces(db_path: str = DEFAULT_DB,
                    pg_conninfo=None, domain_id=None) -> dict:
    """List all namespaces (agents) in the database.

    Detects namespaces by looking for nodes with ':active' suffix
    that have agent_premise role in metadata.

    Returns: {"namespaces": list[dict]}
    """
    if pg_conninfo:
        return _pg_dispatch(pg_conninfo, domain_id, "list_namespaces")
    with _with_network(db_path) as net:
        namespaces = []
        for nid, node in sorted(net.nodes.items()):
            if nid.endswith(":active") and node.metadata.get("role") == "agent_premise":
                ns = nid[:-len(":active")]
                # Count beliefs in this namespace
                count = sum(1 for n in net.nodes if n.startswith(f"{ns}:") and n != nid)
                in_count = sum(
                    1 for n, nd in net.nodes.items()
                    if n.startswith(f"{ns}:") and n != nid and nd.truth_value == "IN"
                )
                namespaces.append({
                    "namespace": ns,
                    "active_node": nid,
                    "active": node.truth_value == "IN",
                    "total_beliefs": count,
                    "in_beliefs": in_count,
                })
        return {"namespaces": namespaces}


def _model_calls_store(db_path, pg_conninfo, domain_id):
    from .model_calls import PgStore
    if pg_conninfo:
        return PgStore(pg_conninfo, domain_id)
    if not os.path.isfile(db_path):
        raise FileNotFoundError(f"Store not found: {db_path}")
    return db_path


def model_calls_status(db_path: str = DEFAULT_DB,
                       pg_conninfo=None, domain_id=None) -> dict:
    """Report whether model calls are refused for this store.

    Returns: {"store": str, "value": str | None, "known_level": bool,
              "env_refuses": bool, "refused": bool,
              "embeddings_refused": bool}
    ``value`` is the key's raw value (None when it is not set); ``refused``
    says whether language-model calls are refused, ``embeddings_refused``
    whether embedding calls are. A store that cannot be read raises.
    """
    from . import model_calls
    store = _model_calls_store(db_path, pg_conninfo, domain_id)
    value = model_calls.read_store_key(store)
    env_refuses = model_calls.env_refuses()
    return {
        "store": model_calls.describe_store(store),
        "value": value,
        "known_level": value in model_calls.KNOWN_LEVELS,
        "env_refuses": env_refuses,
        "refused": env_refuses or model_calls.level_refuses(
            value, model_calls.LANGUAGE_MODEL),
        "embeddings_refused": env_refuses or model_calls.level_refuses(
            value, model_calls.EMBEDDING),
    }


def _write_model_calls_key(value, db_path, pg_conninfo, domain_id) -> bool:
    """Write (or with None remove) the key; True when a copy carries it."""
    from . import model_calls
    _model_calls_store(db_path, pg_conninfo, domain_id)  # the store exists
    if pg_conninfo:
        if not _pg_dispatch(pg_conninfo, domain_id, "holds_data"):
            raise LookupError(
                f"PostgreSQL domain {domain_id} holds no data; check "
                f"--domain-id, or run init for it first")
        if value is None:
            _pg_dispatch(pg_conninfo, domain_id, "delete_network_meta",
                         key=model_calls.STORE_KEY)
        else:
            _pg_dispatch(pg_conninfo, domain_id, "set_network_meta",
                         key=model_calls.STORE_KEY, value=value)
        in_main_file = True
    else:
        in_main_file = model_calls.write_sqlite_key(db_path, value)
    return in_main_file


def _carry_level(data, db_path=DEFAULT_DB, pg_conninfo=None, domain_id=None):
    """Raise the store's level to the stricter of its own and an export's.

    Called before any node of the export is written, so a file that fails
    part way leaves the store at least as refusing as the file. Returns
    None when the file carries no level, else whether a copy of the main
    database file carries the result (always True for PostgreSQL).
    """
    from . import model_calls
    meta = data.get("meta") if isinstance(data, dict) else None
    level = meta.get(model_calls.STORE_KEY) if isinstance(meta, dict) else None
    if level is None:
        return None
    level = str(level)
    if pg_conninfo:
        current = _pg_dispatch(pg_conninfo, domain_id, "get_network_meta",
                               key=model_calls.STORE_KEY)
        new = model_calls.stricter_level(current, level)
        if new != current:
            _pg_dispatch(pg_conninfo, domain_id, "set_network_meta",
                         key=model_calls.STORE_KEY, value=new)
        return True
    if not os.path.isfile(db_path):
        Storage(db_path).close()
    return model_calls.update_sqlite_level(
        db_path, lambda current: model_calls.stricter_level(current, level))[0]


def refuse_model_calls(db_path: str = DEFAULT_DB,
                       pg_conninfo=None, domain_id=None,
                       except_embeddings: bool = False) -> dict:
    """Set the store's model_calls key, so model calls on it refuse.

    The level is ``refuse`` (every model call, embeddings included), or
    with except_embeddings ``refuse-language-models``. The key is written
    by one statement of its own and checkpointed into the main file.
    Returns model_calls_status() plus "in_main_file": False when another
    connection kept the checkpoint from completing, so a copy of the main
    file taken now may not carry the key.
    """
    from .model_calls import LEVEL_ALL, LEVEL_LANGUAGE_MODELS
    level = LEVEL_LANGUAGE_MODELS if except_embeddings else LEVEL_ALL
    in_main_file = _write_model_calls_key(level, db_path, pg_conninfo,
                                          domain_id)
    result = model_calls_status(db_path, pg_conninfo, domain_id)
    result["in_main_file"] = in_main_file
    return result


def allow_model_calls(db_path: str = DEFAULT_DB,
                      pg_conninfo=None, domain_id=None) -> dict:
    """Remove the store's model_calls key. Returns model_calls_status().

    REASONS_NO_MODEL, if set, still refuses; the status says so. As with
    refuse_model_calls, "in_main_file" is False when a copy of the main
    file taken now may still carry the key.
    """
    in_main_file = _write_model_calls_key(None, db_path, pg_conninfo,
                                          domain_id)
    result = model_calls_status(db_path, pg_conninfo, domain_id)
    result["in_main_file"] = in_main_file
    return result


SOURCE_TYPES = {"code", "document", "self-description", "derived"}


def add_node(
    node_id: str,
    text: str,
    sl: str = "",
    cp: str = "",
    unless: str = "",
    label: str = "",
    source: str = "",
    source_url: str = "",
    namespace: str | None = None,
    any_mode: bool = False,
    access_tags: list[str] | None = None,
    example: str | None = None,
    source_type: str = "",
    accepted_pr: str = "",
    db_path: str = DEFAULT_DB,
    pg_conninfo=None, domain_id=None,
) -> dict:
    """Add a node to the network.

    Args:
        node_id: Node identifier
        text: Node text
        sl: Comma-separated antecedent IDs for SL justification
        cp: Comma-separated antecedent IDs for CP justification
        unless: Comma-separated outlist IDs (must be OUT for justification to hold)
        label: Justification label
        source: Provenance (repo:path)
        namespace: Optional namespace prefix (auto-creates ns:active premise)
        any_mode: If True, expand SL into one justification per antecedent (OR)
        access_tags: Data source provenance tags for access control
        db_path: Path to RMS database

    Returns: {"node_id": str, "truth_value": str, "type": str, "premise_count": int}
    """
    if pg_conninfo:
        if any_mode:
            raise NotImplementedError("any_mode is not supported with PostgreSQL")
        return _pg_dispatch(pg_conninfo, domain_id, "add_node",
                            node_id=node_id, text=text, sl=sl, cp=cp, unless=unless,
                            label=label, source=source, source_url=source_url,
                            access_tags=access_tags, namespace=namespace,
                            example=example)
    outlist = [o.strip() for o in unless.split(",") if o.strip()] if unless else []
    justifications = []
    if sl:
        antecedents = [a.strip() for a in sl.split(",")]
        if any_mode and len(antecedents) > 1:
            for a in antecedents:
                justifications.append(Justification(type="SL", antecedents=[a], outlist=outlist, label=label))
        else:
            justifications.append(Justification(type="SL", antecedents=antecedents, outlist=outlist, label=label))
    elif cp:
        antecedents = [a.strip() for a in cp.split(",")]
        justifications.append(Justification(type="CP", antecedents=antecedents, outlist=outlist, label=label))
    elif outlist:
        # Outlist-only justification (no inlist) — premise that holds unless something is believed
        justifications.append(Justification(type="SL", antecedents=[], outlist=outlist, label=label))

    with _with_network(db_path, write=True) as net:
        # Namespace support: prefix node_id and add dependency on ns:active
        if namespace:
            node_id = _resolve_namespace(node_id, namespace)
            active_id = f"{namespace}:active"

            # Ensure the namespace premise exists
            if active_id not in net.nodes:
                net.add_node(
                    id=active_id,
                    text=f"Agent '{namespace}' beliefs are trusted",
                    metadata={"agent": namespace, "role": "agent_premise"},
                )

            # Add ns:active as antecedent to the justification
            if justifications:
                # Prepend active_id to existing antecedents
                j = justifications[0]
                if active_id not in j.antecedents:
                    j.antecedents.insert(0, active_id)
            else:
                # No explicit justification — create SL depending on ns:active
                justifications.append(Justification(
                    type="SL",
                    antecedents=[active_id],
                    outlist=outlist,
                    label=label or f"added by agent: {namespace}",
                ))

            # Also resolve namespace in antecedent references
            for j in justifications:
                j.antecedents = [_resolve_namespace(a, namespace) for a in j.antecedents]
                j.outlist = [_resolve_namespace(o, namespace) for o in j.outlist]

        if source_type and source_type not in SOURCE_TYPES:
            raise ValueError(
                f"Invalid source_type '{source_type}'. "
                f"Must be one of: {', '.join(sorted(SOURCE_TYPES))}"
            )

        metadata = {}
        if access_tags:
            metadata["access_tags"] = sorted(set(access_tags))
        if example is not None:
            metadata["example"] = example
        if source_type:
            metadata["source_type"] = source_type
        if accepted_pr:
            metadata["accepted_pr"] = accepted_pr

        for j in justifications:
            net._refuse_own_outlist(node_id, j)
        node = net.add_node(
            id=node_id,
            text=text,
            justifications=justifications or None,
            source=source,
            source_url=source_url,
            metadata=metadata or None,
        )
        jtype = justifications[0].type if justifications else "premise"
        max_premises = max((len(j.antecedents) for j in justifications), default=0)
        result = {
            "node_id": node_id,
            "truth_value": node.truth_value,
            "type": jtype,
            "premise_count": max_premises,
        }
        _add_unsettled(net, result)

    return result


def add_justification(
    node_id: str,
    sl: str = "",
    cp: str = "",
    unless: str = "",
    label: str = "",
    namespace: str | None = None,
    any_mode: bool = False,
    db_path: str = DEFAULT_DB,
    pg_conninfo=None, domain_id=None,
) -> dict:
    """Add a new justification to an existing node.

    Args:
        node_id: Node to add justification to
        sl: Comma-separated antecedent IDs for SL justification
        cp: Comma-separated antecedent IDs for CP justification
        unless: Comma-separated outlist IDs (must be OUT for justification to hold)
        label: Justification label
        namespace: Optional namespace prefix
        any_mode: If True, expand SL into one justification per antecedent (OR; not supported with PostgreSQL)
        db_path: Path to RMS database

    Returns: {"node_id", "old_truth_value", "new_truth_value", "changed", "premise_count"}
    """
    if pg_conninfo:
        if any_mode:
            raise NotImplementedError("any_mode is not supported with PostgreSQL")
        return _pg_dispatch(pg_conninfo, domain_id, "add_justification",
                            node_id=node_id, sl=sl, cp=cp, unless=unless,
                            label=label, namespace=namespace)
    outlist = [o.strip() for o in unless.split(",") if o.strip()] if unless else []

    if sl:
        antecedents = [a.strip() for a in sl.split(",")]
        jtype = "SL"
    elif cp:
        antecedents = [a.strip() for a in cp.split(",")]
        jtype = "CP"
    elif outlist:
        antecedents = []
        jtype = "SL"
    else:
        raise ValueError("Must provide --sl, --cp, or --unless")

    with _with_network(db_path, write=True) as net:
        if namespace:
            node_id = _resolve_namespace(node_id, namespace)
            antecedents = [_resolve_namespace(a, namespace) for a in antecedents]
            outlist = [_resolve_namespace(o, namespace) for o in outlist]

        if any_mode and jtype == "SL" and len(antecedents) > 1:
            result = None
            for a in antecedents:
                j = Justification(type="SL", antecedents=[a], outlist=outlist, label=label)
                result = net.add_justification(node_id, j)
            result["premise_count"] = 1
            return result

        justification = Justification(
            type=jtype, antecedents=antecedents, outlist=outlist, label=label,
        )
        result = net.add_justification(node_id, justification)
        result["premise_count"] = len(antecedents)
        return result


def retract_node(node_id: str, reason: str = "", db_path: str = DEFAULT_DB,
                 pg_conninfo=None, domain_id=None) -> dict:
    """Retract a node and cascade.

    Args:
        node_id: Node to retract
        reason: Why this node is being retracted
        db_path: Path to database

    Returns: {"changed", "went_out", "went_in", "restoration_hints"}
    """
    if pg_conninfo:
        return _pg_dispatch(pg_conninfo, domain_id, "retract_node",
                            node_id=node_id, reason=reason)
    with _with_network(db_path, write=True) as net:
        before = {nid: n.truth_value for nid, n in net.nodes.items()}
        changed = net.retract(node_id, reason=reason)
        went_out = [nid for nid in changed if before.get(nid) == "IN" and net.nodes[nid].truth_value == "OUT"]
        went_in = [nid for nid in changed if before.get(nid) == "OUT" and net.nodes[nid].truth_value == "IN"]

        hints = []
        for nid in went_out:
            if nid == node_id:
                continue
            node = net.nodes[nid]
            for j in node.justifications:
                if j.type == "SL" and len(j.antecedents) >= 2:
                    still_in = [a for a in j.antecedents if a in net.nodes and net.nodes[a].truth_value == "IN"]
                    if still_in:
                        hints.append({
                            "node_id": nid,
                            "all_premises": j.antecedents,
                            "surviving_premises": still_in,
                        })
                    break

        return _add_unsettled(net, {"changed": changed, "went_out": went_out, "went_in": went_in,
                                    "restoration_hints": hints})


def what_if_retract(node_id: str, db_path: str = DEFAULT_DB,
                   pg_conninfo=None, domain_id=None) -> dict:
    """Simulate retracting a node without mutating the database.

    Loads the network read-only, performs the retraction in memory,
    and returns the cascade effects. The database is not modified.
    Tracks both nodes that go OUT (cascade) and nodes that go IN
    (restoration from outlist — gated beliefs whose blocker is removed).

    Returns: {"node_id": str, "retracted": list[dict], "restored": list[dict], ...}
    """
    if pg_conninfo:
        return _pg_dispatch(pg_conninfo, domain_id, "what_if_retract",
                            node_id=node_id)

    with _with_network(db_path, write=False) as net:
        if node_id not in net.nodes:
            raise KeyError(f"Node '{node_id}' not found")

        node = net.nodes[node_id]
        if node.truth_value == "OUT":
            return {
                "node_id": node_id,
                "already_out": True,
                "retracted": [],
                "restored": [],
                "total_affected": 0,
            }

        # Work on a copy to avoid corrupting the cached network
        net = copy.deepcopy(net)

        # Snapshot truth values before
        before = {nid: n.truth_value for nid, n in net.nodes.items()}

        # Perform retraction in memory (not saved)
        changed = net.retract(node_id)

        # Separate into retracted (went OUT) and restored (went IN)
        retracted = []
        restored = []
        for nid in changed:
            if nid == node_id:
                continue
            n = net.nodes[nid]
            info = {
                "id": nid,
                "text": n.text,
                "depth": _cascade_depth(net, nid, node_id),
                "dependents": len(n.dependents),
            }
            if before[nid] == "IN" and n.truth_value == "OUT":
                retracted.append(info)
            elif before[nid] == "OUT" and n.truth_value == "IN":
                restored.append(info)

        retracted.sort(key=lambda c: (c["depth"], c["id"]))
        restored.sort(key=lambda c: (c["depth"], c["id"]))

        return {
            "node_id": node_id,
            "already_out": False,
            "retracted": retracted,
            "restored": restored,
            "total_affected": len(retracted) + len(restored),
        }


def what_if_assert(node_id: str, db_path: str = DEFAULT_DB,
                  pg_conninfo=None, domain_id=None) -> dict:
    """Simulate asserting (restoring) a node without mutating the database.

    Shows what would change if a currently-OUT node were asserted back to IN.
    Tracks both nodes that go IN (restoration cascade) and nodes that go OUT
    (outlist-gated beliefs that lose their justification when this node goes IN).

    Returns: {"node_id": str, "retracted": list[dict], "restored": list[dict], ...}
    """
    if pg_conninfo:
        return _pg_dispatch(pg_conninfo, domain_id, "what_if_assert",
                            node_id=node_id)

    with _with_network(db_path, write=False) as net:
        if node_id not in net.nodes:
            raise KeyError(f"Node '{node_id}' not found")

        node = net.nodes[node_id]
        if node.truth_value == "IN":
            return {
                "node_id": node_id,
                "already_in": True,
                "retracted": [],
                "restored": [],
                "total_affected": 0,
            }

        # Work on a copy to avoid corrupting the cached network
        net = copy.deepcopy(net)

        # Snapshot truth values before
        before = {nid: n.truth_value for nid, n in net.nodes.items()}

        # Perform assertion in memory (not saved)
        changed = net.assert_node(node_id)

        # Separate into restored (went IN) and retracted (went OUT)
        retracted = []
        restored = []
        for nid in changed:
            if nid == node_id:
                continue
            n = net.nodes[nid]
            info = {
                "id": nid,
                "text": n.text,
                "depth": _cascade_depth(net, nid, node_id),
                "dependents": len(n.dependents),
            }
            if before[nid] == "IN" and n.truth_value == "OUT":
                retracted.append(info)
            elif before[nid] == "OUT" and n.truth_value == "IN":
                restored.append(info)

        retracted.sort(key=lambda c: (c["depth"], c["id"]))
        restored.sort(key=lambda c: (c["depth"], c["id"]))

        return {
            "node_id": node_id,
            "already_in": False,
            "retracted": retracted,
            "restored": restored,
            "total_affected": len(retracted) + len(restored),
        }


def what_if_supersede(old_id: str, new_text: str, new_id: str | None = None,
                      db_path: str = DEFAULT_DB,
                      pg_conninfo=None, domain_id=None) -> dict:
    """Simulate superseding old_id with new_text without mutating the database.

    Adds a new node in memory, supersedes old_id, and returns the cascade
    effects. The database is not modified.

    Returns: {"old_id": str, "new_id": str, "retracted": list[dict],
              "restored": list[dict], "total_affected": int}
    """
    if pg_conninfo:
        return _pg_dispatch(pg_conninfo, domain_id, "what_if_supersede",
                            old_id=old_id, new_text=new_text, new_id=new_id)

    with _with_network(db_path, write=False) as net:
        if old_id not in net.nodes:
            raise KeyError(f"Node '{old_id}' not found")

        old_node = net.nodes[old_id]
        if old_node.truth_value == "OUT":
            return {
                "old_id": old_id,
                "new_id": new_id,
                "already_out": True,
                "retracted": [],
                "restored": [],
                "total_affected": 0,
            }

        net = copy.deepcopy(net)

        if not new_id:
            base = f"{old_id}-v2"
            new_id = base
            suffix = 3
            while new_id in net.nodes:
                new_id = f"{old_id}-v{suffix}"
                suffix += 1

        before = {nid: n.truth_value for nid, n in net.nodes.items()}

        old_node = net.nodes[old_id]
        old_tags = old_node.metadata.get("access_tags")
        metadata = {"access_tags": old_tags} if old_tags else {}
        net.add_node(
            id=new_id,
            text=new_text,
            source=old_node.source,
            source_url=old_node.source_url,
            metadata=metadata,
        )
        net.supersede(old_id, new_id)

        retracted = []
        restored = []
        for nid in before:
            if nid == old_id:
                continue
            n = net.nodes[nid]
            if before[nid] == "IN" and n.truth_value == "OUT":
                info = {
                    "id": nid,
                    "text": n.text,
                    "depth": _cascade_depth(net, nid, old_id),
                    "dependents": len(n.dependents),
                }
                retracted.append(info)
            elif before[nid] == "OUT" and n.truth_value == "IN":
                info = {
                    "id": nid,
                    "text": n.text,
                    "depth": _cascade_depth(net, nid, old_id),
                    "dependents": len(n.dependents),
                }
                restored.append(info)

        retracted.sort(key=lambda c: (c["depth"], c["id"]))
        restored.sort(key=lambda c: (c["depth"], c["id"]))

        return {
            "old_id": old_id,
            "new_id": new_id,
            "already_out": False,
            "retracted": retracted,
            "restored": restored,
            "total_affected": len(retracted) + len(restored),
        }


def _cascade_depth(net, target_id: str, retracted_id: str) -> int:
    """Find the shortest justification path from retracted node to target."""
    from collections import deque
    visited = {retracted_id}
    queue = deque([(retracted_id, 0)])
    while queue:
        current_id, depth = queue.popleft()
        current = net.nodes[current_id]
        for dep_id in current.dependents:
            if dep_id in visited:
                continue
            if dep_id == target_id:
                return depth + 1
            visited.add(dep_id)
            queue.append((dep_id, depth + 1))
    return 0


def assert_node(node_id: str, db_path: str = DEFAULT_DB,
                pg_conninfo=None, domain_id=None) -> dict:
    """Assert a node and cascade restoration.

    Ends the node's retraction: a premise goes IN, a derived node takes the
    value its justifications give.

    Returns: {"changed": list[str], "went_out": list[str], "went_in": list[str],
              "truth_value": str}
    """
    if pg_conninfo:
        return _pg_dispatch(pg_conninfo, domain_id, "assert_node",
                            node_id=node_id)

    with _with_network(db_path, write=True) as net:
        before = {nid: n.truth_value for nid, n in net.nodes.items()}
        changed = net.assert_node(node_id)
        went_out = [nid for nid in changed if before.get(nid) == "IN" and net.nodes[nid].truth_value == "OUT"]
        went_in = [nid for nid in changed if before.get(nid) == "OUT" and net.nodes[nid].truth_value == "IN"]
        return _add_unsettled(net, {"changed": changed, "went_out": went_out, "went_in": went_in,
                                    "truth_value": net.nodes[node_id].truth_value})


def propagate(db_path: str = DEFAULT_DB,
              pg_conninfo=None, domain_id=None) -> dict:
    if pg_conninfo:
        return _pg_dispatch(pg_conninfo, domain_id, "propagate")
    with _with_network(db_path, write=True) as net:
        changed = net.recompute_all()
        return _add_unsettled(net, {"changed": changed})


def _add_unsettled(net, result: dict) -> dict:
    """List the components the operation left without a consistent value:
    "unsettled", cycles through an outlist that have no admissible
    labelling given the values they rest on outside them; and
    "undecided", components whose search stopped at its bound first."""
    if net.unsettled:
        result["unsettled"] = [list(c) for c in net.unsettled]
    if net.undecided:
        result["undecided"] = [list(c) for c in net.undecided]
    return result


def get_status(visible_to: list[str] | None = None, db_path: str = DEFAULT_DB,
               namespace: str | None = None,
               status_filter: str | None = None,
               premises_only: bool = False,
               limit: int | None = None,
               offset: int = 0,
               pg_conninfo=None, domain_id=None) -> dict:
    """Get network status with optional filtering.

    Returns: {
        "nodes": list[dict],
        "in_count": int, "out_count": int, "total": int,
        "premise_count": int, "derived_count": int,
        "challenged_count": int, "superseded_count": int,
        "by_namespace": dict[str, {"in": int, "out": int, "total": int}],
    }
    """
    if pg_conninfo:
        return _pg_dispatch(pg_conninfo, domain_id, "get_status",
                            visible_to=visible_to)

    with _with_network(db_path) as net:
        nodes = []
        in_count = 0
        out_count = 0
        premise_count = 0
        derived_count = 0
        challenged_count = 0
        superseded_count = 0
        by_namespace: dict[str, dict] = {}

        for nid, node in sorted(net.nodes.items()):
            if visible_to is not None and not _is_visible(node, visible_to):
                continue
            if namespace and not nid.startswith(f"{namespace}:"):
                continue

            ns = nid.rsplit(":", 1)[0] if ":" in nid else "(default)"
            if ns not in by_namespace:
                by_namespace[ns] = {"in": 0, "out": 0, "total": 0}
            by_namespace[ns]["total"] += 1
            if node.truth_value == "IN":
                by_namespace[ns]["in"] += 1
                in_count += 1
            else:
                by_namespace[ns]["out"] += 1
                out_count += 1

            is_premise = not node.justifications
            if is_premise:
                premise_count += 1
            else:
                derived_count += 1
            if node.metadata.get("challenges"):
                challenged_count += 1
            if node.metadata.get("superseded_by"):
                superseded_count += 1

            if status_filter and node.truth_value != status_filter:
                continue
            if premises_only and node.justifications:
                continue

            nodes.append({
                "id": nid,
                "text": node.text,
                "truth_value": node.truth_value,
                "justification_count": len(node.justifications),
            })

        if offset:
            nodes = nodes[offset:]
        if limit is not None:
            nodes = nodes[:limit]

        return {
            "nodes": nodes,
            "in_count": in_count,
            "out_count": out_count,
            "total": in_count + out_count,
            "premise_count": premise_count,
            "derived_count": derived_count,
            "challenged_count": challenged_count,
            "superseded_count": superseded_count,
            "by_namespace": by_namespace,
        }


def get_stats(db_path: str = DEFAULT_DB, pg_conninfo=None, domain_id=None) -> dict:
    """Get network statistics via direct SQL queries (no full network load).

    Returns: {
        "total": int, "in_count": int, "out_count": int,
        "premise_count": int, "derived_count": int,
        "nogood_count": int,
        "blocked_count": int, "blocker_count": int,
    }
    """
    if pg_conninfo:
        return _pg_dispatch(pg_conninfo, domain_id, "get_stats")

    import sqlite3
    conn = sqlite3.connect(db_path)
    try:
        row = conn.execute(
            "SELECT"
            " COUNT(*) AS total,"
            " SUM(CASE WHEN truth_value = 'IN' THEN 1 ELSE 0 END) AS in_count,"
            " SUM(CASE WHEN truth_value != 'IN' THEN 1 ELSE 0 END) AS out_count"
            " FROM nodes"
        ).fetchone()
        total, in_count, out_count = row

        premise_count = conn.execute(
            "SELECT COUNT(*) FROM nodes"
            " WHERE id NOT IN (SELECT DISTINCT node_id FROM justifications)"
        ).fetchone()[0]
        derived_count = total - premise_count

        nogood_count = conn.execute("SELECT COUNT(*) FROM nogoods").fetchone()[0]

        blocker_ids = set()
        blocked_ids = set()
        rows = conn.execute(
            "SELECT j.node_id, j.outlist_json"
            " FROM justifications j"
            " JOIN nodes n ON j.node_id = n.id"
            " WHERE j.outlist_json != '[]' AND n.truth_value != 'IN'"
        ).fetchall()
        in_nodes = (
            set(
                r[0]
                for r in conn.execute(
                    "SELECT id FROM nodes WHERE truth_value = 'IN'"
                ).fetchall()
            )
            if rows
            else set()
        )
        for node_id, outlist_json in rows:
            outlist = json.loads(outlist_json)
            active_blockers = [o for o in outlist if o in in_nodes]
            if active_blockers:
                blocked_ids.add(node_id)
                blocker_ids.update(active_blockers)

        return {
            "total": total or 0,
            "in_count": in_count or 0,
            "out_count": out_count or 0,
            "premise_count": premise_count or 0,
            "derived_count": derived_count or 0,
            "nogood_count": nogood_count or 0,
            "blocked_count": len(blocked_ids),
            "blocker_count": len(blocker_ids),
        }
    finally:
        conn.close()


def show_node(node_id: str, visible_to: list[str] | None = None, db_path: str = DEFAULT_DB,
              pg_conninfo=None, domain_id=None) -> dict:
    """Get full details for a node.

    Returns: dict with id, text, truth_value, source, justifications, dependents
    Raises PermissionError if node's access_tags are not a subset of visible_to.
    """
    if pg_conninfo:
        return _pg_dispatch(pg_conninfo, domain_id, "show_node",
                            node_id=node_id, visible_to=visible_to)

    with _with_network(db_path) as net:
        if node_id not in net.nodes:
            raise KeyError(f"Node '{node_id}' not found")
        node = net.nodes[node_id]
        if visible_to is not None and not _is_visible(node, visible_to):
            raise PermissionError(
                f"Node '{node_id}' requires access tags not in {visible_to}"
            )
        result = {
            "id": node.id,
            "text": node.text,
            "truth_value": node.truth_value,
            "supporting_justification": node.supporting_justification,
            "source": node.source,
            "source_url": node.source_url,
            "source_hash": node.source_hash,
            "text_hash": node.text_hash,
            "justifications": [
                {"type": j.type, "antecedents": j.antecedents, "outlist": j.outlist,
                 "label": j.label, "content_hash": j.content_hash,
                 "link_hashes": dict(j.link_hashes),
                 "suspect": [s[0] for s in net._suspect_in(j)]}
                for j in node.justifications
            ],
            "dependents": sorted(node.dependents),
            "metadata": node.metadata,
            "created_at": node.created_at,
            "updated_at": node.updated_at,
            "reviewed_at": node.reviewed_at,
            "verified_at": node.verified_at,
            "retracted_at": node.retracted_at,
        }

        conn = sqlite3.connect(db_path)
        try:
            result["tags"] = [r[0] for r in conn.execute(
                "SELECT tag FROM node_tags WHERE node_id = ? ORDER BY tag",
                (node_id,),
            ).fetchall()]
            result["sources"] = [
                {
                    "source_type": row[0], "source_ref": row[1],
                    "source_url": row[2], "source_hash": row[3],
                    "pinned_sha": row[4], "pinned_lines": row[5],
                    "label": row[6], "added_at": row[7],
                }
                for row in conn.execute(
                    "SELECT source_type, source_ref, source_url, source_hash, "
                    "pinned_sha, pinned_lines, label, added_at "
                    "FROM node_sources WHERE node_id = ? ORDER BY rowid",
                    (node_id,),
                ).fetchall()
            ]
        finally:
            conn.close()

        return result


def add_tags(node_id: str, tags: list[str], db_path: str = DEFAULT_DB,
             pg_conninfo=None, domain_id=None) -> dict:
    """Add tags to a node. Returns {"node_id": str, "tags": list[str]}."""
    if pg_conninfo:
        raise NotImplementedError("add_tags is not supported with PostgreSQL yet")
    conn = sqlite3.connect(db_path)
    try:
        row = conn.execute("SELECT id FROM nodes WHERE id = ?", (node_id,)).fetchone()
        if not row:
            raise KeyError(f"Node '{node_id}' not found")
        for tag in tags:
            conn.execute(
                "INSERT OR IGNORE INTO node_tags (node_id, tag) VALUES (?, ?)",
                (node_id, tag),
            )
        conn.commit()
        all_tags = [r[0] for r in conn.execute(
            "SELECT tag FROM node_tags WHERE node_id = ? ORDER BY tag", (node_id,)
        ).fetchall()]
        return {"node_id": node_id, "tags": all_tags}
    finally:
        conn.close()


def remove_tags(node_id: str, tags: list[str], db_path: str = DEFAULT_DB,
                pg_conninfo=None, domain_id=None) -> dict:
    """Remove tags from a node. Returns {"node_id": str, "tags": list[str], "removed": list[str]}."""
    if pg_conninfo:
        raise NotImplementedError("remove_tags is not supported with PostgreSQL yet")
    conn = sqlite3.connect(db_path)
    try:
        row = conn.execute("SELECT id FROM nodes WHERE id = ?", (node_id,)).fetchone()
        if not row:
            raise KeyError(f"Node '{node_id}' not found")
        removed = []
        for tag in tags:
            affected = conn.execute(
                "DELETE FROM node_tags WHERE node_id = ? AND tag = ?",
                (node_id, tag),
            ).rowcount
            if affected:
                removed.append(tag)
        conn.commit()
        all_tags = [r[0] for r in conn.execute(
            "SELECT tag FROM node_tags WHERE node_id = ? ORDER BY tag", (node_id,)
        ).fetchall()]
        return {"node_id": node_id, "tags": all_tags, "removed": removed}
    finally:
        conn.close()


def get_tags(node_id: str, db_path: str = DEFAULT_DB,
             pg_conninfo=None, domain_id=None) -> dict:
    """Get all tags for a node. Returns {"node_id": str, "tags": list[str]}."""
    if pg_conninfo:
        raise NotImplementedError("get_tags is not supported with PostgreSQL yet")
    conn = sqlite3.connect(db_path)
    try:
        row = conn.execute("SELECT id FROM nodes WHERE id = ?", (node_id,)).fetchone()
        if not row:
            raise KeyError(f"Node '{node_id}' not found")
        all_tags = [r[0] for r in conn.execute(
            "SELECT tag FROM node_tags WHERE node_id = ? ORDER BY tag", (node_id,)
        ).fetchall()]
        return {"node_id": node_id, "tags": all_tags}
    finally:
        conn.close()


def add_source(node_id: str, source_ref: str, source_type: str = "",
               source_url: str = "", label: str = "",
               db_path: str = DEFAULT_DB,
               pg_conninfo=None, domain_id=None) -> dict:
    """Add a source to a node. Returns {"node_id": str, "source_id": int}."""
    if pg_conninfo:
        raise NotImplementedError("add_source is not supported with PostgreSQL yet")
    conn = sqlite3.connect(db_path)
    try:
        row = conn.execute("SELECT id FROM nodes WHERE id = ?", (node_id,)).fetchone()
        if not row:
            raise KeyError(f"Node '{node_id}' not found")
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        cursor = conn.execute(
            "INSERT INTO node_sources "
            "(node_id, source_type, source_ref, source_url, label, added_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (node_id, source_type, source_ref, source_url, label, now),
        )
        conn.commit()
        return {"node_id": node_id, "source_id": cursor.lastrowid}
    finally:
        conn.close()


def explain_node(node_id: str, visible_to: list[str] | None = None, db_path: str = DEFAULT_DB,
                 pg_conninfo=None, domain_id=None) -> dict:
    """Explain why a node is IN or OUT.

    Returns: {"steps": list[dict]}
    Raises PermissionError if node's access_tags are not a subset of visible_to.
    """
    if pg_conninfo:
        return _pg_dispatch(pg_conninfo, domain_id, "explain_node",
                            node_id=node_id, visible_to=visible_to)

    with _with_network(db_path) as net:
        if node_id not in net.nodes:
            raise KeyError(f"Node '{node_id}' not found")
        if visible_to is not None and not _is_visible(net.nodes[node_id], visible_to):
            raise PermissionError(
                f"Node '{node_id}' requires access tags not in {visible_to}"
            )
        steps = net.explain(node_id)
        return {"steps": steps}


def trace_assumptions(node_id: str, visible_to: list[str] | None = None, db_path: str = DEFAULT_DB,
                      pg_conninfo=None, domain_id=None) -> dict:
    """Trace backward to find all premises a node rests on.

    Returns: {"node_id": str, "premises": list[str]}
    Raises PermissionError if node's access_tags are not a subset of visible_to.
    Filters returned premises by visible_to.
    """
    if pg_conninfo:
        return _pg_dispatch(pg_conninfo, domain_id, "trace_assumptions",
                            node_id=node_id, visible_to=visible_to)

    with _with_network(db_path) as net:
        if node_id not in net.nodes:
            raise KeyError(f"Node '{node_id}' not found")
        if visible_to is not None and not _is_visible(net.nodes[node_id], visible_to):
            raise PermissionError(
                f"Node '{node_id}' requires access tags not in {visible_to}"
            )
        premises = net.trace_assumptions(node_id)
        if visible_to is not None:
            premises = [p for p in premises if p in net.nodes and _is_visible(net.nodes[p], visible_to)]
        return {"node_id": node_id, "premises": premises}


def trace_access_tags(node_id: str, visible_to: list[str] | None = None,
                      db_path: str = DEFAULT_DB,
                      pg_conninfo=None, domain_id=None) -> dict:
    """Trace backward through dependency chains and return union of all access_tags.

    Returns: {"node_id": str, "access_tags": list[str]}
    Raises PermissionError if node's access_tags are not a subset of visible_to.
    """
    if pg_conninfo:
        return _pg_dispatch(pg_conninfo, domain_id, "trace_access_tags",
                            node_id=node_id, visible_to=visible_to)
    with _with_network(db_path) as net:
        if node_id not in net.nodes:
            raise KeyError(f"Node '{node_id}' not found")
        if visible_to is not None and not _is_visible(net.nodes[node_id], visible_to):
            raise PermissionError(
                f"Node '{node_id}' requires access tags not in {visible_to}"
            )
        tags = net.trace_access_tags(node_id)
        return {"node_id": node_id, "access_tags": tags}


def find_culprits(node_ids: list[str], db_path: str = DEFAULT_DB,
                  pg_conninfo=None, domain_id=None) -> dict:
    """Find premises that could be retracted to resolve a contradiction.

    Returns: {"culprits": list[dict]}
    """
    if pg_conninfo:
        return _pg_dispatch(pg_conninfo, domain_id, "find_culprits",
                            node_ids=node_ids)
    with _with_network(db_path) as net:
        culprits = net.find_culprits(node_ids)
        return {"culprits": culprits}


def convert_to_premise(node_id: str, db_path: str = DEFAULT_DB,
                       pg_conninfo=None, domain_id=None) -> dict:
    """Strip justifications from a node, making it a premise (IN by default).

    Returns: {"node_id": str, "old_justifications": int, "truth_value": str, "changed": list[str]}
    """
    if pg_conninfo:
        return _pg_dispatch(pg_conninfo, domain_id, "convert_to_premise",
                            node_id=node_id)

    with _with_network(db_path, write=True) as net:
        return net.convert_to_premise(node_id)


def remove_justification(
    node_id: str, index: int, db_path: str = DEFAULT_DB,
    pg_conninfo=None, domain_id=None,
) -> dict:
    """Remove a single justification by index and propagate."""
    if pg_conninfo:
        return _pg_dispatch(pg_conninfo, domain_id, "remove_justification",
                            node_id=node_id, index=index)
    with _with_network(db_path, write=True) as net:
        return net.remove_justification(node_id, index)


def summarize(
    summary_id: str,
    text: str,
    over: list[str],
    source: str = "",
    db_path: str = DEFAULT_DB,
    pg_conninfo=None, domain_id=None,
) -> dict:
    """Create a summary node that abstracts over a group of nodes.

    Returns: {"summary_id": str, "over": list[str], "truth_value": str}
    """
    if pg_conninfo:
        return _pg_dispatch(pg_conninfo, domain_id, "summarize",
                            summary_id=summary_id, text=text,
                            over=over, source=source)
    with _with_network(db_path, write=True) as net:
        return net.summarize(summary_id, text, over, source=source)


def supersede(old_id: str, new_id: str, db_path: str = DEFAULT_DB,
              transitive: bool = False,
              pg_conninfo=None, domain_id=None) -> dict:
    """Mark old_id as superseded by new_id. Old goes OUT when new is IN.

    With transitive=True, also defeats all ancestors in the supersession
    chain so only the latest version is IN.

    Returns: {"old_id": str, "new_id": str, "changed": list[str]}
    """
    if pg_conninfo:
        return _pg_dispatch(pg_conninfo, domain_id, "supersede",
                            old_id=old_id, new_id=new_id)
    with _with_network(db_path, write=True) as net:
        return net.supersede(old_id, new_id, transitive=transitive)


def supersede_with_text(
    old_id: str,
    new_text: str,
    new_id: str | None = None,
    db_path: str = DEFAULT_DB,
    transitive: bool = False,
) -> dict:
    """Create a successor node with new text and supersede old_id.

    The old node goes OUT via the outlist mechanism (reversible).
    Auto-generates new_id as {old_id}-v{N} if not specified.

    Returns: {"old_id": str, "new_id": str, "changed": list[str]}
    """
    with _with_network(db_path, write=True) as net:
        if old_id not in net.nodes:
            raise KeyError(f"Node '{old_id}' not found")

        if not new_id:
            base = f"{old_id}-v2"
            new_id = base
            suffix = 3
            while new_id in net.nodes:
                new_id = f"{old_id}-v{suffix}"
                suffix += 1

        old_node = net.nodes[old_id]
        old_tags = old_node.metadata.get("access_tags")
        metadata = {"access_tags": old_tags} if old_tags else {}
        net.add_node(
            id=new_id,
            text=new_text,
            source=old_node.source,
            source_url=old_node.source_url,
            metadata=metadata,
        )
        result = net.supersede(old_id, new_id, transitive=transitive)
        return result


def set_metadata(
    node_id: str,
    key: str,
    value,
    db_path: str = DEFAULT_DB,
    pg_conninfo=None, domain_id=None,
) -> dict:
    """Set a single metadata key on a node."""
    if pg_conninfo:
        return _pg_dispatch(pg_conninfo, domain_id, "set_metadata",
                            node_id=node_id, key=key, value=value)
    with _with_network(db_path, write=True) as net:
        if node_id not in net.nodes:
            raise KeyError(f"Node '{node_id}' not found")
        node = net.nodes[node_id]
        meta = node.metadata or {}
        meta[key] = value
        node.metadata = meta
        node.updated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        return {"node_id": node_id, "key": key}


def mark_duplicate(
    source_id: str,
    canonical_id: str,
    db_path: str = DEFAULT_DB,
) -> dict:
    """Mark a node as a duplicate of a canonical version.

    Retracts the source node and stores the duplicate-of relationship.

    Args:
        source_id: The duplicate node to retract
        canonical_id: The canonical node to reference
        db_path: Path to database

    Returns: {"source_id": str, "canonical_id": str, "changed": list[str]}
    """
    if source_id == canonical_id:
        raise ValueError("A node cannot be marked as a duplicate of itself")

    with _with_network(db_path, write=True) as net:
        if source_id not in net.nodes:
            raise KeyError(f"Node '{source_id}' not found")
        if canonical_id not in net.nodes:
            raise KeyError(f"Canonical node '{canonical_id}' not found")

        node = net.nodes[source_id]
        meta = node.metadata or {}
        meta["duplicate_of"] = canonical_id
        reason = f"Duplicate of {canonical_id}"
        meta["retract_reason"] = reason
        node.metadata = meta

        changed = net.retract(source_id, reason=reason)

        return {
            "source_id": source_id,
            "canonical_id": canonical_id,
            "changed": changed,
        }


def mark_superseded(
    old_id: str,
    new_id: str,
    db_path: str = DEFAULT_DB,
) -> dict:
    """Mark a node as superseded by a newer/better version.

    Retracts the old node and stores the superseded-by relationship.

    Args:
        old_id: The obsolete node to retract
        new_id: The replacement node
        db_path: Path to database

    Returns: {"old_id": str, "new_id": str, "changed": list[str]}
    """
    if old_id == new_id:
        raise ValueError("A node cannot be marked as superseded by itself")

    with _with_network(db_path, write=True) as net:
        if old_id not in net.nodes:
            raise KeyError(f"Node '{old_id}' not found")
        if new_id not in net.nodes:
            raise KeyError(f"Replacement node '{new_id}' not found")

        node = net.nodes[old_id]
        meta = node.metadata or {}
        meta["superseded_by"] = new_id
        reason = f"Superseded by {new_id}"
        meta["retract_reason"] = reason
        node.metadata = meta

        changed = net.retract(old_id, reason=reason)

        return {
            "old_id": old_id,
            "new_id": new_id,
            "changed": changed,
        }


def defeat_justification(
    node_id: str,
    justification_index: int,
    reason: str,
    defeater_type: str = "invalid-inference",
    defeater_id: str | None = None,
    defeat_reason_type: str = "",
    db_path: str = DEFAULT_DB,
) -> dict:
    """Defeat a justification by adding a defeater belief to its outlist.

    Creates a defeater belief (premise node) and adds it to the specified
    justification's outlist, causing the belief to go OUT via graph-native
    TMS semantics rather than metadata strings.

    Args:
        node_id: The belief whose justification should be defeated
        justification_index: Index of the justification to defeat (0-based)
        reason: Explanation of why the justification is invalid
        defeater_type: Type of defeater (invalid-inference, over-generalizes, etc.)
        defeater_id: Custom defeater ID (default: {type}-{node_id}-j{index})
        defeat_reason_type: Logical failure mode classification
        db_path: Path to database

    Returns: {
        "node_id": str,
        "justification_index": int,
        "defeater_id": str,
        "defeater_type": str,
        "defeat_reason_type": str,
        "changed": list[str]
    }
    """
    with _with_network(db_path, write=True) as net:
        if node_id not in net.nodes:
            raise KeyError(f"Node '{node_id}' not found")

        node = net.nodes[node_id]
        if not node.justifications:
            raise ValueError(f"Node '{node_id}' has no justifications to defeat")

        if justification_index < 0 or justification_index >= len(node.justifications):
            raise IndexError(
                f"Justification index {justification_index} out of range "
                f"(node has {len(node.justifications)} justifications)"
            )

        justification = node.justifications[justification_index]

        if not defeater_id:
            defeater_id = f"{defeater_type}-{node_id}-j{justification_index}"

        defeater_text = f"{reason} (defeats {node_id} justification {justification_index})"

        before = {nid: n.truth_value for nid, n in net.nodes.items()}

        meta = {
            "defeater_type": defeater_type,
            "defeats_node": node_id,
            "defeats_justification": justification_index,
        }
        if defeat_reason_type:
            meta["defeat_reason_type"] = defeat_reason_type

        defeater = net.add_node(
            id=defeater_id,
            text=defeater_text,
            metadata=meta,
        )

        if defeater_id not in justification.outlist:
            justification.outlist.append(defeater_id)
        net._stamp_links(justification)
        defeater.dependents.add(node_id)
        node.updated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

        changed = net.recompute_all()

        actually_changed = [
            nid for nid in changed
            if before.get(nid) != net.nodes[nid].truth_value
        ]

        return {
            "node_id": node_id,
            "justification_index": justification_index,
            "defeater_id": defeater_id,
            "defeater_type": defeater_type,
            "defeat_reason_type": defeat_reason_type,
            "changed": actually_changed,
        }


def defeat_with_scope(
    node_id: str,
    justification_index: int,
    scope_findings: list[dict],
    missing_property: str,
    defeater_type: str = "invalid-inference",
    defeater_id: str | None = None,
    defeat_reason_type: str = "",
    db_path: str = DEFAULT_DB,
) -> dict:
    """Defeat a justification with a derived defeater backed by scope beliefs.

    Instead of a bare premise defeater, creates scope beliefs (premises
    describing what each antecedent establishes) and a derived defeater
    whose SL justification cites them. Challenging any scope belief
    causes the defeater to go OUT, restoring the original belief.

    Args:
        node_id: The belief whose justification should be defeated
        justification_index: Index of the justification to defeat (0-based)
        scope_findings: List of dicts with keys: antecedent, establishes,
            does_not_establish
        missing_property: The property the derived belief claims but no
            antecedent establishes
        defeater_type: Type of defeater
        defeater_id: Custom defeater ID
        defeat_reason_type: Logical failure mode classification
        db_path: Path to database

    Returns: {
        "node_id": str,
        "justification_index": int,
        "defeater_id": str,
        "defeater_type": str,
        "defeat_reason_type": str,
        "scope_belief_ids": list[str],
        "changed": list[str]
    }
    """
    with _with_network(db_path, write=True) as net:
        if node_id not in net.nodes:
            raise KeyError(f"Node '{node_id}' not found")

        node = net.nodes[node_id]
        if not node.justifications:
            raise ValueError(f"Node '{node_id}' has no justifications to defeat")

        if justification_index < 0 or justification_index >= len(node.justifications):
            raise IndexError(
                f"Justification index {justification_index} out of range "
                f"(node has {len(node.justifications)} justifications)"
            )

        justification = node.justifications[justification_index]

        if not defeater_id:
            defeater_id = f"{defeater_type}-{node_id}-j{justification_index}"

        if not scope_findings:
            raise ValueError("scope_findings must not be empty")

        before = {nid: n.truth_value for nid, n in net.nodes.items()}

        scope_belief_ids = []
        for sf in scope_findings:
            ant_id = sf["antecedent"]
            establishes = sf.get("establishes", "")
            does_not = sf.get("does_not_establish", "")
            scope_id = f"scope-{ant_id}-for-{node_id}-j{justification_index}"
            suffix = 1
            while scope_id in net.nodes:
                scope_id = f"scope-{ant_id}-for-{node_id}-j{justification_index}-{suffix}"
                suffix += 1
            scope_text = (
                f"{ant_id} establishes {establishes}"
                + (f", and does not establish {does_not}" if does_not else "")
            )
            net.add_node(
                id=scope_id,
                text=scope_text,
                metadata={
                    "scope_of": ant_id,
                    "for_defeater": defeater_id,
                },
            )
            scope_belief_ids.append(scope_id)

        defeater_text = (
            f"{node_id} claims {missing_property}, but no antecedent establishes it "
            f"(defeats {node_id} justification {justification_index})"
        )
        defeater_meta = {
            "defeater_type": defeater_type,
            "defeats_node": node_id,
            "defeats_justification": justification_index,
        }
        if defeat_reason_type:
            defeater_meta["defeat_reason_type"] = defeat_reason_type

        defeater = net.add_node(
            id=defeater_id,
            text=defeater_text,
            justifications=[
                Justification(
                    type="SL",
                    antecedents=scope_belief_ids,
                    label=f"scope-defeat of {node_id} j{justification_index}",
                ),
            ],
            metadata=defeater_meta,
        )

        if defeater_id not in justification.outlist:
            justification.outlist.append(defeater_id)
        net._stamp_links(justification)
        defeater.dependents.add(node_id)
        node.updated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

        changed = net.recompute_all()

        actually_changed = [
            nid for nid in changed
            if before.get(nid) != net.nodes[nid].truth_value
        ]

        return {
            "node_id": node_id,
            "justification_index": justification_index,
            "defeater_id": defeater_id,
            "defeater_type": defeater_type,
            "defeat_reason_type": defeat_reason_type,
            "scope_belief_ids": scope_belief_ids,
            "changed": actually_changed,
        }


def migrate_retract_to_defeaters(
    node_ids: list[str] | None = None,
    dry_run: bool = True,
    db_path: str = DEFAULT_DB,
) -> dict:
    """Convert string-based retract_reason entries to graph-native defeaters.

    Finds OUT nodes with retract_reason metadata whose justifications would
    be satisfied if not for the _retracted flag. For each, creates a defeater
    node on the first satisfied justification and clears the retract metadata.

    Returns: {"migrated": [...], "skipped": [...], "errors": [...]}
    """
    with _with_network(db_path, write=not dry_run) as net:
        candidates = node_ids or list(net.nodes.keys())
        migrated = []
        skipped = []
        errors = []

        for nid in candidates:
            if nid not in net.nodes:
                errors.append({"id": nid, "reason": "not found"})
                continue

            node = net.nodes[nid]
            if node.truth_value != "OUT":
                continue
            retract_reason = (node.metadata or {}).get("retract_reason")
            if not retract_reason:
                continue
            if not node.justifications:
                skipped.append({"id": nid, "reason": "premise (no justifications)"})
                continue

            # Find first justification that would be satisfied
            satisfied_idx = None
            for i, j in enumerate(node.justifications):
                inlist_ok = all(
                    a in net.nodes and net.nodes[a].truth_value == "IN"
                    for a in j.antecedents
                )
                outlist_ok = all(
                    o not in net.nodes or net.nodes[o].truth_value == "OUT"
                    for o in j.outlist
                )
                if inlist_ok and outlist_ok:
                    satisfied_idx = i
                    break

            if satisfied_idx is None:
                skipped.append({"id": nid, "reason": "no satisfied justification"})
                continue

            if dry_run:
                migrated.append({
                    "id": nid,
                    "retract_reason": retract_reason,
                    "justification_index": satisfied_idx,
                })
                continue

            # Apply: inline defeat logic (can't call defeat_justification
            # because it opens its own _with_network context)
            defeater_id = f"migrated-retraction-{nid}-j{satisfied_idx}"
            defeater_text = (
                f"{retract_reason} (defeats {nid} justification {satisfied_idx})"
            )

            defeater = net.add_node(
                id=defeater_id,
                text=defeater_text,
                metadata={
                    "defeater_type": "migrated-retraction",
                    "defeats_node": nid,
                    "defeats_justification": satisfied_idx,
                },
            )

            justification = node.justifications[satisfied_idx]
            if defeater_id not in justification.outlist:
                justification.outlist.append(defeater_id)
            net._stamp_links(justification)
            defeater.dependents.add(nid)
            node.updated_at = datetime.now(timezone.utc).isoformat(
                timespec="seconds"
            )

            # Clear the string-based retract metadata
            node.metadata.pop("retract_reason", None)
            net._clear_retraction(node)

            migrated.append({
                "id": nid,
                "defeater_id": defeater_id,
                "retract_reason": retract_reason,
                "justification_index": satisfied_idx,
            })

        if not dry_run and migrated:
            net.recompute_all()

        return {"migrated": migrated, "skipped": skipped, "errors": errors}


@refuses_model_calls()
def classify_defeat_reason_types(
    defeater_type_filter: str | None = None,
    model: str = "claude",
    timeout: int = 300,
    dry_run: bool = True,
    db_path: str = DEFAULT_DB,
) -> dict:
    """Classify unclassified defeaters by logical failure mode via LLM.

    Finds defeater nodes (those with defeats_node metadata) that have no
    defeat_reason_type, sends each to an LLM for classification, and
    writes the result to metadata.

    Args:
        defeater_type_filter: Only classify defeaters with this defeater_type
        model: LLM model for classification
        timeout: LLM timeout in seconds
        dry_run: If True, classify but don't write to db
        db_path: Path to database

    Returns: {"classified": [...], "skipped": [...], "errors": [...]}
    """
    from .review import classify_defeat_reason

    network = export_network(db_path=db_path)
    nodes = network.get("nodes", {})

    candidates = []
    skipped = []
    for nid, node in nodes.items():
        meta = node.get("metadata") or {}
        if not meta.get("defeats_node"):
            continue
        if meta.get("defeat_reason_type"):
            skipped.append({"id": nid, "reason": "already classified"})
            continue
        if defeater_type_filter and meta.get("defeater_type") != defeater_type_filter:
            skipped.append({"id": nid, "reason": f"defeater_type '{meta.get('defeater_type')}' != '{defeater_type_filter}'"})
            continue
        candidates.append(nid)

    classified = []
    errors = []

    for nid in candidates:
        node = nodes[nid]
        meta = node.get("metadata") or {}
        defeated_id = meta.get("defeats_node", "")
        defeated = nodes.get(defeated_id, {})

        reason_type = classify_defeat_reason(
            node.get("text", ""),
            defeated.get("text", ""),
            model, timeout,
        )

        if not reason_type:
            errors.append({"id": nid, "reason": "classification returned empty"})
            continue

        classified.append({"id": nid, "defeat_reason_type": reason_type})

        if not dry_run:
            set_metadata(nid, "defeat_reason_type", reason_type, db_path=db_path)

    return {"classified": classified, "skipped": skipped, "errors": errors}


def challenge(
    target_id: str,
    reason: str,
    challenge_id: str | None = None,
    db_path: str = DEFAULT_DB,
    pg_conninfo=None, domain_id=None,
) -> dict:
    """Challenge a node — creates a challenge node and the target goes OUT.

    Returns: {"challenge_id": str, "target_id": str, "changed": list[str]}
    """
    if pg_conninfo:
        return _pg_dispatch(pg_conninfo, domain_id, "challenge",
                            target_id=target_id, reason=reason,
                            challenge_id=challenge_id)
    with _with_network(db_path, write=True) as net:
        return net.challenge(target_id, reason, challenge_id=challenge_id)


def defend(
    target_id: str,
    challenge_id: str,
    reason: str,
    defense_id: str | None = None,
    db_path: str = DEFAULT_DB,
    pg_conninfo=None, domain_id=None,
) -> dict:
    """Defend a node against a challenge — neutralises the challenge, target restored.

    Returns: {"defense_id": str, "challenge_id": str, "target_id": str, "changed": list[str]}
    """
    if pg_conninfo:
        return _pg_dispatch(pg_conninfo, domain_id, "defend",
                            target_id=target_id, challenge_id=challenge_id,
                            reason=reason, defense_id=defense_id)
    with _with_network(db_path, write=True) as net:
        return net.defend(target_id, challenge_id, reason, defense_id=defense_id)


def add_nogood(node_ids: list[str], db_path: str = DEFAULT_DB,
               pg_conninfo=None, domain_id=None) -> dict:
    """Record a contradiction and use backtracking to resolve.

    Returns: {"nogood_id": str, "nodes": list[str], "changed": list[str], "backtracked_to": str | None}
    """
    if pg_conninfo:
        return _pg_dispatch(pg_conninfo, domain_id, "add_nogood",
                            node_ids=node_ids)

    with _with_network(db_path, write=True) as net:
        # Find culprits before retraction for reporting
        all_in = all(
            nid in net.nodes and net.nodes[nid].truth_value == "IN"
            for nid in node_ids
        )
        culprits = net.find_culprits(node_ids) if all_in else []
        backtracked_to = culprits[0]["premise"] if culprits else None

        changed = net.add_nogood(node_ids)
        ng = net.nogoods[-1]
        return _add_unsettled(net, {
            "nogood_id": ng.id,
            "nodes": ng.nodes,
            "changed": changed,
            "backtracked_to": backtracked_to,
        })


def get_belief_set(db_path: str = DEFAULT_DB,
                   pg_conninfo=None, domain_id=None) -> list[str]:
    """Return all node IDs currently IN."""
    if pg_conninfo:
        return _pg_dispatch(pg_conninfo, domain_id, "get_belief_set")
    with _with_network(db_path) as net:
        return net.get_belief_set()


def get_log(last: int | None = None, db_path: str = DEFAULT_DB,
            pg_conninfo=None, domain_id=None) -> dict:
    """Get propagation history.

    Returns: {"entries": list[dict]}
    """
    if pg_conninfo:
        return _pg_dispatch(pg_conninfo, domain_id, "get_log",
                            last=last)

    with _with_network(db_path) as net:
        entries = net.log
        if last:
            entries = entries[-last:]
        return {"entries": entries}


def export_network(visible_to: list[str] | None = None, db_path: str = DEFAULT_DB,
                   pg_conninfo=None, domain_id=None) -> dict:
    """Export the entire network as a dict.

    Returns: {"meta": dict, "nodes": dict, "nogoods": list, "repos": dict}
    """
    if pg_conninfo:
        return _pg_dispatch(pg_conninfo, domain_id, "export_network",
                            visible_to=visible_to)

    with _with_network(db_path) as net:
        # Load tags and sources from tables for export
        conn = sqlite3.connect(db_path)
        try:
            all_tags: dict[str, list[str]] = {}
            for nid, tag in conn.execute("SELECT node_id, tag FROM node_tags ORDER BY node_id, tag"):
                all_tags.setdefault(nid, []).append(tag)
            all_sources: dict[str, list[dict]] = {}
            for row in conn.execute(
                "SELECT node_id, source_type, source_ref, source_url, source_hash, "
                "pinned_sha, pinned_lines, label, added_at FROM node_sources ORDER BY node_id, rowid"
            ):
                all_sources.setdefault(row[0], []).append({
                    "source_type": row[1], "source_ref": row[2], "source_url": row[3],
                    "source_hash": row[4], "pinned_sha": row[5], "pinned_lines": row[6],
                    "label": row[7], "added_at": row[8],
                })
        finally:
            conn.close()

        nodes = {
            nid: {
                "text": n.text,
                "truth_value": n.truth_value,
                "supporting_justification": n.supporting_justification,
                "justifications": [
                    {"type": j.type, "antecedents": j.antecedents, "outlist": j.outlist,
                     "label": j.label, "content_hash": j.content_hash,
                     "link_hashes": dict(j.link_hashes)}
                    for j in n.justifications
                ],
                "source": n.source,
                "source_url": n.source_url,
                "source_hash": n.source_hash,
                "text_hash": n.text_hash,
                "date": n.date,
                "metadata": {k: v for k, v in n.metadata.items() if not k.startswith("_")},
                "tags": all_tags.get(nid, []),
                "sources": all_sources.get(nid, []),
                "created_at": n.created_at,
                "updated_at": n.updated_at,
                "reviewed_at": n.reviewed_at,
                "verified_at": n.verified_at,
                "retracted_at": n.retracted_at,
                "retracted": bool(n.metadata.get("_retracted")),
            }
            for nid, n in sorted(net.nodes.items())
            if visible_to is None or _is_visible(n, visible_to)
        }
        meta = build_meta(
            project_name=net.meta.get("project_name", ""),
            node_count=len(nodes),
            created_at=net.meta.get("created_at", ""),
        )
        # The model_calls level travels with an export; it is read from the
        # table, which holds it even when the cached network is older.
        from .model_calls import STORE_KEY, read_store_key
        level = read_store_key(db_path)
        if level is not None:
            meta[STORE_KEY] = level
        return {
            "meta": meta,
            "nodes": nodes,
            "nogoods": [
                {"id": ng.id, "nodes": ng.nodes, "discovered": ng.discovered, "resolution": ng.resolution}
                for ng in net.nogoods
                if visible_to is None or all(n in net.nodes and _is_visible(net.nodes[n], visible_to) for n in ng.nodes)
            ],
            "repos": dict(net.repos),
        }


def import_beliefs(
    beliefs_file: str,
    nogoods_file: str | None = None,
    db_path: str = DEFAULT_DB,
    pg_conninfo=None, domain_id=None,
) -> dict:
    """Import a beliefs.md registry into the RMS network.

    Returns: {"claims_imported": int, "claims_skipped": int, "claims_retracted": int, "nogoods_imported": int}
    """
    beliefs_path = Path(beliefs_file)
    if not beliefs_path.exists():
        raise FileNotFoundError(f"File not found: {beliefs_file}")

    beliefs_text = beliefs_path.read_text()

    nogoods_text = None
    if nogoods_file:
        nogoods_path = Path(nogoods_file)
        if not nogoods_path.exists():
            raise FileNotFoundError(f"Nogoods file not found: {nogoods_file}")
        nogoods_text = nogoods_path.read_text()
    else:
        auto_nogoods = beliefs_path.parent / "nogoods.md"
        if auto_nogoods.exists():
            nogoods_text = auto_nogoods.read_text()

    if pg_conninfo:
        return _pg_dispatch(pg_conninfo, domain_id, "import_beliefs",
                            beliefs_text=beliefs_text, nogoods_text=nogoods_text)

    from .import_beliefs import import_into_network
    with _with_network(db_path, write=True) as net:
        return import_into_network(net, beliefs_text, nogoods_text)


def import_agent(
    agent_name: str,
    beliefs_file: str,
    nogoods_file: str | None = None,
    only_in: bool = False,
    db_path: str = DEFAULT_DB,
    pg_conninfo=None, domain_id=None,
) -> dict:
    """Import another agent's beliefs into the local RMS with namespacing.

    Accepts beliefs.md (markdown) or network.json (JSON export) files.
    JSON files preserve full justification structure including outlists.

    Each belief is prefixed with 'agent_name:' and depends on a premise
    node 'agent_name:active'. Retracting that premise cascades OUT all
    beliefs from that agent.

    Returns: {"agent": str, "claims_imported": int, "claims_skipped": int, ...}
    """
    beliefs_path = Path(beliefs_file)
    if not beliefs_path.exists():
        raise FileNotFoundError(f"File not found: {beliefs_file}")

    if pg_conninfo:
        from .import_agent import (
            _normalize_json, _normalize_markdown,
            _normalize_nogoods_json, _normalize_nogoods_markdown,
        )
        if beliefs_path.suffix == ".json":
            import json as json_mod
            data = json_mod.loads(beliefs_path.read_text())
            _carry_level(data, pg_conninfo=pg_conninfo, domain_id=domain_id)
            claims = _normalize_json(data, only_in)
            nogoods = _normalize_nogoods_json(data)
        else:
            beliefs_text = beliefs_path.read_text()
            nogoods_text = None
            if nogoods_file:
                nogoods_path = Path(nogoods_file)
                if not nogoods_path.exists():
                    raise FileNotFoundError(f"Nogoods file not found: {nogoods_file}")
                nogoods_text = nogoods_path.read_text()
            else:
                auto_nogoods = beliefs_path.parent / "nogoods.md"
                if auto_nogoods.exists():
                    nogoods_text = auto_nogoods.read_text()
            claims = _normalize_markdown(beliefs_text, only_in)
            nogoods = _normalize_nogoods_markdown(nogoods_text)
        return _pg_dispatch(pg_conninfo, domain_id, "import_agent",
                            agent_name=agent_name, claims=claims,
                            nogoods=nogoods, source_path=str(beliefs_path))

    if beliefs_path.suffix == ".json":
        from .import_agent import import_agent_json as _import_agent_json
        import json as json_mod

        data = json_mod.loads(beliefs_path.read_text())
        in_main_file = _carry_level(data, db_path)

        with _with_network(db_path, write=True) as net:
            result = _import_agent_json(
                net,
                agent_name=agent_name,
                data=data,
                only_in=only_in,
                source_path=str(beliefs_path),
            )
        if in_main_file is not None:
            result["model_calls_in_main_file"] = in_main_file
        return result

    from .import_agent import import_agent as _import_agent

    beliefs_text = beliefs_path.read_text()

    nogoods_text = None
    if nogoods_file:
        nogoods_path = Path(nogoods_file)
        if not nogoods_path.exists():
            raise FileNotFoundError(f"Nogoods file not found: {nogoods_file}")
        nogoods_text = nogoods_path.read_text()
    else:
        auto_nogoods = beliefs_path.parent / "nogoods.md"
        if auto_nogoods.exists():
            nogoods_text = auto_nogoods.read_text()

    with _with_network(db_path, write=True) as net:
        return _import_agent(
            net,
            agent_name=agent_name,
            beliefs_text=beliefs_text,
            nogoods_text=nogoods_text,
            only_in=only_in,
            source_path=str(beliefs_path),
        )


def sync_agent(
    agent_name: str,
    beliefs_file: str,
    nogoods_file: str | None = None,
    only_in: bool = False,
    db_path: str = DEFAULT_DB,
    pg_conninfo=None, domain_id=None,
) -> dict:
    """Sync another agent's beliefs into the local RMS (remote wins).

    Accepts beliefs.md (markdown) or network.json (JSON export) files.
    Updates existing beliefs, adds new ones, retracts removed ones.

    Returns: {"agent": str, "beliefs_added": int, "beliefs_updated": int, ...}
    """
    beliefs_path = Path(beliefs_file)
    if not beliefs_path.exists():
        raise FileNotFoundError(f"File not found: {beliefs_file}")

    if pg_conninfo:
        from .import_agent import (
            _normalize_json, _normalize_markdown,
            _normalize_nogoods_json, _normalize_nogoods_markdown,
        )
        if beliefs_path.suffix == ".json":
            import json as json_mod
            data = json_mod.loads(beliefs_path.read_text())
            _carry_level(data, pg_conninfo=pg_conninfo, domain_id=domain_id)
            claims = _normalize_json(data, only_in)
            nogoods = _normalize_nogoods_json(data)
        else:
            beliefs_text = beliefs_path.read_text()
            nogoods_text = None
            if nogoods_file:
                nogoods_path = Path(nogoods_file)
                if not nogoods_path.exists():
                    raise FileNotFoundError(f"Nogoods file not found: {nogoods_file}")
                nogoods_text = nogoods_path.read_text()
            else:
                auto_nogoods = beliefs_path.parent / "nogoods.md"
                if auto_nogoods.exists():
                    nogoods_text = auto_nogoods.read_text()
            claims = _normalize_markdown(beliefs_text, only_in)
            nogoods = _normalize_nogoods_markdown(nogoods_text)
        return _pg_dispatch(pg_conninfo, domain_id, "sync_agent",
                            agent_name=agent_name, claims=claims,
                            nogoods=nogoods, source_path=str(beliefs_path))

    if beliefs_path.suffix == ".json":
        from .import_agent import sync_agent_json as _sync_agent_json
        import json as json_mod

        data = json_mod.loads(beliefs_path.read_text())
        in_main_file = _carry_level(data, db_path)

        with _with_network(db_path, write=True) as net:
            result = _sync_agent_json(
                net,
                agent_name=agent_name,
                data=data,
                only_in=only_in,
                source_path=str(beliefs_path),
            )
        if in_main_file is not None:
            result["model_calls_in_main_file"] = in_main_file
        return result

    from .import_agent import sync_agent as _sync_agent

    beliefs_text = beliefs_path.read_text()

    nogoods_text = None
    if nogoods_file:
        nogoods_path = Path(nogoods_file)
        if not nogoods_path.exists():
            raise FileNotFoundError(f"Nogoods file not found: {nogoods_file}")
        nogoods_text = nogoods_path.read_text()
    else:
        auto_nogoods = beliefs_path.parent / "nogoods.md"
        if auto_nogoods.exists():
            nogoods_text = auto_nogoods.read_text()

    with _with_network(db_path, write=True) as net:
        return _sync_agent(
            net,
            agent_name=agent_name,
            beliefs_text=beliefs_text,
            nogoods_text=nogoods_text,
            only_in=only_in,
            source_path=str(beliefs_path),
        )


def _exported_retraction(ndata: dict) -> bool:
    """Whether an exported node records a retraction.

    Export records the retraction mark as "retracted" with the retraction
    time. An export written before 2026-04-18 kept the mark inside the
    metadata ("_retracted"); one written after that and before the mark was
    exported has the time alone. Both are read instead. A premise exported
    OUT can only be retracted. A derived node exported OUT without a
    retraction is OUT by its justifications. Import and merge read a
    retraction from an export by this rule alone."""
    if ndata.get("truth_value") != "OUT":
        return False
    if "retracted" in ndata:
        recorded = bool(ndata["retracted"])
    else:
        recorded = bool(ndata.get("metadata", {}).get("_retracted")
                        or ndata.get("retracted_at"))
    return recorded or not ndata.get("justifications")


def _metadata_to_add(ndata: dict) -> dict:
    """The metadata an exported node is added with. The retraction mark
    inside it (an export written before 2026-04-18) is kept only where the
    export records the node as retracted (_exported_retraction); a version
    before April could keep the mark on a node it held IN, which is read as
    not retracted, as storage.load reads such a stored node."""
    metadata = dict(ndata.get("metadata", {}))
    if not _exported_retraction(ndata):
        metadata.pop("_retracted", None)
    return metadata


def _restore_retraction(net, nid: str, ndata: dict) -> None:
    """Retract a node the export records as retracted (_exported_retraction)
    again, also where its justifications gave OUT when it was added (a node
    on a cycle is added before what it rests on), or it would come IN once
    they are added. Any other node is not retracted: a derived node
    exported OUT without a retraction takes the value its justifications
    give, and the exported labelling is restored after all nodes are
    added. The retraction keeps the token the export holds for it
    (metadata ``retract_token``, see Network.retract), so that the review
    of a break by check-sources can still restore the node.

    The retraction mark and the retraction time are kept together: a
    retracted node takes the exported time, or keeps the time of this
    retraction where the export has none (an earlier version wrote the
    mark alone); a node not retracted has no time."""
    node = net.nodes[nid]
    if not node.metadata.get("_retracted") and _exported_retraction(ndata):
        net.retract(nid, token=(ndata.get("metadata") or {}).get("retract_token", ""))
    if node.metadata.get("_retracted"):
        node.retracted_at = ndata.get("retracted_at") or node.retracted_at
    else:
        node.retracted_at = ""


def _restore_exported_labelling(net, nodes_data: dict) -> None:
    """Restore the exported labelling of the nodes an import added
    (nodes_data) once every node is imported; the PostgreSQL import uses it
    too.

    A node on a cycle is added before what it rests on, so the value it
    takes then can differ from the exported one, which may be one of
    several labellings a cycle through an outlist admits. Restore the
    exported values of those derived nodes that are not retracted and label
    the network again: a labelling that is consistent and founded is kept,
    so such an export comes back as it was; a cycle an earlier version let
    hold itself IN is labelled from the definition."""
    restored = False
    for nid, ndata in nodes_data.items():
        node = net.nodes.get(nid)
        value = ndata.get("truth_value")
        if (node is not None and node.justifications and value in ("IN", "OUT")
                and node.truth_value != value and not node.metadata.get("_retracted")):
            node.truth_value = value
            restored = True
    if restored:
        net.recompute_all()


def import_json(json_file: str, db_path: str = DEFAULT_DB,
                pg_conninfo=None, domain_id=None) -> dict:
    """Import a network from a JSON file (produced by export).

    Reconstructs the full network: nodes with justifications, truth values,
    metadata, and nogoods. This is a lossless round-trip with export. A node
    the store already holds is skipped and keeps its value and retraction.
    A model_calls level in the file raises the store's to the stricter of
    the two, before any node is written.

    Returns: {"nodes_imported": int, "nogoods_imported": int}, plus
    "model_calls_in_main_file" when the file carries a level (see
    refuse_model_calls).
    """
    import json as json_mod

    json_path = Path(json_file)
    if not json_path.exists():
        raise FileNotFoundError(f"File not found: {json_file}")

    data = json_mod.loads(json_path.read_text())

    if pg_conninfo:
        return _pg_dispatch(pg_conninfo, domain_id, "import_json", data=data)

    in_main_file = _carry_level(data, db_path)

    with _with_network(db_path, write=True) as net:
        imported_meta = data.get("meta")
        if imported_meta and isinstance(imported_meta, dict):
            for key in ("schema_version", "project_name", "created_at"):
                if key in imported_meta:
                    net.meta[key] = imported_meta[key]

        # Topological sort: add nodes whose antecedents are already in the network first
        remaining = dict(data.get("nodes", {}))
        added = set(net.nodes.keys())
        # The nodes the store already holds: skipped, and the export's value
        # and retraction are not restored on them.
        pre_existing = set(added)
        nodes_imported = 0
        skipped = 0

        max_passes = len(remaining) + 1
        for _ in range(max_passes):
            if not remaining:
                break
            next_remaining = {}
            for nid, ndata in remaining.items():
                if nid in added:
                    skipped += 1
                    continue
                # Check if all antecedents and outlist deps are available
                all_deps = set()
                for j in ndata.get("justifications", []):
                    all_deps.update(j.get("antecedents", []))
                    all_deps.update(j.get("outlist", []))
                deps_in_data = {d for d in all_deps if d in data.get("nodes", {})}
                if all(d in added for d in deps_in_data):
                    # Ready to add
                    justifications = None
                    jlist = ndata.get("justifications", [])
                    if jlist:
                        justifications = [
                            Justification(
                                type=j["type"],
                                antecedents=j.get("antecedents", []),
                                outlist=j.get("outlist", []),
                                label=j.get("label", ""),
                                content_hash=j.get("content_hash", ""),
                                link_hashes=dict(j.get("link_hashes") or {}),
                            )
                            for j in jlist
                        ]
                    node = net.add_node(
                        id=nid,
                        text=ndata.get("text", ""),
                        justifications=justifications,
                        source=ndata.get("source", ""),
                        source_url=ndata.get("source_url", ""),
                        source_hash=ndata.get("source_hash", ""),
                        date=ndata.get("date", ""),
                        metadata=_metadata_to_add(ndata),
                        created_at=ndata.get("created_at", ""),
                        updated_at=ndata.get("updated_at", ""),
                    )
                    # Restore a retraction the export records, with its time
                    _restore_retraction(net, nid, ndata)
                    # Restore exact timestamps AFTER retract/assert to avoid overwrite
                    node.reviewed_at = ndata.get("reviewed_at", "")
                    node.verified_at = ndata.get("verified_at", "")
                    node.updated_at = ndata.get("updated_at", "")
                    added.add(nid)
                    nodes_imported += 1
                else:
                    next_remaining[nid] = ndata
            if len(next_remaining) == len(remaining):
                # No progress — add remaining anyway
                for nid, ndata in next_remaining.items():
                    if nid in added:
                        continue
                    justifications = None
                    jlist = ndata.get("justifications", [])
                    if jlist:
                        justifications = [
                            Justification(
                                type=j["type"],
                                antecedents=j.get("antecedents", []),
                                outlist=j.get("outlist", []),
                                label=j.get("label", ""),
                                content_hash=j.get("content_hash", ""),
                                link_hashes=dict(j.get("link_hashes") or {}),
                            )
                            for j in jlist
                        ]
                    node = net.add_node(
                        id=nid,
                        text=ndata.get("text", ""),
                        justifications=justifications,
                        source=ndata.get("source", ""),
                        source_url=ndata.get("source_url", ""),
                        source_hash=ndata.get("source_hash", ""),
                        date=ndata.get("date", ""),
                        metadata=_metadata_to_add(ndata),
                        created_at=ndata.get("created_at", ""),
                        updated_at=ndata.get("updated_at", ""),
                    )
                    _restore_retraction(net, nid, ndata)
                    node.reviewed_at = ndata.get("reviewed_at", "")
                    node.verified_at = ndata.get("verified_at", "")
                    node.updated_at = ndata.get("updated_at", "")
                    added.add(nid)
                    nodes_imported += 1
                break
            remaining = next_remaining

        # A node the store held keeps its value, as it would if the export
        # did not hold it.
        _restore_exported_labelling(net, {
            nid: d for nid, d in data.get("nodes", {}).items() if nid not in pre_existing})

        # Fingerprints absent from the JSON (older exports, forward
        # references) are taken now, when every imported node exists.
        net.stamp_links(
            nid for nid in data.get("nodes", {}) if nid not in pre_existing
        )

        # Import nogoods

        from . import Nogood
        nogoods_imported = 0
        existing_nogood_ids = {ng.id for ng in net.nogoods}
        for ng_data in data.get("nogoods", []):
            if ng_data["id"] in existing_nogood_ids:
                continue
            nogood = Nogood(
                id=ng_data["id"],
                nodes=ng_data.get("nodes", []),
                discovered=ng_data.get("discovered", ""),
                resolution=ng_data.get("resolution", ""),
            )
            net.nogoods.append(nogood)
            existing_nogood_ids.add(nogood.id)
            nogoods_imported += 1

        # Import repos
        for name, path in data.get("repos", {}).items():
            net.repos[name] = path

    # After save: restore tags and sources from the JSON data
    conn = sqlite3.connect(db_path)
    try:
        for nid, ndata in data.get("nodes", {}).items():
            for tag in ndata.get("tags", []):
                conn.execute(
                    "INSERT OR IGNORE INTO node_tags (node_id, tag) VALUES (?, ?)",
                    (nid, tag),
                )
            for src in ndata.get("sources", []):
                conn.execute(
                    "INSERT OR IGNORE INTO node_sources "
                    "(node_id, source_type, source_ref, source_url, source_hash, "
                    "pinned_sha, pinned_lines, label, added_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        nid,
                        src.get("source_type", ""),
                        src.get("source_ref", ""),
                        src.get("source_url", ""),
                        src.get("source_hash", ""),
                        src.get("pinned_sha", ""),
                        src.get("pinned_lines", ""),
                        src.get("label", ""),
                        src.get("added_at", ""),
                    ),
                )
        conn.commit()
    finally:
        conn.close()

    result = {"nodes_imported": nodes_imported, "nogoods_imported": nogoods_imported}
    if in_main_file is not None:
        result["model_calls_in_main_file"] = in_main_file
    return result


def import_hf(repo_id: str, init: bool = False, token: str | None = None,
              db_path: str = DEFAULT_DB,
              pg_conninfo=None, domain_id=None) -> dict:
    """Download network.json from a HuggingFace repo and import it.

    Args:
        repo_id: HuggingFace repo ID (user/repo) or full URL
        init: Initialize reasons.db before import if it doesn't exist
        token: Optional HuggingFace auth token

    Returns: {"nodes_imported": int, "nogoods_imported": int, "repo_id": str}
    """
    import json as json_mod
    import tempfile

    from .hf import download_network

    json_str = download_network(repo_id, token=token)

    db_exists = Path(db_path).exists()
    if not db_exists and (init or not pg_conninfo):
        data = json_mod.loads(json_str)
        project_name = data.get("meta", {}).get("project_name", "")
        init_db(db_path=db_path, force=False,
                project_name=project_name,
                pg_conninfo=pg_conninfo, domain_id=domain_id)

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        f.write(json_str)
        temp_path = f.name

    try:
        result = import_json(temp_path, db_path=db_path,
                             pg_conninfo=pg_conninfo, domain_id=domain_id)
    finally:
        Path(temp_path).unlink()

    from .hf import _parse_repo_id
    result["repo_id"] = _parse_repo_id(repo_id)
    return result


def publish_hf(
    repo_id: str,
    token: str | None = None,
    private: bool = False,
    visible_to: list[str] | None = None,
    domain: list[str] | None = None,
    license: str = "mit",
    base_network: str | None = None,
    source_repos: list[str] | None = None,
    db_path: str = DEFAULT_DB,
    pg_conninfo=None, domain_id=None,
) -> dict:
    """Export and publish network to a HuggingFace repo.

    Uploads network.json, beliefs.md, and README.md (EEM card).

    Args:
        repo_id: HuggingFace repo ID (bare name, user/repo, or URL)
        token: HuggingFace auth token (falls back to HF_TOKEN env or cached)
        private: Create a private repo
        visible_to: Access tag filter for exported nodes

    Returns: {"repo_id": str, "url": str, "files_uploaded": list}
    """
    from .hf import _resolve_token, create_repo, resolve_repo_id, upload_file

    resolved_token = _resolve_token(token)
    if not resolved_token:
        raise RuntimeError(
            "HuggingFace token required for publishing. "
            "Run 'huggingface-cli login', set HF_TOKEN, or pass --token."
        )

    parsed_id = resolve_repo_id(repo_id)
    create_repo(parsed_id, token=resolved_token, private=private)

    backend = dict(db_path=db_path, pg_conninfo=pg_conninfo, domain_id=domain_id)
    network_json = json.dumps(
        export_network(visible_to=visible_to, **backend), indent=2, sort_keys=True
    )

    beliefs_md = export_markdown(visible_to=visible_to, **backend)

    card_md = export_card(
        visible_to=visible_to, domain=domain, license=license,
        base_network=base_network, source_repos=source_repos,
        **backend,
    )

    files = []
    for filename, content in [
        ("network.json", network_json),
        ("beliefs.md", beliefs_md),
        ("README.md", card_md),
    ]:
        upload_file(parsed_id, filename, content.encode("utf-8"), resolved_token)
        files.append(filename)

    return {
        "repo_id": parsed_id,
        "url": f"https://huggingface.co/{parsed_id}",
        "files_uploaded": files,
    }


def import_api(url: str | None = None, agent_id: str | None = None,
               api_key: str | None = None, init: bool = False,
               db_path: str = DEFAULT_DB,
               pg_conninfo=None, domain_id=None) -> dict:
    """Import beliefs from agentic-mind-service.

    Downloads the full network via GET /export and imports it locally.

    Returns: {"nodes_imported": int, "nogoods_imported": int}
    """
    import tempfile

    from .mind_service import _resolve_config, fetch_export

    resolved_url, resolved_agent_id, resolved_api_key = _resolve_config(
        url, agent_id, api_key)
    json_str = fetch_export(resolved_url, resolved_agent_id, resolved_api_key)

    db_exists = Path(db_path).exists()
    if not db_exists and (init or not pg_conninfo):
        data = json.loads(json_str)
        project_name = data.get("meta", {}).get("project_name", "")
        init_db(db_path=db_path, force=False,
                project_name=project_name,
                pg_conninfo=pg_conninfo, domain_id=domain_id)

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        f.write(json_str)
        temp_path = f.name

    try:
        return import_json(temp_path, db_path=db_path,
                           pg_conninfo=pg_conninfo, domain_id=domain_id)
    finally:
        Path(temp_path).unlink()


def export_api(url: str | None = None, agent_id: str | None = None,
               api_key: str | None = None,
               db_path: str = DEFAULT_DB,
               pg_conninfo=None, domain_id=None) -> dict:
    """Export local beliefs to agentic-mind-service.

    Pushes each node via POST /beliefs. Idempotent on node_id.

    Returns: {"nodes_exported": int, "errors": int}
    """
    from .mind_service import _resolve_config, push_belief

    resolved_url, resolved_agent_id, resolved_api_key = _resolve_config(
        url, agent_id, api_key)

    data = export_network(db_path=db_path, pg_conninfo=pg_conninfo,
                          domain_id=domain_id)

    exported = 0
    errors = 0
    for nid, ndata in data.get("nodes", {}).items():
        sl_parts = []
        for j in ndata.get("justifications", []):
            if j.get("type") == "SL" and j.get("antecedents"):
                sl_parts.extend(j["antecedents"])
        sl = ",".join(sl_parts) if sl_parts else ""

        try:
            push_belief(
                resolved_url, resolved_agent_id, resolved_api_key,
                node_id=nid,
                text=ndata.get("text", ""),
                sl=sl,
                source=ndata.get("source", ""),
            )
            exported += 1
        except Exception as exc:
            logger.warning("Failed to push node %s: %s", nid, exc)
            errors += 1

    return {"nodes_exported": exported, "errors": errors}


def derive_prompt(domain: str | None = None, db_path: str = DEFAULT_DB) -> dict:
    """Build a derive prompt from the current network.

    Returns: {"prompt": str, "stats": dict}
    """
    from .derive import build_prompt

    data = export_network(db_path=db_path)
    nodes = data.get("nodes", {})
    if not nodes:
        raise ValueError("No nodes in the network")

    prompt, stats = build_prompt(nodes, domain=domain)
    return {"prompt": prompt, "stats": stats}


def derive_apply(proposals: list[dict], db_path: str = DEFAULT_DB) -> dict:
    """Apply validated derive proposals to the network.

    Returns: {"added": list[dict], "failed": list[dict]}
    """
    from .derive import apply_proposals
    results = apply_proposals(proposals, db_path=db_path)

    added = []
    failed = []
    for p, result in results:
        if isinstance(result, dict):
            added.append({"id": p["id"], "truth_value": result["truth_value"]})
        else:
            failed.append({"id": p["id"], "error": result})

    return {"added": added, "failed": failed}


def add_repo(name: str, path: str, db_path: str = DEFAULT_DB,
             pg_conninfo=None, domain_id=None) -> dict:
    """Add a repo to the network.

    Returns: {"name": str, "path": str}
    """
    if pg_conninfo:
        return _pg_dispatch(pg_conninfo, domain_id, "add_repo",
                            name=name, path=path)
    with _with_network(db_path, write=True) as net:
        net.repos[name] = path
        return {"name": name, "path": path}


def list_repos(db_path: str = DEFAULT_DB,
               pg_conninfo=None, domain_id=None) -> dict:
    """List all repos.

    Returns: {"repos": dict[str, str]}
    """
    if pg_conninfo:
        return _pg_dispatch(pg_conninfo, domain_id, "list_repos")
    with _with_network(db_path) as net:
        return {"repos": dict(net.repos)}


def export_markdown(visible_to: list[str] | None = None, db_path: str = DEFAULT_DB,
                    pg_conninfo=None, domain_id=None) -> str:
    """Export the network as beliefs.md-compatible markdown.

    Returns: the markdown string
    """
    from .export_markdown import export_markdown as _export

    if pg_conninfo:
        data = export_network(visible_to=visible_to, pg_conninfo=pg_conninfo,
                              domain_id=domain_id)
        from . import Node, Justification, Nogood
        from .network import Network
        net = Network()
        for nid, ndata in data.get("nodes", {}).items():
            node = Node(nid, ndata.get("text", ""))
            node.truth_value = ndata.get("truth_value", "OUT")
            node.source = ndata.get("source", "")
            node.source_url = ndata.get("source_url", "")
            node.source_hash = ndata.get("source_hash", "")
            node.date = ndata.get("date", "")
            node.metadata = ndata.get("metadata", {})
            for jdata in ndata.get("justifications", []):
                j = Justification(
                    type=jdata.get("type", "SL"),
                    antecedents=jdata.get("antecedents", []),
                    outlist=jdata.get("outlist", []),
                    label=jdata.get("label", ""),
                )
                node.justifications.append(j)
            net.nodes[nid] = node
        for nid, node in net.nodes.items():
            for j in node.justifications:
                for ant_id in j.antecedents:
                    if ant_id in net.nodes:
                        net.nodes[ant_id].dependents.add(nid)
                for out_id in j.outlist:
                    if out_id in net.nodes:
                        net.nodes[out_id].dependents.add(nid)
        for ngdata in data.get("nogoods", []):
            net.nogoods.append(Nogood(
                id=ngdata.get("id", ""),
                nodes=ngdata.get("nodes", []),
                discovered=ngdata.get("discovered", ""),
                resolution=ngdata.get("resolution", ""),
            ))
        repos = data.get("repos", {})
        meta = data.get("meta")
        if meta:
            net.meta = dict(meta)
        return _export(net, repos=repos)

    with _with_network(db_path) as net:
        if visible_to is not None:
            from .network import Network
            filtered = Network()
            for nid, node in net.nodes.items():
                if _is_visible(node, visible_to):
                    filtered.nodes[nid] = node
            filtered.nogoods = [ng for ng in net.nogoods if all(n in filtered.nodes for n in ng.nodes)]
            filtered.repos = net.repos
            filtered.meta = net.meta
            return _export(filtered, repos=filtered.repos)
        return _export(net, repos=net.repos)


def export_card(visible_to: list[str] | None = None, db_path: str = DEFAULT_DB,
                pg_conninfo=None, domain_id=None,
                domain=None, license="mit", base_network=None,
                source_repos=None) -> str:
    """Export the network as a HuggingFace EEM card (README.md).

    Returns: the markdown string
    """
    from .export_card import export_card as _export_card

    card_kwargs = dict(domain=domain, license=license,
                       base_network=base_network, source_repos=source_repos)

    if pg_conninfo:
        data = export_network(visible_to=visible_to, pg_conninfo=pg_conninfo,
                              domain_id=domain_id)
        from . import Node, Justification, Nogood
        from .network import Network
        net = Network()
        for nid, ndata in data.get("nodes", {}).items():
            node = Node(nid, ndata.get("text", ""))
            node.truth_value = ndata.get("truth_value", "OUT")
            node.source = ndata.get("source", "")
            node.source_url = ndata.get("source_url", "")
            node.source_hash = ndata.get("source_hash", "")
            node.date = ndata.get("date", "")
            node.metadata = ndata.get("metadata", {})
            for jdata in ndata.get("justifications", []):
                j = Justification(
                    type=jdata.get("type", "SL"),
                    antecedents=jdata.get("antecedents", []),
                    outlist=jdata.get("outlist", []),
                    label=jdata.get("label", ""),
                )
                node.justifications.append(j)
            net.nodes[nid] = node
        for nid, node in net.nodes.items():
            for j in node.justifications:
                for ant_id in j.antecedents:
                    if ant_id in net.nodes:
                        net.nodes[ant_id].dependents.add(nid)
                for out_id in j.outlist:
                    if out_id in net.nodes:
                        net.nodes[out_id].dependents.add(nid)
        for ngdata in data.get("nogoods", []):
            net.nogoods.append(Nogood(
                id=ngdata.get("id", ""),
                nodes=ngdata.get("nodes", []),
                discovered=ngdata.get("discovered", ""),
                resolution=ngdata.get("resolution", ""),
            ))
        meta = data.get("meta")
        if meta:
            net.meta = dict(meta)
        return _export_card(net, **card_kwargs)

    with _with_network(db_path) as net:
        if visible_to is not None:
            from .network import Network
            filtered = Network()
            for nid, node in net.nodes.items():
                if _is_visible(node, visible_to):
                    filtered.nodes[nid] = node
            filtered.nogoods = [ng for ng in net.nogoods if all(n in filtered.nodes for n in ng.nodes)]
            filtered.repos = net.repos
            filtered.meta = net.meta
            return _export_card(filtered, **card_kwargs)
        return _export_card(net, **card_kwargs)


def check_stale(
    repos: dict[str, str] | None = None,
    upgrade_hashes: bool = False,
    git_aware: bool = False,
    db_path: str = DEFAULT_DB,
    pg_conninfo=None, domain_id=None,
) -> dict:
    """Check all IN nodes for source file staleness.

    If upgrade_hashes=True, truncated hashes that prefix-match the current
    full hash are upgraded in place and saved to the database.

    If git_aware=True, nodes with pinned_sha skip content hashing when
    no commits touched the file since the pinned SHA.

    A node pinned to lines (``reasons pin-lines``) is stale only when the
    text of its lines changed; when the text stands at other lines now,
    it is listed under "moved" (with "old_lines", "new_lines" and
    "matches") and not under "stale". "lines_unhashed" counts pinned
    nodes still checked against the whole file because they have no
    lines hash; "lines_backfilled" counts the lines hashes this call
    stored (with upgrade_hashes or git_aware).

    Returns: {"stale": list[dict], "checked": int, "stale_count": int,
              "upgraded": int, "sha_bumped": int, "moved": list[dict],
              "lines_unhashed": int, "lines_backfilled": int}
    """
    if pg_conninfo:
        return _pg_dispatch(pg_conninfo, domain_id, "check_stale",
                            repos=repos, upgrade_hashes=upgrade_hashes,
                            git_aware=git_aware)
    from pathlib import Path as P
    from .check_stale import check_stale as _check, count_unhashed_pins

    db_dir = P(db_path).resolve().parent

    needs_write = upgrade_hashes or git_aware
    with _with_network(db_path, write=needs_write) as net:
        repo_paths = repos
        if repo_paths is None and net.repos:
            repo_paths = net.repos
        if repo_paths:
            repo_paths = {k: P(v) for k, v in repo_paths.items()}

        in_with_source = sum(
            1 for n in net.nodes.values()
            if n.truth_value == "IN" and n.source and n.source_hash
        )
        unhashed_before = count_unhashed_pins(net)
        results, upgraded, sha_bumped = _check(net, repo_paths, db_dir=db_dir,
                                               upgrade_hashes=upgrade_hashes,
                                               git_aware=git_aware)
        unhashed_after = count_unhashed_pins(net)
        moved = [r for r in results if r.get("reason") == "lines_moved"]
        stale = [r for r in results if r.get("reason") != "lines_moved"]
        return {
            "stale": stale,
            "checked": in_with_source,
            "stale_count": len(stale),
            "upgraded": upgraded,
            "sha_bumped": sha_bumped,
            "moved": moved,
            "lines_unhashed": unhashed_after,
            "lines_backfilled": unhashed_before - unhashed_after,
        }


def _extra_sources(db_path: str, node_id: str | None = None) -> dict[str, list[tuple[str, str]]]:
    """node_id -> [(source_ref, pinned_lines)] of the sources added with add-source.

    With node_id, that node's rows alone, the entry the whole read gives for
    it: a command that checks one node reads one node's rows (the index on
    node_sources.node_id), not the 5509 rows of the map store per step.
    """
    sources: dict[str, list[tuple[str, str]]] = {}
    conn = sqlite3.connect(db_path)
    try:
        if node_id is None:
            rows = conn.execute(
                "SELECT node_id, source_ref, pinned_lines FROM node_sources ORDER BY rowid"
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT node_id, source_ref, pinned_lines FROM node_sources "
                "WHERE node_id = ? ORDER BY rowid", (node_id,)
            ).fetchall()
    except sqlite3.OperationalError:
        rows = []
    finally:
        conn.close()
    for nid, ref, pinned in rows:
        sources.setdefault(nid, []).append((ref or "", pinned or ""))
    return sources


def _repo_paths(repos: dict[str, str] | None, net) -> dict[str, Path] | None:
    repo_paths = repos
    if repo_paths is None and net.repos:
        repo_paths = net.repos
    if repo_paths:
        repo_paths = {k: Path(v) for k, v in repo_paths.items()}
    return repo_paths


def check_sources(
    node_id: str | None = None,
    repo: str | None = None,
    retract: bool = False,
    repos: dict[str, str] | None = None,
    db_path: str = DEFAULT_DB,
    pg_conninfo=None, domain_id=None,
) -> dict:
    """Judge what IN nodes rest on in their source files; with retract, break the broken.

    A node's ground is broken when the text of its pinned lines no longer
    stands there and has not moved, or when its source file, once read, is
    gone from a trusted root: not there, with its removal recorded by git
    (absence alone is unresolved). Text that moved (unique in the file at the
    pinned commit and now) is listed under "moved" and, with retract and a
    file as committed, re-pinned at HEAD ("repinned"). A source whose root
    cannot be resolved is listed under "unresolved" and never broken. A node
    with only a whole-file hash is listed under "file_changed", never broken.

    With retract, each broken node is retracted with metadata
    ``source_break`` (evidence, commit seen, break id) and a retraction
    token; dependents fall or rise by the normal cascade ("went_out",
    "went_in"). Without it nothing is written.

    Returns: {"broken", "moved", "unresolved", "file_changed": list[dict],
              "checked": int, "repinned": list[dict], "went_out": list[str],
              "went_in": list[str]}
    """
    if pg_conninfo:
        raise NotImplementedError("check_sources is not supported with PostgreSQL")
    from .source_break import check_sources as _check

    db_dir = Path(db_path).resolve().parent
    with _with_network(db_path, write=retract) as net:
        if node_id is not None and node_id not in net.nodes:
            raise KeyError(f"Node '{node_id}' not found")
        return _check(net, repos=_repo_paths(repos, net), db_dir=db_dir,
                      node_ids=[node_id] if node_id is not None else None,
                      repo=repo, retract=retract, sources=_extra_sources(db_path))


def review_source(
    node_id: str,
    accept: bool = False,
    keep_out: bool = False,
    lines: tuple[int, int] | None = None,
    reviewer: str = "",
    note: str = "",
    repos: dict[str, str] | None = None,
    db_path: str = DEFAULT_DB,
    pg_conninfo=None, domain_id=None,
) -> dict:
    """Show what a node rests on, as pinned and as it stands; act only when asked.

    Without accept or keep_out nothing is written. accept re-pins the node
    (to ``lines``, or to its pinned numbers when the old text can be read)
    at the file's current commit and restores it when check-sources
    --retract retracted it and nothing retracted it since; otherwise
    "not_restored_why" says why. keep_out records that the node no longer
    holds and retracts it with that reason. See source_break.review_source.

    Returns: {"node_id", "status", "evidence", "old_text", "old_text_why",
              "new_text", "pin", "would_restore", "not_restored_why",
              "restored", "uncommitted", "went_in", "went_out"}
    """
    if pg_conninfo:
        raise NotImplementedError("review_source is not supported with PostgreSQL")
    from .check_quotes import check_quotes as _quotes
    from .source_break import review_source as _review

    db_dir = Path(db_path).resolve().parent
    with _with_network(db_path, write=accept or keep_out) as net:
        if node_id not in net.nodes:
            raise KeyError(f"Node '{node_id}' not found")
        repo_paths = _repo_paths(repos, net)
        quoted = _quotes(net, sources=_extra_sources(db_path, node_id), repos=repo_paths,
                         db_dir=db_dir, node_ids=[node_id])
        before = {nid: n.truth_value for nid, n in net.nodes.items()}
        result = _review(net, node_id, repos=repo_paths, db_dir=db_dir,
                         lines=lines, accept=accept, keep_out=keep_out,
                         reviewer=reviewer, note=note,
                         quotations=quoted["nodes"][0]["quotations"] if quoted["nodes"] else [])
        result.pop("changed")
        after = {nid: n.truth_value for nid, n in net.nodes.items()}
        result["went_in"] = sorted(n for n in after if before[n] == "OUT" and after[n] == "IN")
        result["went_out"] = sorted(n for n in after if before[n] == "IN" and after[n] == "OUT")
        return result


def record_quotes(node_id: str, quotes: list[str] | None = None, was_seen: bool = False,
                  db_path: str = DEFAULT_DB, pg_conninfo=None, domain_id=None) -> dict:
    """Record which quotations of a node were found in its sources.

    With quotes=None the record is what is found now; with a list it is
    that list as given (from data), [] for none. A given quotation must be
    found now, or, with was_seen, have been found at an earlier read (it is
    checked against the file at the node's pinned commit where git has
    it). check-sources breaks a node only on a recorded quotation that is
    gone.

    Returns: {"node_id", "quotations_seen", "never_found"}
    """
    if pg_conninfo:
        raise NotImplementedError("record_quotes is not supported with PostgreSQL")
    from .check_quotes import check_quotes as _quotes
    from .source_break import record_quotes as _record

    db_dir = Path(db_path).resolve().parent
    with _with_network(db_path, write=True) as net:
        if node_id not in net.nodes:
            raise KeyError(f"Node '{node_id}' not found")
        quoted = _quotes(net, sources=_extra_sources(db_path, node_id), repos=_repo_paths(None, net),
                         db_dir=db_dir, node_ids=[node_id])
        quotations = quoted["nodes"][0]["quotations"] if quoted["nodes"] else []
        return _record(net, node_id, quotations, given=quotes, was_seen=was_seen,
                       repos=_repo_paths(None, net), db_dir=db_dir)


def awaiting_review(db_path: str = DEFAULT_DB, pg_conninfo=None, domain_id=None) -> list[dict]:
    """Nodes retracted by check-sources --retract and not reviewed since, by id.

    Returns: list of {"node_id", "truth_value", "broken_at", "reason"}
    """
    if pg_conninfo:
        raise NotImplementedError("awaiting_review is not supported with PostgreSQL")
    from .source_break import awaiting_review as _awaiting

    with _with_network(db_path) as net:
        return _awaiting(net)


def check_quotes(
    node_id: str | None = None,
    include_out: bool = False,
    min_length: int = 12,
    visible_to: list[str] | None = None,
    repos: dict[str, str] | None = None,
    db_path: str = DEFAULT_DB,
    pg_conninfo=None, domain_id=None,
) -> dict:
    """Check that the quotations in belief texts stand in their source files.

    A literal check with no model: text between «…», “…” or straight double
    quotes is looked up in the node's source files (node.source and sources
    added with add-source), with whitespace collapsed on both sides. Sources
    pinned to lines are searched within those lines first, then in the whole
    file. Read-only.

    Args:
        node_id: check only this node (whatever its truth value)
        include_out: also check OUT nodes (default: IN only)
        min_length: shortest quotation or ellipsis piece checked (default: 12)
        visible_to: only check nodes whose access_tags are a subset of these
        repos: repo name -> path (defaults to the registered repos)

    Raises PermissionError if node_id is given and not visible to visible_to.

    Returns: {"nodes": list[dict], "counts": dict[str, int],
              "nodes_checked": int, "min_length": int}
    """
    if pg_conninfo:
        raise NotImplementedError("check_quotes is not supported with PostgreSQL")
    from .check_quotes import check_quotes as _check

    db_dir = Path(db_path).resolve().parent

    with _with_network(db_path) as net:
        if node_id is not None and node_id not in net.nodes:
            raise KeyError(f"Node '{node_id}' not found")
        if node_id is not None:
            node_ids = [node_id]
            if visible_to is not None and not _is_visible(net.nodes[node_id], visible_to):
                raise PermissionError(
                    f"Node '{node_id}' requires access tags not in {visible_to}"
                )
        elif visible_to is not None:
            node_ids = [
                nid for nid, node in sorted(net.nodes.items())
                if (include_out or node.truth_value == "IN") and _is_visible(node, visible_to)
            ]
        else:
            node_ids = None
        sources = _extra_sources(db_path)
        repo_paths = _repo_paths(repos, net)
        return _check(
            net,
            sources=sources,
            repos=repo_paths,
            db_dir=db_dir,
            node_ids=node_ids,
            include_out=include_out,
            min_length=min_length,
        )


def check_integrity(db_path: str = DEFAULT_DB) -> dict:
    """Verify Merkle hashes for all nodes and justifications.

    Returns: {"text_mutations": [...], "chain_mutations": [...], "missing_hashes": int}
    """
    from .merkle import verify_all
    with _with_network(db_path, write=False) as net:
        result = verify_all(net)
    text_mutations = [f for f in result["findings"] if f["type"] == "text_mutation"]
    chain_mutations = [f for f in result["findings"] if f["type"] == "chain_mutation"]
    return {
        "text_mutations": text_mutations,
        "chain_mutations": chain_mutations,
        "missing_hashes": result["missing_hashes"],
    }


def backfill_hashes(db_path: str = DEFAULT_DB) -> dict:
    """Compute and store hashes for nodes/justifications missing them."""
    from .merkle import backfill_hashes as _backfill
    with _with_network(db_path, write=True) as net:
        return _backfill(net)


def check_links(db_path: str = DEFAULT_DB,
                pg_conninfo=None, domain_id=None) -> dict:
    """List justification links whose antecedent or outlist text changed.

    A link is suspect when the linked node's text no longer matches the
    fingerprint taken when the justification was written. Truth values
    are not touched.

    A link without a fingerprint is unwatched: a change of its target's
    text is not seen. Each is listed in "unstamped_links"
    ({"node_id", "index", "link_id", "role"}), "unstamped" counts them.

    Link fingerprints are stored by the SQLite backend only: raises
    NotImplementedError when pg_conninfo is given.

    Returns: {"suspect": list[dict], "suspect_count": int,
              "checked": int, "unstamped": int, "unstamped_links": list[dict]}
    """
    if pg_conninfo:
        raise NotImplementedError("check_links is not supported with PostgreSQL")
    with _with_network(db_path) as net:
        suspect = net.suspect_links()
        unstamped = net.unstamped_link_list()
        checked = sum(
            1
            for n in net.nodes.values() for j in n.justifications
            for link_id in set(j.antecedents) | set(j.outlist)
            if link_id in net.nodes and link_id in j.link_hashes
        )
        return {
            "suspect": suspect,
            "suspect_count": len(suspect),
            "checked": checked,
            "unstamped": len(unstamped),
            "unstamped_links": unstamped,
        }


def review_link(node_id: str, index: int | None = None,
                db_path: str = DEFAULT_DB,
                pg_conninfo=None, domain_id=None) -> dict:
    """Clear suspect links of a node after review by re-stamping them.

    index selects one justification; None reviews all of the node's.
    Raises NotImplementedError when pg_conninfo is given (SQLite only).

    Returns: {"node_id": str, "index": int | None, "restamped": list[str]}
    """
    if pg_conninfo:
        raise NotImplementedError("review_link is not supported with PostgreSQL")
    with _with_network(db_path, write=True) as net:
        restamped = net.review_links(node_id, index=index)
        return {"node_id": node_id, "index": index, "restamped": restamped}


def _read_export_nodes(path: Path) -> dict:
    """Read and check the "nodes" of a JSON export before anything is written.

    Raises ValueError("not a reasons export: ...") on any shape the carry
    could not read.
    """
    def bad(why):
        return ValueError(f"not a reasons export: {path}: {why}")

    try:
        data = json.loads(path.read_text())
    except (ValueError, UnicodeDecodeError) as e:
        raise bad(f"invalid JSON ({e})") from None
    if not isinstance(data, dict):
        raise bad("top level is not an object")
    nodes = data.get("nodes", {})
    if not isinstance(nodes, dict):
        raise bad('"nodes" is not an object')
    for nid, nd in nodes.items():
        if not isinstance(nd, dict):
            raise bad(f"node {nid!r} is not an object")
        justs = nd.get("justifications") or []
        if not isinstance(justs, list):
            raise bad(f"justifications of {nid!r} are not a list")
        for j in justs:
            if not isinstance(j, dict):
                raise bad(f"a justification of {nid!r} is not an object")
            for key in ("antecedents", "outlist"):
                if not isinstance(j.get(key) or [], list):
                    raise bad(f"{key} of a justification of {nid!r} is not a list")
            if not isinstance(j.get("link_hashes") or {}, dict):
                raise bad(f"link_hashes of a justification of {nid!r} is not an object")
    return nodes


def stamp_links(db_path: str = DEFAULT_DB, from_export: str | None = None,
                pg_conninfo=None, domain_id=None) -> dict:
    """Take missing link fingerprints from current text (old stores).

    Never overwrites an existing fingerprint from current text, so it
    cannot clear a suspect link. With from_export (a JSON export of an
    earlier build of this store), first take that export's fingerprints
    for every justification whose type, antecedent set and outlist set
    are unchanged (Network.carry_links_from), so a store rebuilt from scratch
    flags premises whose text changed between builds. Raises
    NotImplementedError when pg_conninfo is given (SQLite only).

    Returns: {"stamped": int} and, with from_export, the carry counts
    ("carried", "matched", "no_equal", "gone", "old_has_fingerprints").
    """
    if pg_conninfo:
        raise NotImplementedError("stamp_links is not supported with PostgreSQL")
    old_nodes = None
    if from_export:
        path = Path(from_export)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {from_export}")
        old_nodes = _read_export_nodes(path)
    with _with_network(db_path, write=True) as net:
        result = {}
        if old_nodes is not None:
            result.update(net.carry_links_from(old_nodes))
        result["stamped"] = net.stamp_links()
        return result


def hash_sources(
    force: bool = False,
    repos: dict[str, str] | None = None,
    db_path: str = DEFAULT_DB,
    pg_conninfo=None, domain_id=None,
) -> dict:
    """Backfill source hashes for nodes with source paths but no stored hash.

    Returns: {"hashed": list[dict], "count": int}
    """
    if pg_conninfo:
        return _pg_dispatch(pg_conninfo, domain_id, "hash_sources",
                            force=force, repos=repos)
    from pathlib import Path as P
    from .check_stale import hash_sources as _hash

    db_dir = P(db_path).resolve().parent

    with _with_network(db_path, write=True) as net:
        repo_paths = repos
        if repo_paths is None and net.repos:
            repo_paths = net.repos
        if repo_paths:
            repo_paths = {k: P(v) for k, v in repo_paths.items()}

        results = _hash(net, repo_paths, force=force, db_dir=db_dir)
        return {"hashed": results, "count": len(results)}


def pin_sources(
    force: bool = False,
    pin_urls: bool = False,
    repos: dict[str, str] | None = None,
    db_path: str = DEFAULT_DB,
) -> dict:
    """Pin IN nodes to their current git commit SHA.

    Stores pinned_sha and verified_at in node metadata.

    Returns: {"pinned": list[dict], "count": int}
    """
    from pathlib import Path as P
    from .check_stale import pin_sources as _pin

    db_dir = P(db_path).resolve().parent

    with _with_network(db_path, write=True) as net:
        repo_paths = repos
        if repo_paths is None and net.repos:
            repo_paths = net.repos
        if repo_paths:
            repo_paths = {k: P(v) for k, v in repo_paths.items()}

        results = _pin(net, repo_paths, db_dir=db_dir,
                        force=force, pin_urls=pin_urls)
        return {"pinned": results, "count": len(results)}


def pin_update(
    node_ids: list[str],
    repos: dict[str, str] | None = None,
    db_path: str = DEFAULT_DB,
) -> dict:
    """Bump pinned_sha to current HEAD for specified nodes.

    Returns: {"updated": list[dict], "count": int, "errors": int}
    """
    from pathlib import Path as P
    from .check_stale import pin_update as _update

    db_dir = P(db_path).resolve().parent

    with _with_network(db_path, write=True) as net:
        repo_paths = repos
        if repo_paths is None and net.repos:
            repo_paths = net.repos
        if repo_paths:
            repo_paths = {k: P(v) for k, v in repo_paths.items()}

        results = _update(net, node_ids, repo_paths, db_dir=db_dir)
        errors = sum(1 for r in results if "error" in r)
        return {"updated": results, "count": len(results) - errors,
                "errors": errors}


def pin_lines(
    node_id: str,
    line_start: int,
    line_end: int,
    repos: dict[str, str] | None = None,
    lines_hash: str | None = None,
    sha: str | None = None,
    db_path: str = DEFAULT_DB,
) -> dict:
    """Set pinned_lines metadata on a node.

    If the node doesn't have a pinned_sha yet, auto-pins it. With
    lines_hash (and optionally sha) the pin is stored as given, without
    reading the source file: a pin carried in data from an earlier read
    (see check_stale.pin_lines for the checks made on it).

    Returns: {"node_id", "pinned_lines", "pinned_sha", "auto_pinned",
              "lines_hash", "pinned_lines_hash"[, "sha_verified"]}
    """
    from pathlib import Path as P
    from .check_stale import pin_lines as _pin_lines

    db_dir = P(db_path).resolve().parent

    with _with_network(db_path, write=True) as net:
        repo_paths = repos
        if repo_paths is None and net.repos:
            repo_paths = net.repos
        if repo_paths:
            repo_paths = {k: P(v) for k, v in repo_paths.items()}

        return _pin_lines(net, node_id, line_start, line_end,
                          repos=repo_paths, db_dir=db_dir,
                          lines_hash=lines_hash, sha=sha)


def compact(budget: int = 500, truncate: bool = True, visible_to: list[str] | None = None,
            include_out: bool = False,
            format: str = "default",
            db_path: str = DEFAULT_DB,
            pg_conninfo=None, domain_id=None) -> str:
    """Generate a token-budgeted belief state summary.

    Args:
        include_out: if False (default), exclude OUT beliefs from the summary
        format: "default" for standard compact output, "names-only" for bare IDs

    Returns: the compact summary string
    """
    if format == "names-only":
        status_filter = None if include_out else "IN"
        result = list_nodes(status=status_filter, visible_to=visible_to,
                            db_path=db_path, pg_conninfo=pg_conninfo,
                            domain_id=domain_id)
        ids = [n["id"] for n in result["nodes"]]
        lines = []
        used = 0
        for nid in ids:
            cost = len(nid.split("-")) + 1
            if used + cost > budget:
                break
            lines.append(nid)
            used += cost
        return "\n".join(lines)
    if pg_conninfo:
        return _pg_dispatch(pg_conninfo, domain_id, "compact",
                            budget=budget, truncate=truncate, visible_to=visible_to,
                            include_out=include_out)
    from .compact import compact as _compact

    with _with_network(db_path) as net:
        needs_filter = visible_to is not None or not include_out
        if needs_filter:
            from .network import Network
            filtered = Network()
            for nid, node in net.nodes.items():
                if not include_out and node.truth_value == "OUT":
                    continue
                if visible_to is not None and not _is_visible(node, visible_to):
                    continue
                filtered.nodes[nid] = node
            filtered.nogoods = [ng for ng in net.nogoods if all(n in filtered.nodes for n in ng.nodes)]
            return _compact(filtered, budget=budget, truncate=truncate)
        return _compact(net, budget=budget, truncate=truncate)


def _id_match_rank(node_id: str, query: str) -> int | None:
    """How closely a query names a node id: 0 the id itself, 1 the id
    ignoring case, 2 a run of the id's hyphen- or colon-separated parts
    ignoring case (``d4`` or ``reg-d4`` for ``ns:reg-d4-detail``); None
    otherwise."""
    q = query.strip()
    if not q:
        return None
    if node_id == q:
        return 0
    if node_id.lower() == q.lower():
        return 1
    parts = re.split(r'[-:]', node_id.lower())
    q_parts = re.split(r'[-:]', q.lower())
    width = len(q_parts)
    for i in range(len(parts) - width + 1):
        if parts[i:i + width] == q_parts:
            return 2
    return None


def _note_out_hidden(out_hidden: list[str] | None, ids) -> None:
    if out_hidden is not None:
        out_hidden.extend(ids)


def lookup(query: str, visible_to: list[str] | None = None, db_path: str = DEFAULT_DB,
           include_out: bool = False,
           format: str = "full",
           out_hidden: list[str] | None = None,
           pg_conninfo=None, domain_id=None) -> str:
    """Simple all-terms search over the full belief block — ID, text, source,
    dependencies, and metadata. Matches the same search corpus and output
    format as lookup_beliefs on a flat beliefs.md file.

    Nodes whose id the query names (the id itself, the id ignoring case,
    then a run of its hyphen- or colon-separated parts, as ``d4`` names
    ``reg-d4`` and ``reg-d4`` names ``ns:reg-d4``) come first; the other
    matches follow in id order.

    Args:
        query: search terms (all must appear, case-insensitive)
        visible_to: only return nodes whose access_tags are a subset
        db_path: path to RMS database
        include_out: if False (default), exclude OUT beliefs from results
        format: "full" (default) or "names-only" for bare IDs
        out_hidden: if a list is given and include_out is False, the ids
            of the OUT nodes the same query matches with include_out=True
            are appended to it (all matches, before the 20-row cut);
            nothing when the query has no term of two or more characters,
            since such a query matches every node (SQLite backend only)

    Returns: formatted string with matching beliefs (full blocks)
    """
    if pg_conninfo:
        return _pg_dispatch(pg_conninfo, domain_id, "lookup",
                            query=query, visible_to=visible_to,
                            include_out=include_out)
    with _with_network(db_path) as net:
        raw_terms = re.findall(r'\w+', query)
        query_terms = [t.lower() for t in raw_terms
                       if t.lower() not in _STOP_WORDS and len(t) > 1]
        if not query_terms:
            query_terms = [t.lower() for t in raw_terms if len(t) > 1]

        # Build searchable blocks for all visible nodes
        all_blocks = []
        for nid, node in sorted(net.nodes.items()):
            if visible_to is not None and not _is_visible(node, visible_to):
                continue
            block_parts = [nid, node.text]
            if node.source:
                block_parts.append(node.source)
            if node.source_hash:
                block_parts.append(node.source_hash)
            if node.date:
                block_parts.append(node.date)
            for j in node.justifications:
                block_parts.extend(j.antecedents)
            for dep_id in node.dependents:
                block_parts.append(dep_id)
            all_blocks.append((node, " ".join(block_parts).lower()))

        def _find(with_out):
            blocks = [(node, block) for node, block in all_blocks
                      if with_out or node.truth_value != "OUT"]

            def _match(terms):
                return [node for node, block in blocks
                        if all(t in block for t in terms)]

            named = sorted(
                ((rank, node.id, node) for node, _ in blocks
                 if (rank := _id_match_rank(node.id, query)) is not None),
                key=lambda item: item[:2],
            )
            named_nodes = [node for _, _, node in named]

            matches = _match(query_terms)

            # Progressive relaxation: drop terms until we find results
            _MAX_RELAXATION = 50
            if not matches and len(query_terms) > 2:
                min_terms = max(1, len(query_terms) // 2)
                budget = _MAX_RELAXATION
                for n in range(len(query_terms) - 1, min_terms - 1, -1):
                    for combo in combinations(query_terms, n):
                        budget -= 1
                        if budget < 0:
                            break
                        matches = _match(list(combo))
                        if matches:
                            break
                    if matches or budget < 0:
                        break

            named_ids = {node.id for node in named_nodes}
            return named_nodes + [node for node in matches if node.id not in named_ids]

        matches = _find(include_out)
        if out_hidden is not None and not include_out and query_terms:
            _note_out_hidden(out_hidden, [node.id for node in _find(True)
                                          if node.truth_value == "OUT"])

        if not matches:
            return f"No beliefs found matching '{query}'"

        if format == "names-only":
            return "\n".join(node.id for node in matches[:20])

        parts = [f"Found {len(matches)} matching belief(s):", ""]
        for node in matches[:20]:
            parts.append(f"### {node.id} [{node.truth_value}]")
            parts.append(node.text)
            if node.source:
                parts.append(f"- Source: {node.source}")
            if node.source_hash:
                parts.append(f"- Source hash: {node.source_hash}")
            if node.date:
                parts.append(f"- Date: {node.date}")
            deps = []
            for j in node.justifications:
                deps.extend(j.antecedents)
            if deps:
                parts.append(f"- Depends on: {', '.join(deps)}")
            parts.append("")

        return "\n".join(parts)


def search(query: str, visible_to: list[str] | None = None, db_path: str = DEFAULT_DB,
           format: str = "markdown", depth: int = 1,
           include_out: bool = False,
           sort: str = "relevance",
           namespace: str | None = None,
           tag: dict[str, list[str]] | None = None,
           limit: int | None = None,
           offset: int = 0,
           regex: bool = False,
           out_hidden: list[str] | None = None,
           partial_match: str = "subsets",
           relaxed: list[str] | None = None,
           pg_conninfo=None, domain_id=None) -> str:
    """Search nodes using full-text search with neighbor expansion.

    Uses SQLite FTS5: the nodes that hold all terms of the query, best rank
    first; where no node holds them all, what partial_match names. Returns
    matched nodes plus their neighbors (dependencies and dependents)
    formatted as readable markdown.

    Supports OR queries via pipes (|) and regex patterns via --regex flag.
    Each alternative of a pipe query is searched as a query of its own.

    Falls back to substring matching of the whole query (or alternative)
    where the index returns nothing for it or the FTS5 table is not
    available.

    Args:
        query: search terms (stop words and one-character words are
               dropped; all terms in any order).
               Use pipes (|) for OR logic: "term1|term2"
               Use --regex for regex patterns: test.*plan
        visible_to: only return nodes whose access_tags are a subset
        db_path: path to RMS database
        format: output format — "markdown" (default), "json", "minimal", "compact", or "names-only"
        depth: number of hops to expand along justification chains (default: 1)
        include_out: if False (default), exclude OUT beliefs from results
        sort: result ordering — "relevance" (default), "newest", or "oldest"
        namespace: filter results to a namespace prefix
        limit: maximum number of matched results (default: no limit)
        offset: number of matched results to skip (default: 0)
        regex: if True, treat query as a regex pattern instead of FTS5 search
        out_hidden: if a list is given and include_out is False, the ids of
            the OUT nodes the same query returns with include_out=True
            (after the namespace, visibility and tag filters, before
            limit and offset) are appended to it; nothing for a query
            without word characters unless regex is set (SQLite backend
            only)
        partial_match: what is returned where no node holds all terms of
            the query (SQLite backend only).
            "subsets" (default): for a query of three or more terms, the
            nodes holding all terms of a subset of them; subsets are
            tried from one term fewer down to half the terms, at most 50
            queries, and the first subset that matches anything is the
            result. Nothing for a query of two terms.
            "any-term": for a query of two or more terms, the nodes
            holding at least one of them, by rank and then by ID; a node
            sharing more of the query's rarer terms comes earlier. The
            search command asks for this.
        relaxed: with partial_match="any-term", if a list is given, the
            query (for a pipe query, each alternative) that no node
            holds all terms of is appended to it when its matches are
            the nodes holding some of its terms and one of them passes
            the namespace, visibility and tag filters (an OUT one
            counts, as for out_hidden; before limit and offset). The
            returned string is the same with and without the list.
            Nothing is appended with partial_match="subsets" (SQLite
            backend only)

    Returns: formatted string with matched nodes and neighbors
    Raises: ValueError for an unknown partial_match
    """
    if partial_match not in _PARTIAL_MATCH_MODES:
        raise ValueError(f"partial_match must be one of {_PARTIAL_MATCH_MODES}, "
                         f"got {partial_match!r}")
    if pg_conninfo:
        if depth != 1:
            raise NotImplementedError("depth is not supported with PostgreSQL")
        if tag:
            raise NotImplementedError("tag filtering is not supported with PostgreSQL")
        return _pg_dispatch(pg_conninfo, domain_id, "search",
                            query=query, visible_to=visible_to, format=format,
                            include_out=include_out)
    with _with_network(db_path) as net:
        # query or alternative -> its matches, where they hold some terms only
        some_terms: dict[str, list[str]] = {}
        if regex:
            _warn_regex_experimental()
            matched_ids = _regex_search(query, net)
        elif "|" in query:
            matched_ids = _or_search(query, db_path, net, partial_match, some_terms)
        else:
            matched_ids = _fts_search(query, db_path, partial_match, some_terms)

            # Fallback to substring if FTS returned nothing or isn't available
            if not matched_ids:
                matched_ids = _substring_search(query, net)

        if not matched_ids:
            return "No results found."

        def _filter(ids):
            # Filter by namespace
            if namespace:
                prefix = f"{namespace}:"
                ids = [nid for nid in ids if nid.startswith(prefix)]
            # Apply access filtering
            if ids and visible_to is not None:
                ids = [
                    nid for nid in ids
                    if nid in net.nodes and _is_visible(net.nodes[nid], visible_to)
                ]
            # Filter by tags
            if ids and tag:
                ids = _filter_by_tags(ids, tag, db_path)
            return ids

        if relaxed is not None:
            relaxed.extend(q for q, ids in some_terms.items() if _filter(ids))

        # Filter OUT beliefs unless explicitly requested
        if not include_out:
            out_ids = [nid for nid in matched_ids
                       if nid in net.nodes and net.nodes[nid].truth_value == "OUT"]
            if out_ids and out_hidden is not None and (regex or re.search(r"\w", query)):
                _note_out_hidden(out_hidden, _filter(out_ids))
            matched_ids = [nid for nid in matched_ids
                           if nid in net.nodes and net.nodes[nid].truth_value != "OUT"]

        matched_ids = _filter(matched_ids)
        if not matched_ids:
            return "No results found."

        # Sort results
        if sort in ("newest", "oldest"):
            reverse = sort == "newest"
            matched_ids.sort(
                key=lambda nid: getattr(net.nodes.get(nid), "created_at", "") or "",
                reverse=reverse,
            )

        # Paginate matched results before neighbor expansion
        if offset:
            matched_ids = matched_ids[offset:]
        if limit is not None:
            matched_ids = matched_ids[:limit]

        # names-only: skip neighbor expansion (flat ID list, no context)
        if format == "names-only":
            return _format_names_only(matched_ids, set())

        # Expand to include neighbors (BFS along dependency graph)
        neighbor_ids = set()
        frontier = set(matched_ids)
        visited = set(matched_ids)
        for _ in range(depth):
            next_frontier = set()
            for nid in frontier:
                if nid not in net.nodes:
                    continue
                node = net.nodes[nid]
                for j in node.justifications:
                    for ant_id in j.antecedents:
                        if ant_id in net.nodes and ant_id not in visited:
                            neighbor_ids.add(ant_id)
                            next_frontier.add(ant_id)
                for dep_id in node.dependents:
                    if dep_id in net.nodes and dep_id not in visited:
                        neighbor_ids.add(dep_id)
                        next_frontier.add(dep_id)
            visited |= next_frontier
            frontier = next_frontier

        # Remove already-matched nodes from neighbors
        neighbor_ids -= set(matched_ids)

        # Filter OUT neighbors too
        if not include_out:
            neighbor_ids = {nid for nid in neighbor_ids
                            if nid in net.nodes and net.nodes[nid].truth_value != "OUT"}

        # Apply access filtering to neighbors too
        if visible_to is not None:
            neighbor_ids = {
                nid for nid in neighbor_ids
                if nid in net.nodes and _is_visible(net.nodes[nid], visible_to)
            }

        if format == "json":
            return _format_json(net, matched_ids, neighbor_ids)
        elif format == "minimal":
            return _format_minimal(net, matched_ids, neighbor_ids)
        elif format == "compact":
            return _format_compact(net, matched_ids, neighbor_ids)
        else:
            return _format_markdown(net, matched_ids, neighbor_ids)


# PostgreSQL is not supported here (NotImplementedError), so only SQLite is read.
@refuses_model_calls(kind=EMBEDDING,
                     when=lambda a: a["embedder"] is None and not a["pg_conninfo"])
def embed_nodes(
    url: str | None = None,
    model: str | None = None,
    batch_size: int = 1,
    force: bool = False,
    timeout: float = 60.0,
    fidelity: bool = True,
    fidelity_threshold: float = 0.999,
    status: str = "all",
    visible_to: list[str] | None = None,
    embedder: Callable[[list[str]], list[list[float]]] | None = None,
    db_path: str = DEFAULT_DB,
    pg_conninfo=None, domain_id=None,
) -> dict:
    """Compute embedding vectors for nodes that have none for the model or whose text changed.

    The text of every selected node is sent to the endpoint; status and
    visible_to limit the selection.

    Vectors come from an OpenAI-compatible endpoint (POST {url}/v1/embeddings),
    one request at a time, are L2-normalised and stored in the node_embeddings
    table with the hash of the text. Vectors of nodes no longer in the network
    are removed.

    Args:
        url: endpoint base URL (default: $REASONS_EMBED_URL)
        model: model name, also the key of the stored vectors (default: $REASONS_EMBED_MODEL)
        batch_size: texts per request (default 1; some servers alter batched items)
        force: re-embed every node
        timeout: seconds to wait for each request
        fidelity: with batch_size > 1, first check that batched vectors equal
            single-text vectors (see embeddings.fidelity_check)
        fidelity_threshold: lowest admissible cosine in that check
        status: "all" (default), "IN" or "OUT": which nodes to embed
        visible_to: only embed nodes whose access_tags are a subset of these
        embedder: a function texts -> vectors used instead of the endpoint

    Returns: {"embedded": int, "current": int, "fidelity": dict | None,
              "removed": int, "model": str, "total": int}
    Raises: EmbeddingError when no endpoint or model is configured or the endpoint
        fails; FidelityError (a subclass) when the fidelity check fails, before
        anything is stored.
    """
    if pg_conninfo:
        raise NotImplementedError("embed is not supported with PostgreSQL")
    from . import embeddings as emb

    model = emb.resolve_model(model)
    if embedder is None:
        embedder = emb.http_embedder(url, model, timeout=timeout)

    with _with_network(db_path) as net:
        texts = _embedding_texts(net, status, visible_to)
        all_ids = set(net.nodes)

    counts = emb.embed_texts(db_path, texts, model, embedder,
                             batch_size=batch_size, force=force,
                             fidelity=fidelity, fidelity_threshold=fidelity_threshold)
    removed = emb.prune_vectors(db_path, model, all_ids)
    return {**counts, "removed": removed, "model": model, "total": len(texts)}


def _embedding_texts(net, status: str, visible_to: list[str] | None) -> dict[str, str]:
    """node_id -> text of the nodes selected by truth value and access tags."""
    if status not in ("all", "IN", "OUT"):
        raise ValueError(f"status must be 'all', 'IN' or 'OUT', got {status!r}")
    return {
        nid: node.text for nid, node in net.nodes.items()
        if (status == "all" or node.truth_value == status)
        and (visible_to is None or _is_visible(node, visible_to))
    }


# PostgreSQL is not supported here (NotImplementedError), so only SQLite is read.
@refuses_model_calls(kind=EMBEDDING,
                     when=lambda a: a["embedder"] is None and not a["pg_conninfo"])
def embed_check(
    url: str | None = None,
    model: str | None = None,
    timeout: float = 60.0,
    threshold: float = 0.999,
    status: str = "all",
    visible_to: list[str] | None = None,
    embedder: Callable[[list[str]], list[list[float]]] | None = None,
    db_path: str = DEFAULT_DB,
    pg_conninfo=None, domain_id=None,
) -> dict:
    """Run the batching fidelity check alone against the endpoint; store nothing.

    Uses up to four texts of the store, selected by status and visible_to as
    for embed_nodes (sample sentences where fewer than two are selected), embeds each alone and then all in one request, and returns
    the cosine of each text's two vectors (see embeddings.fidelity_check).
    """
    if pg_conninfo:
        raise NotImplementedError("embed is not supported with PostgreSQL")
    from . import embeddings as emb

    model = emb.resolve_model(model)
    if embedder is None:
        embedder = emb.http_embedder(url, model, timeout=timeout)

    with _with_network(db_path) as net:
        selected = _embedding_texts(net, status, visible_to)
        texts = [selected[nid] for nid in sorted(selected)][:emb.FIDELITY_SAMPLE_SIZE]
    source = "store"
    if len(texts) < 2:
        texts = list(emb.SAMPLE_TEXTS[:emb.FIDELITY_SAMPLE_SIZE])
        source = "samples"
    check = emb.fidelity_check(embedder, texts, threshold)
    return {**check, "model": model, "source": source}


# PostgreSQL is not supported here (NotImplementedError), so only SQLite is read.
@refuses_model_calls(kind=EMBEDDING,
                     when=lambda a: a["embedder"] is None and not a["pg_conninfo"])
def similar(
    query: str,
    top: int = 10,
    include_out: bool = False,
    visible_to: list[str] | None = None,
    url: str | None = None,
    model: str | None = None,
    query_prefix: str | None = None,
    embed_missing: bool = False,
    batch_size: int = 1,
    timeout: float = 60.0,
    embedder: Callable[[list[str]], list[list[float]]] | None = None,
    db_path: str = DEFAULT_DB,
    pg_conninfo=None, domain_id=None,
) -> dict:
    """List the nodes nearest in meaning to a query, by cosine of embedding vectors.

    The query is embedded (with query_prefix before it, for models trained
    with an instruction before the query); nodes are ranked by their stored
    vectors. Nodes whose vector is missing or stale are not ranked, only
    counted, unless embed_missing=True, which embeds them first.

    A similarity is a hint for a reader, not a ground to merge or retract.

    Args:
        query: text to search for
        top: number of results
        include_out: also rank OUT nodes (default: IN only)
        visible_to: only rank nodes whose access_tags are a subset of these
        url, model, timeout, embedder: as for embed_nodes
        query_prefix: text put before the query (default: $REASONS_EMBED_QUERY_PREFIX)
        embed_missing: embed candidate nodes with missing or stale vectors first

    Returns: {"query", "model", "results": [{"id", "score", "truth_value", "text"}],
              "missing": int, "stale": int, "embedded": int, "candidates": int}
    Raises: EmbeddingError when no endpoint or model is configured or the endpoint fails.
    """
    if pg_conninfo:
        raise NotImplementedError("similar is not supported with PostgreSQL")
    from . import embeddings as emb

    if top < 1:
        raise ValueError(f"top must be >= 1, got {top}")
    model = emb.resolve_model(model)
    prefix = emb.resolve_query_prefix(query_prefix)
    if embedder is None:
        embedder = emb.http_embedder(url, model, timeout=timeout)

    with _with_network(db_path) as net:
        nodes = {
            nid: (node.text, node.truth_value)
            for nid, node in net.nodes.items()
            if (include_out or node.truth_value != "OUT")
            and (visible_to is None or _is_visible(node, visible_to))
        }
    candidates = {nid: text for nid, (text, _) in nodes.items()}

    vectors = embedder([prefix + query])
    if len(vectors) != 1 or not vectors[0]:
        raise emb.EmbeddingError("embedder returned no vector for the query")
    query_vector = emb.normalize(vectors[0])
    stored_dim = emb.stored_dimension(db_path, model)
    if stored_dim is not None and len(query_vector) != stored_dim:
        raise emb.dimension_error(model, len(query_vector), stored_dim, what="a query vector")

    embedded = 0
    if embed_missing:
        embedded = emb.embed_texts(db_path, candidates, model, embedder,
                                   batch_size=batch_size)["embedded"]

    ranking = emb.rank(db_path, candidates, query_vector, model, top)
    return {
        "query": query,
        "model": model,
        "results": [
            {"id": nid, "score": round(score, 6),
             "truth_value": nodes[nid][1], "text": nodes[nid][0]}
            for nid, score in ranking["ranked"]
        ],
        "missing": len(ranking["missing"]),
        "stale": len(ranking["stale"]),
        "embedded": embedded,
        "candidates": len(candidates),
    }


def _fts_query(conn, terms: list[str], limit: int = 200,
               any_term: bool = False) -> list[str]:
    """IDs of the nodes that hold every term, best FTS5 rank first.

    With any_term, IDs of the nodes that hold at least one of the terms, by
    rank and then by ID, so that nodes of equal rank come in one order.
    Each term is quoted: an FTS5 keyword is matched as a word and a
    hyphenated word as a phrase of its parts.
    """
    quoted = [f'"{t}"' for t in terms]
    if any_term:
        cursor = conn.execute(
            "SELECT id FROM nodes_fts WHERE nodes_fts MATCH ? ORDER BY rank, id LIMIT ?",
            (" OR ".join(quoted), limit),
        )
    else:
        cursor = conn.execute(
            "SELECT id FROM nodes_fts WHERE nodes_fts MATCH ? ORDER BY rank LIMIT ?",
            (" ".join(quoted), limit),
        )
    return [row[0] for row in cursor.fetchall()]


_STOP_WORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "need", "must",
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "as",
    "into", "through", "during", "before", "after", "above", "below",
    "between", "under", "over", "about", "against", "along", "among",
    "and", "but", "or", "nor", "not", "so", "yet", "both", "either",
    "neither", "each", "every", "all", "any", "few", "more", "most",
    "other", "some", "such", "no", "only", "own", "same", "than",
    "too", "very", "just", "also", "now", "how", "what", "when", "where",
    "which", "who", "whom", "why", "this", "that", "these", "those",
    "it", "its", "he", "she", "they", "them", "his", "her", "their",
    "we", "you", "your", "my", "our", "me", "us", "him",
    "if", "then", "else", "while", "until", "unless",
    "there", "here", "up", "out", "off",
    "specific", "specifically", "particular", "particularly",
    "included", "including", "within",
})


_PARTIAL_MATCH_MODES = ("subsets", "any-term")


def _fts_search(query: str, db_path: str, partial_match: str = "subsets",
                some_terms: dict[str, list[str]] | None = None) -> list[str]:
    """Search the FTS5 full-text index (porter stemming, stop words dropped).

    Returns the nodes that hold every term of the query, best rank first.
    Where no node holds them all, partial_match names the result:

    "subsets" (default): progressive relaxation for a query of three or
        more terms. Subsets of the terms are tried from one term fewer
        down to half the terms, at most 50 queries, and the nodes holding
        all terms of the first subset that matches anything are returned.
        Nothing for a query of two terms.
    "any-term": for a query of two or more terms, the nodes that hold at
        least one, by rank and then by ID: a node sharing more of the
        query's rarer terms comes earlier. No subsets are tried.

    A query none of whose terms is in the index returns nothing.

    some_terms: if a dict is given and the result came from the any-term
        query, the result is stored in it under the query.
    """
    try:
        conn = sqlite3.connect(db_path)
        try:
            # A hyphenated word stays one term; quoted in the FTS query, it is a
            # phrase of its parts, so it matches the word as a whole.
            raw_terms = re.findall(r'\w+(?:-\w+)*', query)
            terms = [t for t in raw_terms if t.lower() not in _STOP_WORDS and len(t) > 1]
            if not terms:
                terms = [t for t in raw_terms if len(t) > 1]
            if not terms:
                return []

            results = _fts_query(conn, terms)

            if partial_match == "any-term":
                if not results and len(terms) > 1:
                    results = _fts_query(conn, terms, any_term=True)
                    if results and some_terms is not None:
                        some_terms[query] = results
                return results

            _MAX_RELAXATION_QUERIES = 50
            if not results and len(terms) > 2:
                min_terms = max(1, len(terms) // 2)
                budget = _MAX_RELAXATION_QUERIES
                for n in range(len(terms) - 1, min_terms - 1, -1):
                    for combo in combinations(terms, n):
                        budget -= 1
                        if budget < 0:
                            return results
                        results = _fts_query(conn, list(combo))
                        if results:
                            return results

            return results
        finally:
            conn.close()
    except (sqlite3.OperationalError, sqlite3.DatabaseError):
        return []


def _substring_search(query: str, net) -> list[str]:
    """Fallback: substring matching on node id and text."""
    q = query.lower()
    results = []
    for nid, node in sorted(net.nodes.items()):
        if q in nid.lower() or q in node.text.lower():
            results.append(nid)
    return results


def _or_search(query: str, db_path: str, net, partial_match: str = "subsets",
               some_terms: dict[str, list[str]] | None = None) -> list[str]:
    """Search with OR logic: split on pipes and union the ranked results.

    Each alternative is searched as a query of its own (see _fts_search
    for partial_match and some_terms), then by substring where that finds
    nothing.
    """
    terms = [t.strip() for t in query.split("|") if t.strip()]
    if not terms:
        return []

    ranked_lists = []
    for term in terms:
        matched = _fts_search(term, db_path, partial_match, some_terms)
        if not matched:
            matched = _substring_search(term, net)
        ranked_lists.append(matched)

    return _merge_ranked(ranked_lists)


def _merge_ranked(ranked_lists: list[list[str]]) -> list[str]:
    """Merge per-alternative ranked ID lists into one ranked list.

    A node is ordered by its best position in any list; at equal position,
    a node found by more alternatives comes first, then the one found by
    the earlier alternative, then by ID.
    """
    best: dict[str, tuple[int, int]] = {}
    hits: dict[str, int] = {}
    for alt, ids in enumerate(ranked_lists):
        for pos, nid in enumerate(ids):
            hits[nid] = hits.get(nid, 0) + 1
            if nid not in best or (pos, alt) < best[nid]:
                best[nid] = (pos, alt)
    return sorted(best, key=lambda nid: (best[nid][0], -hits[nid], best[nid][1], nid))


def _regex_search(query: str, net) -> list[str]:
    """Search using regex pattern matching on node id and text."""
    try:
        pattern = re.compile(query, re.IGNORECASE)
    except re.error as e:
        raise ValueError(f"Invalid regex pattern: {e}")

    results = []
    for nid, node in sorted(net.nodes.items()):
        if pattern.search(nid) or pattern.search(node.text):
            results.append(nid)
    return results


def _warn_regex_experimental() -> None:
    """Warn user about regex search being experimental."""
    import sys
    print(
        "⚠️  Regex search is experimental and may be slow on large networks.",
        file=sys.stderr
    )


def _format_markdown(net, matched_ids: list[str], neighbor_ids: set[str]) -> str:
    """Format results as readable markdown with neighbors."""
    parts = []
    for nid in matched_ids:
        node = net.nodes[nid]
        parts.append(f"### {nid}")
        parts.append(f"**Status:** {node.truth_value}")
        parts.append(f"{node.text}")
        if node.source:
            parts.append(f"**Source:** {node.source}")
        if node.justifications:
            deps = []
            for j in node.justifications:
                deps.extend(j.antecedents)
            if deps:
                parts.append(f"**Depends on:** {', '.join(deps)}")
        if node.dependents:
            parts.append(f"**Depended on by:** {', '.join(sorted(node.dependents))}")
        parts.append("")

    if neighbor_ids:
        parts.append("---")
        parts.append("**Related nodes:**\n")
        for nid in sorted(neighbor_ids):
            node = net.nodes[nid]
            parts.append(f"- **{nid}** ({node.truth_value}): {node.text}")
        parts.append("")

    return "\n".join(parts)


def _format_json(net, matched_ids: list[str], neighbor_ids: set[str]) -> str:
    """Format results as JSON."""
    results = []
    for nid in matched_ids:
        node = net.nodes[nid]
        results.append({
            "id": nid,
            "text": node.text,
            "truth_value": node.truth_value,
            "source": node.source,
            "match": True,
        })
    for nid in sorted(neighbor_ids):
        node = net.nodes[nid]
        results.append({
            "id": nid,
            "text": node.text,
            "truth_value": node.truth_value,
            "source": node.source,
            "match": False,
            "relation": "neighbor",
        })
    return json.dumps(results, indent=2)


def _format_minimal(net, matched_ids: list[str], neighbor_ids: set[str]) -> str:
    """Format results as plain text, claims only."""
    parts = []
    for nid in matched_ids:
        parts.append(net.nodes[nid].text)
    if neighbor_ids:
        parts.append("")
        for nid in sorted(neighbor_ids):
            parts.append(net.nodes[nid].text)
    return "\n".join(parts)


def _format_compact(net, matched_ids: list[str], neighbor_ids: set[str]) -> str:
    """Format results as one line per belief: [STATUS] id — text."""
    lines = []
    for nid in matched_ids:
        node = net.nodes[nid]
        lines.append(f"[{node.truth_value}] {nid} — {node.text}")
    for nid in sorted(neighbor_ids):
        node = net.nodes[nid]
        lines.append(f"[{node.truth_value}] {nid} — {node.text}")
    return "\n".join(lines) if lines else "No results found."


def _format_names_only(matched_ids: list[str], neighbor_ids: set[str]) -> str:
    """Format results as bare belief IDs, one per line."""
    all_ids = list(matched_ids) + sorted(neighbor_ids)
    return "\n".join(all_ids) if all_ids else "No results found."


def _node_depth(nid, net, memo=None):
    """Compute depth of a node: 0 for premises, max(antecedent depths)+1 for derived."""
    if memo is None:
        memo = {}
    if nid in memo:
        return memo[nid]
    node = net.nodes.get(nid)
    if not node or not node.justifications:
        memo[nid] = 0
        return 0
    memo[nid] = 0  # cycle guard
    si = node.supporting_justification
    if si is not None and 0 <= si < len(node.justifications):
        justifications = [node.justifications[si]]
    else:
        justifications = node.justifications
    max_d = 0
    for j in justifications:
        for a in j.antecedents:
            max_d = max(max_d, _node_depth(a, net, memo))
    memo[nid] = max_d + 1
    return max_d + 1


def list_nodes(
    status: str | None = None,
    premises_only: bool = False,
    has_dependents: bool = False,
    challenged: bool = False,
    namespace: str | None = None,
    min_depth: int | None = None,
    max_depth: int | None = None,
    visible_to: list[str] | None = None,
    not_reviewed_since: int | None = None,
    never_reviewed: bool = False,
    by_impact: bool = False,
    sort: str | None = None,
    label: str | None = None,
    tag: dict[str, list[str]] | None = None,
    limit: int | None = None,
    offset: int = 0,
    db_path: str = DEFAULT_DB,
    pg_conninfo=None, domain_id=None,
) -> dict:
    """List nodes with optional filters.

    Returns: {"nodes": list[dict], "count": int}
    """
    if limit is not None:
        limit = max(1, limit)
    offset = max(0, offset)
    if pg_conninfo:
        unsupported = []
        if challenged:
            unsupported.append("challenged")
        if min_depth is not None:
            unsupported.append("min_depth")
        if max_depth is not None:
            unsupported.append("max_depth")
        if not_reviewed_since is not None:
            unsupported.append("not_reviewed_since")
        if never_reviewed:
            unsupported.append("never_reviewed")
        if by_impact:
            unsupported.append("by_impact")
        if tag:
            unsupported.append("tag")
        if unsupported:
            raise NotImplementedError(
                f"{', '.join(unsupported)} not supported with PostgreSQL")
        return _pg_dispatch(pg_conninfo, domain_id, "list_nodes",
                            status=status, premises_only=premises_only,
                            has_dependents=has_dependents, namespace=namespace,
                            visible_to=visible_to, label=label,
                            limit=limit, offset=offset)
    from datetime import timedelta

    with _with_network(db_path) as net:
        memo = {} if (min_depth is not None or max_depth is not None) else None
        if not_reviewed_since is not None:
            cutoff = datetime.now(timezone.utc) - timedelta(days=not_reviewed_since)
        else:
            cutoff = None
        nodes = []
        for nid, node in sorted(net.nodes.items()):
            if namespace and not nid.startswith(f"{namespace}:"):
                continue
            if status and node.truth_value != status:
                continue
            if premises_only and node.justifications:
                continue
            if has_dependents and not node.dependents:
                continue
            if challenged and not node.metadata.get("challenges"):
                continue
            if label and not any(j.label == label for j in node.justifications):
                continue
            if visible_to is not None and not _is_visible(node, visible_to):
                continue
            if memo is not None:
                d = _node_depth(nid, net, memo)
                if min_depth is not None and d < min_depth:
                    continue
                if max_depth is not None and d > max_depth:
                    continue
            if never_reviewed:
                if not node.justifications:
                    continue
                if node.reviewed_at or node.metadata.get("last_reviewed"):
                    continue
            if cutoff is not None:
                if not node.justifications:
                    continue
                last = node.reviewed_at or node.metadata.get("last_reviewed", "")
                if last:
                    try:
                        dt = datetime.fromisoformat(last)
                        if dt.tzinfo is None:
                            dt = dt.replace(tzinfo=timezone.utc)
                        if dt >= cutoff:
                            continue
                    except ValueError:
                        pass
            depth = _node_depth(nid, net, memo) if memo is not None else None
            nodes.append({
                "id": nid,
                "text": node.text,
                "truth_value": node.truth_value,
                "justification_count": len(node.justifications),
                "dependent_count": len(node.dependents),
                "challenges": node.metadata.get("challenges", []),
                "last_reviewed": node.reviewed_at or node.metadata.get("last_reviewed"),
                "review_result": node.metadata.get("review_result"),
                "source_type": node.metadata.get("source_type", ""),
                "created_at": node.created_at or "",
                "updated_at": node.updated_at or "",
                "depth": depth,
            })
        if tag:
            matching_ids = set(_filter_by_tags([n["id"] for n in nodes], tag, db_path))
            nodes = [n for n in nodes if n["id"] in matching_ids]
        if sort == "created":
            nodes.sort(key=lambda n: n["created_at"] or "", reverse=True)
        elif sort == "updated":
            nodes.sort(key=lambda n: n["updated_at"] or "", reverse=True)
        elif sort == "depth":
            if memo is None:
                memo = {}
                for n in nodes:
                    n["depth"] = _node_depth(n["id"], net, memo)
            nodes.sort(key=lambda n: n["depth"] if n["depth"] is not None else 0)
        elif by_impact or sort == "impact":
            nodes.sort(key=lambda n: -n["dependent_count"])
        total = len(nodes)
        if limit is not None:
            nodes = nodes[offset:offset + limit]
        return {"nodes": nodes, "count": total}


_TOPIC_STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "in", "on", "at", "to",
    "for", "of", "and", "or", "not", "as", "by", "via", "can", "with",
    "from", "than", "that", "this", "be", "has", "have", "it", "its",
    "no", "do", "if", "so", "up", "out", "all", "but", "get", "set",
    "only", "per", "use", "may", "one", "two", "new", "any", "each",
    "must", "when", "how", "also", "into", "over", "more", "both",
    "same", "own", "used", "using", "based", "does", "then",
}


def topics(
    limit: int = 20,
    db_path: str = DEFAULT_DB,
    pg_conninfo=None, domain_id=None,
) -> dict:
    """Extract topics from node IDs by word frequency.

    Returns: {"topics": [{"topic": str, "count": int}, ...], "total_nodes": int}
    """
    if pg_conninfo:
        return _pg_dispatch(pg_conninfo, domain_id, "topics", limit=limit)
    with _with_network(db_path) as net:
        word_counts: dict[str, int] = {}
        for nid in net.nodes:
            for word in re.split(r'[-._:]', nid):
                if word and len(word) > 2 and word not in _TOPIC_STOP_WORDS:
                    word_counts[word] = word_counts.get(word, 0) + 1
        ranked = sorted(word_counts, key=lambda w: (-word_counts[w], w))[:limit]
        return {
            "topics": [{"topic": t, "count": word_counts[t]} for t in ranked],
            "total_nodes": len(net.nodes),
        }


@refuses_model_calls(when=lambda a: bool(a["model"]))
def build_wiki(
    output_dir: str = "wiki",
    status: str | None = None,
    max_topics: int = 20,
    cluster: bool = False,
    n_clusters: int | None = None,
    seed: int | None = None,
    embedding_model: str | None = None,
    visible_to: list[str] | None = None,
    model: str = "",
    timeout: int = 300,
    parallel: int = 0,
    db_path: str = DEFAULT_DB,
) -> dict:
    """Export beliefs as interlinked markdown wiki pages grouped by topic or cluster.

    Pages an earlier build wrote into output_dir and this build does not
    write are removed; other files in output_dir are left alone (see
    build_wiki.write_pages). A build that finds no beliefs writes only
    the index and removes nothing.

    Returns: {"output_dir": str, "pages": int, "total_nodes": int,
              "removed": list[str], "kept": list[str],
              "overwritten": list[str], "left": list[str]}
    """
    from .build_wiki import _assign_topics, build_wiki as _build_wiki, write_pages

    nodes_result = list_nodes(status=status, visible_to=visible_to, db_path=db_path)
    node_ids = [n["id"] for n in nodes_result["nodes"]]

    if not node_ids:
        cleanup = write_pages(
            output_dir, {"index.md": "# Belief Wiki\n\n*No beliefs found.*\n"},
            remove_stale=False)
        return {"output_dir": output_dir, "pages": 0, "total_nodes": 0, **cleanup}

    node_details = {}
    for nid in node_ids:
        try:
            node_details[nid] = show_node(nid, visible_to=visible_to, db_path=db_path)
        except (KeyError, PermissionError):
            pass

    if cluster:
        cluster_result = list_clusters(
            status=status or "",
            n_clusters=n_clusters,
            seed=seed,
            embedding_model=embedding_model,
            visible_to=visible_to,
            db_path=db_path,
        )
        groups = {}
        for c in cluster_result["clusters"]:
            ids_in_cluster = [b["id"] for b in c["beliefs"]]
            word_counts: dict[str, int] = {}
            for nid in ids_in_cluster:
                for word in re.split(r'[-._:]', nid):
                    if word and len(word) > 2 and word not in _TOPIC_STOP_WORDS:
                        word_counts[word] = word_counts.get(word, 0) + 1
            label = max(word_counts, key=word_counts.get) if word_counts else f"cluster-{c['id']}"
            if label in groups:
                label = f"{label}-{c['id']}"
            groups[label] = ids_in_cluster
    else:
        topics_result = topics(limit=max_topics, db_path=db_path)
        groups = _assign_topics(node_ids, topics_result["topics"])

    from .build_wiki import _used_by
    with _with_network(db_path) as net:
        truth = {nid: node.truth_value for nid, node in net.nodes.items()}
        hidden = set() if visible_to is None else {
            nid for nid, node in net.nodes.items() if not _is_visible(node, visible_to)
        }
        for nid, detail in node_details.items():
            detail["used_by"] = _used_by(nid, net.nodes, hidden)

    return _build_wiki(node_details, groups, output_dir,
                       model=model, timeout=timeout, parallel=parallel,
                       truth=truth, hidden=hidden)


def list_gated(
    visible_to: list[str] | None = None,
    db_path: str = DEFAULT_DB,
    pg_conninfo=None, domain_id=None,
) -> dict:
    """Find OUT nodes blocked by IN outlist nodes (active gates).

    Returns: {"blockers": {blocker_id: {"text": str, "gated": [{"id": str, "text": str}]}},
              "gated_count": int, "blocker_count": int}
    """
    if pg_conninfo:
        return _pg_dispatch(pg_conninfo, domain_id, "list_gated",
                            visible_to=visible_to)
    with _with_network(db_path) as net:
        blockers: dict[str, dict] = {}
        for nid, node in sorted(net.nodes.items()):
            if node.truth_value != "OUT":
                continue
            if node.metadata.get("superseded_by"):
                continue
            if visible_to is not None and not _is_visible(node, visible_to):
                continue
            for j in node.justifications:
                for outlist_id in j.outlist:
                    if outlist_id not in net.nodes:
                        continue
                    out_node = net.nodes[outlist_id]
                    if out_node.truth_value != "IN":
                        continue
                    if outlist_id not in blockers:
                        blockers[outlist_id] = {
                            "text": out_node.text,
                            "gated": [],
                        }
                    if not any(g["id"] == nid for g in blockers[outlist_id]["gated"]):
                        blockers[outlist_id]["gated"].append({
                            "id": nid,
                            "text": node.text,
                        })
        gated_count = sum(len(b["gated"]) for b in blockers.values())
        return {"blockers": blockers, "gated_count": gated_count, "blocker_count": len(blockers)}


def list_nogoods(
    db_path: str = DEFAULT_DB, pg_conninfo=None, domain_id=None
) -> list[dict]:
    """List all recorded nogoods.

    Returns: list of {"id": str, "nodes": list[str], "discovered": str, "resolution": str}
    """
    if pg_conninfo:
        return _pg_dispatch(pg_conninfo, domain_id, "list_nogoods")
    with _with_network(db_path) as net:
        return [
            {
                "id": ng.id,
                "nodes": ng.nodes,
                "discovered": ng.discovered,
                "resolution": ng.resolution,
            }
            for ng in net.nogoods
        ]


def _compute_sync_diff(db_nodes, disk_nodes):
    """Compare db nodes against disk nodes, return structured diff."""
    all_ids = set(disk_nodes.keys()) | set(db_nodes.keys())
    only_in_db = []
    only_in_file = []
    changed = []

    for nid in sorted(all_ids):
        in_db = nid in db_nodes
        in_file = nid in disk_nodes
        if in_db and not in_file:
            only_in_db.append(nid)
        elif in_file and not in_db:
            only_in_file.append(nid)
        elif in_db and in_file:
            db_node = db_nodes[nid]
            file_node = disk_nodes[nid]
            if "retracted" not in file_node:
                # A file exported before the retraction mark was: the
                # retraction time it holds stands for the mark.
                db_node = {k: v for k, v in db_node.items() if k != "retracted"}
            if db_node.get("text") != file_node.get("text"):
                changed.append((nid, "text"))
            elif db_node.get("truth_value") != file_node.get("truth_value"):
                changed.append((nid, "truth_value"))
            elif db_node.get("metadata") != file_node.get("metadata"):
                changed.append((nid, "metadata"))
            elif json.dumps(db_node, sort_keys=True) != json.dumps(
                file_node, sort_keys=True
            ):
                changed.append((nid, "other"))

    return only_in_db, only_in_file, changed


def sync_status(
    network_file: str,
    db_path: str = DEFAULT_DB,
    pg_conninfo=None, domain_id=None,
) -> dict:
    """Compare reasons.db against a network.json file.

    Returns: {"in_sync": bool, "new_in_db": list, "only_in_file": list, "changed": list}
    """
    disk_data = json.loads(Path(network_file).read_text(encoding="utf-8"))
    disk_nodes = disk_data.get("nodes", {})

    db_data = export_network(db_path=db_path, pg_conninfo=pg_conninfo, domain_id=domain_id)
    db_nodes = db_data.get("nodes", {})

    only_in_db, only_in_file, changed = _compute_sync_diff(db_nodes, disk_nodes)

    return {
        "in_sync": not only_in_db and not only_in_file and not changed,
        "new_in_db": [{"id": nid, "text": db_nodes[nid].get("text", "")} for nid in only_in_db],
        "only_in_file": [{"id": nid, "text": disk_nodes[nid].get("text", "")} for nid in only_in_file],
        "changed": [{"id": nid, "field": field} for nid, field in changed],
    }


def merge_networks(
    theirs_file: str,
    strategy: str = "interactive",
    dry_run: bool = False,
    db_path: str = DEFAULT_DB,
    pg_conninfo=None,
    domain_id=None,
) -> dict:
    """Merge a remote network.json into the local reasons.db.

    Three-phase merge:
      1. Trivial: beliefs only on one side are added/kept automatically.
      2. Conflict detection: beliefs on both sides that differ.
      3. Conflict resolution: per --strategy flag.

    Strategies:
      ours        - keep local version for all conflicts
      theirs      - keep remote version for all conflicts
      newest      - compare updated_at timestamps, keep newer
      interactive - print each conflict, return them for caller to resolve

    Returns: {"added": int, "only_ours": int, "conflicts": int, "resolved": int,
              "kept_ours": int, "kept_theirs": int, "conflict_details": list[dict],
              "value_differs": list[dict]}
    value_differs lists each node taken from theirs whose value here
    differs from the exported one: {"id", "exported", "value", "added"}.
    """
    valid_strategies = ("ours", "theirs", "newest", "interactive")
    if strategy not in valid_strategies:
        raise ValueError(
            f"Unknown strategy {strategy!r}, must be one of {valid_strategies}"
        )

    theirs_path = Path(theirs_file)
    if not theirs_path.exists():
        raise FileNotFoundError(f"File not found: {theirs_file}")

    theirs_data = json.loads(theirs_path.read_text())
    theirs_nodes = theirs_data.get("nodes", {})

    if pg_conninfo:
        raise NotImplementedError("merge is not yet supported with PostgreSQL backend")

    in_main_file = None if dry_run else _carry_level(theirs_data, db_path)

    with _with_network(db_path, write=not dry_run) as net:
        ours_nodes = {
            nid: {
                "text": n.text,
                "truth_value": n.truth_value,
                "supporting_justification": n.supporting_justification,
                "justifications": [
                    {
                        "type": j.type,
                        "antecedents": j.antecedents,
                        "outlist": j.outlist,
                        "label": j.label,
                        "content_hash": j.content_hash,
                    }
                    for j in n.justifications
                ],
                "source": n.source,
                "source_url": n.source_url,
                "source_hash": n.source_hash,
                "text_hash": n.text_hash,
                "date": n.date,
                "metadata": {
                    k: v for k, v in n.metadata.items() if not k.startswith("_")
                },
                "created_at": n.created_at,
                "updated_at": n.updated_at,
                "reviewed_at": n.reviewed_at,
                "verified_at": n.verified_at,
                "retracted_at": n.retracted_at,
            }
            for nid, n in net.nodes.items()
        }

        all_ids = set(ours_nodes.keys()) | set(theirs_nodes.keys())
        only_ours = []
        only_theirs = []
        conflicts = []

        for nid in sorted(all_ids):
            in_ours = nid in ours_nodes
            in_theirs = nid in theirs_nodes
            if in_ours and not in_theirs:
                only_ours.append(nid)
            elif in_theirs and not in_ours:
                only_theirs.append(nid)
            elif in_ours and in_theirs:
                ours_n = ours_nodes[nid]
                theirs_n = theirs_nodes[nid]
                diffs = []
                if ours_n.get("text") != theirs_n.get("text"):
                    diffs.append("text")
                if ours_n.get("truth_value") != theirs_n.get("truth_value"):
                    diffs.append("truth_value")
                if _without_link_hashes(ours_n.get("justifications")) != \
                        _without_link_hashes(theirs_n.get("justifications")):
                    diffs.append("justifications")
                if ours_n.get("metadata") != theirs_n.get("metadata"):
                    diffs.append("metadata")
                if diffs:
                    conflicts.append({
                        "id": nid,
                        "fields": diffs,
                        "ours": ours_n,
                        "theirs": theirs_n,
                    })

        added = 0
        resolved = 0
        kept_ours = 0
        kept_theirs = 0

        resolution_decisions = []
        value_differs: list[dict] = []
        for conflict in conflicts:
            if strategy == "ours":
                resolution_decisions.append((conflict, False))
                kept_ours += 1
                resolved += 1
            elif strategy == "theirs":
                resolution_decisions.append((conflict, True))
                kept_theirs += 1
                resolved += 1
            elif strategy == "newest":
                ours_ts = conflict["ours"].get("updated_at", "")
                theirs_ts = conflict["theirs"].get("updated_at", "")
                if theirs_ts > ours_ts:
                    resolution_decisions.append((conflict, True))
                    kept_theirs += 1
                else:
                    resolution_decisions.append((conflict, False))
                    kept_ours += 1
                resolved += 1
            elif strategy == "interactive":
                resolution_decisions.append((conflict, None))

        if not dry_run:
            # Nodes taken from theirs, with the value theirs exported.
            taken: dict[str, str] = {}
            only_theirs_set = set(only_theirs)
            # Phase 1: add beliefs only in theirs (topological sort)
            remaining = {nid: theirs_nodes[nid] for nid in only_theirs}
            existing_ids = set(net.nodes.keys())
            max_passes = len(remaining) + 1
            for _ in range(max_passes):
                if not remaining:
                    break
                next_remaining = {}
                for nid, ndata in remaining.items():
                    all_deps = set()
                    for j in ndata.get("justifications", []):
                        all_deps.update(j.get("antecedents", []))
                        all_deps.update(j.get("outlist", []))
                    deps_in_theirs = {d for d in all_deps if d in theirs_nodes}
                    if all(d in existing_ids for d in deps_in_theirs):
                        _merge_add_node(net, nid, ndata)
                        taken[nid] = ndata.get("truth_value", "IN")
                        existing_ids.add(nid)
                        added += 1
                    else:
                        next_remaining[nid] = ndata
                if len(next_remaining) == len(remaining):
                    for nid, ndata in next_remaining.items():
                        _merge_add_node(net, nid, ndata)
                        taken[nid] = ndata.get("truth_value", "IN")
                        existing_ids.add(nid)
                        added += 1
                    break
                remaining = next_remaining

            restamp = []
            # Phase 3: apply conflict resolutions
            for conflict, use_theirs in resolution_decisions:
                if not use_theirs:
                    continue
                nid = conflict["id"]
                ndata = conflict["theirs"]
                existing = net.nodes[nid]
                existing.text = ndata.get("text", existing.text)
                jlist = ndata.get("justifications", [])
                replaced = existing.justifications
                existing.justifications = [
                    Justification(
                        type=j["type"],
                        antecedents=j.get("antecedents", []),
                        outlist=j.get("outlist", []),
                        label=j.get("label", ""),
                        content_hash=j.get("content_hash", ""),
                        link_hashes=dict(j.get("link_hashes") or {}),
                    )
                    for j in jlist
                ]
                # Per link, theirs' and ours' fingerprints are weighed by
                # Network._flagging_first (one that flags wins); links neither
                # side stamped are stamped after every text change of this
                # merge is applied, so id order does not matter.
                net._carry_links(replaced, existing.justifications)
                restamp.append(nid)
                for field in (
                    "source", "source_url", "source_hash", "text_hash",
                    "date", "updated_at", "reviewed_at", "verified_at",
                ):
                    val = ndata.get(field, "")
                    if val:
                        setattr(existing, field, val)
                ours_retracted_at = existing.retracted_at
                existing.metadata = {
                    k: v for k, v in (ndata.get("metadata") or {}).items()
                    if not k.startswith("_")
                }
                # The retraction follows theirs, the mark with its time.
                if _exported_retraction(ndata):
                    existing.metadata["_retracted"] = True
                    existing.retracted_at = (ndata.get("retracted_at") or ours_retracted_at
                                             or datetime.now(timezone.utc).isoformat(
                                                 timespec="seconds"))
                else:
                    existing.retracted_at = ""
                # An index into the replaced list; labelling below sets it.
                existing.supporting_justification = None
                taken[nid] = ndata.get("truth_value", "IN")

            if taken:
                _settle_taken(net, taken)
            # The value a node takes here can differ from the one theirs
            # exported, where its justifications give another in this store.
            for nid, exported in sorted(taken.items()):
                reached = net.nodes[nid].truth_value
                if exported in ("IN", "OUT") and reached != exported:
                    value_differs.append({"id": nid, "exported": exported,
                                          "value": reached, "added": nid in only_theirs})
            # Links neither side stamped, of replaced lists and of added
            # nodes, are stamped now that every text of this merge is in
            # place: a first stamp, which never replaces a fingerprint.
            net.stamp_links(restamp + [nid for nid in taken if nid in only_theirs_set])

        conflict_details = [
            {
                "id": c["id"],
                "fields": c["fields"],
                "ours_text": c["ours"].get("text", "")[:80],
                "theirs_text": c["theirs"].get("text", "")[:80],
                "ours_truth": c["ours"].get("truth_value", ""),
                "theirs_truth": c["theirs"].get("truth_value", ""),
                "ours_updated": c["ours"].get("updated_at", ""),
                "theirs_updated": c["theirs"].get("updated_at", ""),
            }
            for c in conflicts
        ]

        result = {
            "only_ours": len(only_ours),
            "added": added if not dry_run else len(only_theirs),
            "conflicts": len(conflicts),
            "resolved": resolved,
            "kept_ours": kept_ours,
            "kept_theirs": kept_theirs,
            "conflict_details": conflict_details,
            "value_differs": value_differs,
        }
        if in_main_file is not None:
            result["model_calls_in_main_file"] = in_main_file
        return result


def _without_link_hashes(justifications):
    """Justification dicts minus link fingerprints, for merge comparison.

    Fingerprints are review state: two stores that reviewed a link at
    different times, or an export written before fingerprints existed,
    are not in structural conflict.
    """
    return [
        {k: v for k, v in j.items() if k != "link_hashes"}
        for j in justifications or []
    ]


def _merge_add_node(net, nid, ndata):
    """Add a node from theirs data during merge.

    Link fingerprints theirs did not record are left missing here and
    taken by merge_networks once every added node exists and every text
    change of the merge is applied, as import_json does after its nodes.
    """
    justifications = None
    jlist = ndata.get("justifications", [])
    if jlist:
        justifications = [
            Justification(
                type=j["type"],
                antecedents=j.get("antecedents", []),
                outlist=j.get("outlist", []),
                label=j.get("label", ""),
                content_hash=j.get("content_hash", ""),
                link_hashes=dict(j.get("link_hashes") or {}),
            )
            for j in jlist
        ]
    node = net.add_node(
        id=nid,
        text=ndata.get("text", ""),
        justifications=justifications,
        source=ndata.get("source", ""),
        source_url=ndata.get("source_url", ""),
        source_hash=ndata.get("source_hash", ""),
        date=ndata.get("date", ""),
        metadata={k: v for k, v in (ndata.get("metadata") or {}).items()
                  if not k.startswith("_")},
        created_at=ndata.get("created_at", ""),
        updated_at=ndata.get("updated_at", ""),
        # A link theirs did not stamp is stamped when the merge is done,
        # against the text its target has then (merge_networks).
        stamp=False,
    )
    # The retraction follows theirs, the mark with its time and the token
    # theirs holds for it (as _restore_retraction keeps it on import); the
    # value is settled with every other node taken from theirs
    # (_settle_taken).
    retracted = _exported_retraction(ndata)
    if retracted:
        net.retract(nid, token=(ndata.get("metadata") or {}).get("retract_token", ""))
    node.reviewed_at = ndata.get("reviewed_at", "")
    node.verified_at = ndata.get("verified_at", "")
    node.retracted_at = (ndata.get("retracted_at") or node.retracted_at) if retracted else ""
    node.updated_at = ndata.get("updated_at", "")


def _settle_taken(net, taken: dict[str, str]) -> None:
    """Label the nodes a merge took from theirs, and what rests on them.

    taken maps each such node to the value theirs exported. A retracted
    node is OUT and a premise that is not retracted IN; a derived node
    starts from the exported value and takes the value its justifications
    give in the merged store, so where they admit more than one labelling
    (a cycle) the exported one is kept when it is consistent. A node whose
    justification list was replaced is labelled even where its value does
    not change, and so is every node resting on it.
    """
    net._rebuild_dependents()
    for nid, exported in taken.items():
        node = net.nodes[nid]
        if node.metadata.get("_retracted"):
            node.truth_value = "OUT"
            node.supporting_justification = None
        elif not node.justifications:
            node.truth_value = "IN"
        elif exported in ("IN", "OUT"):
            node.truth_value = exported
    net._relabel(sorted(taken), {})


@refuses_model_calls(when=lambda a: bool(a["model"]))
def report_gated(
    visible_to: list[str] | None = None,
    model: str = "",
    timeout: int = 300,
    db_path: str = DEFAULT_DB,
    pg_conninfo=None, domain_id=None,
) -> dict:
    """Generate a problems/open-issues report from gated beliefs.

    Returns: {"report": str, "blocker_count": int, "gated_count": int,
              "retracted_count": int}
    """
    from .report_gated import report_gated as _report_gated

    backend = dict(db_path=db_path, pg_conninfo=pg_conninfo,
                   domain_id=domain_id)
    vis = dict(visible_to=visible_to)

    in_nodes = list_nodes(status="IN", **vis, **backend)
    out_nodes = list_nodes(status="OUT", **vis, **backend)
    in_count = in_nodes["count"]
    out_count = out_nodes["count"]

    out_premises = list_nodes(status="OUT", premises_only=True, **vis,
                              **backend)
    retracted = []
    for node in out_premises["nodes"]:
        detail = show_node(node["id"], **vis, **backend)
        reason = detail.get("metadata", {}).get("retract_reason")
        if reason:
            retracted.append({
                "id": node["id"],
                "text": node["text"],
                "retract_reason": reason,
                "dependent_count": node["dependent_count"],
            })

    gated_data = list_gated(**vis, **backend)

    blocker_details = {}
    for bid in gated_data.get("blockers", {}):
        try:
            detail = show_node(bid, **vis, **backend)
        except (KeyError, PermissionError):
            detail = {}
        blocker_details[bid] = {
            "dependent_count": len(detail.get("dependents", [])),
        }

    report = _report_gated(
        gated_data, retracted, blocker_details,
        in_count, out_count, model=model, timeout=timeout,
    )
    return {
        "report": report,
        "blocker_count": gated_data["blocker_count"],
        "gated_count": gated_data["gated_count"],
        "retracted_count": len(retracted),
    }


@refuses_model_calls(when=lambda a: bool(a["model"]))
def report_belief(
    node_id: str,
    sources_db: str | None = None,
    model: str = "",
    timeout: int = 300,
    db_path: str = DEFAULT_DB,
    pg_conninfo=None, domain_id=None,
) -> dict:
    """Generate an evidence report tracing a belief to its root premises.

    Returns: {"report": str, "premise_count": int}
    """
    from .report_belief import report_belief as _report_belief

    backend = dict(db_path=db_path, pg_conninfo=pg_conninfo,
                   domain_id=domain_id)

    node_detail = show_node(node_id, **backend)
    explain_data = explain_node(node_id, **backend)
    trace_data = trace_assumptions(node_id, **backend)

    premises_data = []
    for pid in trace_data["premises"]:
        try:
            detail = show_node(pid, **backend)
            premises_data.append({
                "id": pid,
                "text": detail.get("text", ""),
                "truth_value": detail.get("truth_value", ""),
                "source": detail.get("source", ""),
            })
        except (KeyError, PermissionError):
            premises_data.append({"id": pid, "text": "", "truth_value": "UNKNOWN", "source": ""})

    source_chunks = {}
    if sources_db:
        from .ask import search_source_chunks
        for pd in premises_data:
            if pd["text"]:
                try:
                    chunks = search_source_chunks(pd["text"], sources_db, top_k=3)
                    source_chunks[pd["id"]] = chunks
                except Exception:
                    source_chunks[pd["id"]] = []

    report = _report_belief(
        node_id, node_detail, explain_data["steps"], premises_data,
        source_chunks, model=model, timeout=timeout,
    )
    return {
        "report": report,
        "premise_count": len(premises_data),
    }


@refuses_model_calls(when=lambda a: not a["dry_run"])
def verify_belief(
    node_id: str,
    trace: bool = False,
    retract: bool = False,
    dry_run: bool = False,
    model: str = "claude",
    timeout: int = 120,
    db_path: str = DEFAULT_DB,
    pg_conninfo=None, domain_id=None,
) -> dict:
    """Verify a belief against its source documents.

    If trace=True and the belief is derived, traces to leaf premises and
    verifies each one.  Stamps verified_at on CONFIRMED beliefs.  If
    retract=True, retracts STALE beliefs.

    Returns: {"results": dict[id, verdict_dict], "verified": list[str],
              "stale": list[str], "beliefs_checked": list[dict],
              "is_derived": bool, "dry_run": bool}
    """
    from .verify import read_source, verify_beliefs
    from datetime import datetime, timezone

    backend = dict(db_path=db_path, pg_conninfo=pg_conninfo,
                   domain_id=domain_id)

    detail = show_node(node_id, **backend)
    has_justifications = bool(detail.get("justifications"))

    if has_justifications and trace:
        trace_data = trace_assumptions(node_id, **backend)
        premise_ids = trace_data["premises"]
        beliefs_to_check = []
        seen = set()
        for pid in premise_ids:
            if pid in seen:
                continue
            seen.add(pid)
            try:
                pd = show_node(pid, **backend)
                beliefs_to_check.append({
                    "id": pid,
                    "text": pd.get("text", ""),
                    "truth_value": pd.get("truth_value", ""),
                    "source": pd.get("source", ""),
                    "source_url": pd.get("source_url", ""),
                })
            except (KeyError, PermissionError):
                beliefs_to_check.append({
                    "id": pid, "text": "", "truth_value": "UNKNOWN",
                    "source": "", "source_url": "",
                })
    else:
        beliefs_to_check = [{
            "id": node_id,
            "text": detail.get("text", ""),
            "truth_value": detail.get("truth_value", ""),
            "source": detail.get("source", ""),
            "source_url": detail.get("source_url", ""),
        }]

    beliefs_with_sources = []
    for b in beliefs_to_check:
        source_content = read_source(b["source"], db_path=db_path) if b["source"] else None
        beliefs_with_sources.append((b, source_content))

    if dry_run:
        return {
            "results": {},
            "verified": [],
            "stale": [],
            "beliefs_checked": beliefs_to_check,
            "is_derived": has_justifications,
            "dry_run": True,
        }

    verdicts = verify_beliefs(beliefs_with_sources, model=model, timeout=timeout)

    verified = []
    stale = []
    retract_failed = []
    stamp_failed = []
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    for b, _ in beliefs_with_sources:
        bid = b["id"]
        verdict = verdicts.get(bid, {})
        v = verdict.get("verdict", "INCONCLUSIVE")

        if v == "CONFIRMED":
            verified.append(bid)
        elif v == "STALE":
            stale.append(bid)
            if retract:
                try:
                    reason = verdict.get("reason", "stale per verify")
                    retract_node(bid, reason=f"verify: {reason}", **backend)
                except Exception:
                    retract_failed.append(bid)

    if not pg_conninfo and verified:
        try:
            with _with_network(db_path, write=True) as net:
                for bid in verified:
                    if bid in net.nodes:
                        net.nodes[bid].verified_at = now
                        net.nodes[bid].updated_at = now
                    else:
                        stamp_failed.append(bid)
        except Exception:
            stamp_failed = list(verified)

    result = {
        "results": verdicts,
        "verified": verified,
        "stale": stale,
        "beliefs_checked": beliefs_to_check,
        "is_derived": has_justifications,
        "dry_run": False,
    }
    if retract_failed:
        result["retract_failed"] = retract_failed
    if stamp_failed:
        result["stamp_failed"] = stamp_failed
    return result


NEGATIVE_BATCH_SIZE = 50

NEGATIVE_TERMS = [
    'bug', 'defect', 'missing', 'fail', 'error', 'broken', 'incorrect',
    'wrong', 'risk', 'gap', 'lack', 'vulnerable', 'insecure', 'stale',
    'outdated', 'deprecated', 'fragile', 'brittle', 'hack', 'workaround',
    'technical debt', 'tech debt', 'not implemented', 'unimplemented',
    'incomplete', 'inconsistent', 'unclear', 'confusing', 'problem',
    'known issue', 'security issue', 'concern', 'warning', 'danger',
    'threat', 'weakness', 'limitation', 'constraint', 'bottleneck',
    'blocker', 'obstacle', 'undermines', 'concentrated',
    'single point of failure', 'no tests', 'untested', 'not tested',
    'hard-coded', 'hardcoded', 'tight coupling', 'tightly coupled',
    'monolithic', 'legacy', 'unmaintained',
    'blocked', 'blocking', 'deferred', 'stalled', 'unresolved',
    'disabled', 'skipped',
    'sole', 'empty', 'placeholder', 'regression', 'corrupted',
    'orphaned', 'zombie',
    'absent', 'absence', 'invisible', 'silent', 'hollow', 'vacuum',
    'debt', 'overhead', 'degradation', 'deficit', 'friction',
    'undocumented', 'unverified',
    'dysfunction', 'opacity', 'opaque', 'isolated', 'permanently',
]

NEGATIVE_CLASSIFY_PROMPT = """\
You are classifying beliefs from a Truth Maintenance System.
Each belief below passed a keyword filter for negative terms.
Identify which are GENUINELY NEGATIVE — they assert something is
a problem, defect, risk, gap, limitation, or concern.

EXCLUDE beliefs that merely DESCRIBE error handling, failure modes,
or warning mechanisms as part of normal system behavior.

Return ONLY a JSON array of the IDs of genuinely negative beliefs.
Example: ["belief-1", "belief-3"]
If none are genuinely negative, return: []

## Candidates

{candidates}"""


@refuses_model_calls(when=lambda a: not a["skip_llm"])
def list_negative(
    visible_to: list[str] | None = None,
    model: str = "claude",
    skip_llm: bool = False,
    db_path: str = DEFAULT_DB,
    pg_conninfo=None, domain_id=None,
) -> dict:
    """Find IN beliefs that describe problems, defects, or risks.

    Uses keyword pre-filtering then LLM classification.
    With skip_llm=True, returns keyword-filtered candidates directly.

    Returns: {"negative": [{"id": str, "text": str}, ...],
              "count": int, "candidates": int, "total": int}
    """
    if pg_conninfo:
        return _pg_dispatch(pg_conninfo, domain_id, "list_negative",
                            visible_to=visible_to, model=model,
                            skip_llm=skip_llm)

    with _with_network(db_path) as net:
        in_nodes = []
        for nid, node in sorted(net.nodes.items()):
            if node.truth_value != "IN":
                continue
            if visible_to is not None and not _is_visible(node, visible_to):
                continue
            in_nodes.append((nid, node.text))

        total = len(in_nodes)
        empty = {"negative": [], "count": 0, "candidates": 0, "total": total}

        if not in_nodes:
            return empty

        candidates = []
        for nid, text in in_nodes:
            text_lower = text.lower()
            if any(term in text_lower for term in NEGATIVE_TERMS):
                candidates.append((nid, text))

        if not candidates:
            return empty

        if skip_llm:
            return {
                "negative": [{"id": nid, "text": text} for nid, text in candidates],
                "count": len(candidates),
                "candidates": len(candidates),
                "total": total,
            }

        from .llm import invoke_model

        negative_ids = set()
        total_batches = (len(candidates) + NEGATIVE_BATCH_SIZE - 1) // NEGATIVE_BATCH_SIZE
        for i in range(0, len(candidates), NEGATIVE_BATCH_SIZE):
            batch = candidates[i:i + NEGATIVE_BATCH_SIZE]
            lines = [f"- [{nid}] `{text}`" for nid, text in batch]
            prompt = NEGATIVE_CLASSIFY_PROMPT.format(candidates="\n".join(lines))

            batch_num = i // NEGATIVE_BATCH_SIZE + 1
            print(f"  Classifying batch {batch_num}/{total_batches} "
                  f"({len(batch)} candidates)...", file=sys.stderr)

            response = invoke_model(prompt, model=model)

            for match in re.finditer(r"\[.*?\]", response, re.DOTALL):
                try:
                    ids = json.loads(match.group())
                    if isinstance(ids, list):
                        negative_ids.update(ids)
                        break
                except json.JSONDecodeError:
                    continue

        candidate_map = {nid: text for nid, text in candidates}
        negative = [
            {"id": nid, "text": candidate_map[nid]}
            for nid in negative_ids
            if nid in candidate_map
        ]
        negative.sort(key=lambda x: x["id"])

        return {
            "negative": negative,
            "count": len(negative),
            "candidates": len(candidates),
            "total": total,
        }


def _classify_review_result(result: dict) -> str:
    if not result.get("valid", True):
        return "invalid"
    if not result.get("sufficient", True):
        return "insufficient"
    if not result.get("necessary", True):
        return "unnecessary"
    return "pass"


@refuses_model_calls()
def review_beliefs(
    belief_ids: list[str] | None = None,
    model: str = "claude",
    timeout: int = 300,
    min_depth: int | None = None,
    depends_on: str | None = None,
    namespace: str | None = None,
    sample: int | None = None,
    visible_to: list[str] | None = None,
    dry_run: bool = False,
    on_batch: Callable | None = None,
    include_out: bool = False,
    db_path: str = DEFAULT_DB,
) -> dict:
    """Review derived beliefs for validity, sufficiency, and necessity.

    Uses an LLM to evaluate whether each derived belief's reasoning
    from antecedents to conclusion is sound. Sets reviewed_at and updated_at
    timestamps and writes review_result metadata to each reviewed node
    (unless dry_run=True).

    Returns: {"results": [...], "reviewed": int, "invalid": int,
              "insufficient": int, "unnecessary": int, "total_derived": int}
    """
    from .derive import _get_depth
    from .review import review_beliefs as _review

    result = export_network(db_path=db_path)
    nodes = result.get("nodes", {})

    all_derived = {
        k: v for k, v in nodes.items()
        if v.get("truth_value") == "IN"
        and v.get("justifications")
        and len(v["justifications"]) > 0
    }
    total_derived = len(all_derived)

    if include_out:
        candidates = {
            k: v for k, v in nodes.items()
            if v.get("justifications")
            and len(v["justifications"]) > 0
        }
    else:
        candidates = dict(all_derived)

    if belief_ids:
        candidates = {k: v for k, v in candidates.items() if k in belief_ids}

    if visible_to is not None:
        tags = set(visible_to)
        candidates = {
            k: v for k, v in candidates.items()
            if not v.get("metadata", {}).get("access_tags")
            or all(t in tags for t in v["metadata"]["access_tags"])
        }

    if min_depth is not None:
        memo = {}
        candidates = {
            k: v for k, v in candidates.items()
            if _get_depth(k, nodes, all_derived, memo) >= min_depth
        }

    if depends_on:
        candidates = {
            k: v for k, v in candidates.items()
            if any(
                depends_on in j.get("antecedents", [])
                for j in v.get("justifications", [])
            )
        }

    if namespace is not None:
        if namespace == "":
            candidates = {k: v for k, v in candidates.items() if ":" not in k}
        else:
            candidates = {
                k: v for k, v in candidates.items()
                if k.startswith(f"{namespace}:")
            }

    if sample is not None and len(candidates) > sample:
        import random
        sampled_keys = random.sample(sorted(candidates.keys()), sample)
        candidates = {k: candidates[k] for k in sampled_keys}

    review_ids = sorted(candidates.keys())
    results = _review(nodes, belief_ids=review_ids, model=model, timeout=timeout,
                      on_batch=on_batch)

    now = datetime.now(timezone.utc).isoformat(timespec="seconds")

    if not dry_run and results:
        result_map = {r["id"]: r for r in results}
        with _with_network(db_path, write=True) as net:
            for nid in review_ids:
                if nid in net.nodes and nid in result_map:
                    net.nodes[nid].reviewed_at = now
                    net.nodes[nid].updated_at = now
                    net.nodes[nid].metadata["review_result"] = _classify_review_result(result_map[nid])

    invalid = sum(1 for r in results if not r.get("valid", True))
    insufficient = sum(1 for r in results if not r.get("sufficient", True))
    unnecessary = sum(1 for r in results if not r.get("necessary", True))

    return {
        "results": results,
        "reviewed": len(review_ids),
        "invalid": invalid,
        "insufficient": insufficient,
        "unnecessary": unnecessary,
        "total_derived": total_derived,
        "timestamp": now,
    }


@refuses_model_calls()
def review_justifications(
    belief_ids: list[str] | None = None,
    model: str = "claude",
    timeout: int = 300,
    min_antecedents: int = 2,
    on_batch: Callable | None = None,
    parallel: int = 0,
    db_path: str = DEFAULT_DB,
) -> dict:
    """Review SL justifications for ALL vs ANY misclassification.

    Uses an LLM to evaluate whether each multi-antecedent SL justification
    should be conjunctive (ALL) or disjunctive (ANY). Read-only — does not
    modify the database.

    Returns: {"results": [...], "reviewed": int, "convert_any": int,
              "convert_mixed": int, "keep_all": int, "total_candidates": int}
    """
    from .review_justifications import (
        review_justifications as _review,
        _has_multi_antecedent_sl,
    )

    result = export_network(db_path=db_path)
    nodes = result.get("nodes", {})

    candidates = {
        nid: node for nid, node in nodes.items()
        if node.get("truth_value") == "IN"
        and _has_multi_antecedent_sl(node, min_antecedents)
    }
    if belief_ids:
        candidates = {k: v for k, v in candidates.items() if k in belief_ids}
    total_candidates = len(candidates)

    results = _review(nodes, belief_ids=belief_ids, model=model, timeout=timeout,
                      min_antecedents=min_antecedents, on_batch=on_batch,
                      parallel=parallel)

    convert_any = sum(1 for r in results if r.get("classification") == "ANY")
    convert_mixed = sum(1 for r in results if r.get("classification") == "MIXED")
    keep_all = sum(1 for r in results if r.get("classification") == "ALL")

    return {
        "results": results,
        "reviewed": len(results),
        "convert_any": convert_any,
        "convert_mixed": convert_mixed,
        "keep_all": keep_all,
        "total_candidates": total_candidates,
    }


@refuses_model_calls()
def review_premises(
    belief_ids: list[str] | None = None,
    model: str = "claude",
    timeout: int = 300,
    sample: int | None = None,
    visible_to: list[str] | None = None,
    dry_run: bool = False,
    on_batch: Callable | None = None,
    parallel: int = 0,
    db_path: str = DEFAULT_DB,
) -> dict:
    """Review premises against their source material for factual accuracy.

    Uses an LLM to evaluate whether each premise accurately reflects what
    its source document says. Writes last_premise_reviewed and
    premise_review_result metadata to each reviewed node (unless dry_run).

    Returns: {"results": [...], "reviewed": int, "inaccurate": int,
              "overgeneralized": int, "total_premises": int,
              "skipped_no_source": int}
    """
    import sys

    from .check_stale import resolve_source_path
    from .review_premises import review_premises as _review

    result = export_network(db_path=db_path)
    nodes = result.get("nodes", {})
    repos = result.get("repos", {})
    repos = {k: Path(v) if isinstance(v, str) else v for k, v in repos.items()}

    db_dir = Path(db_path).parent if db_path else None

    all_premises = {
        k: v for k, v in nodes.items()
        if v.get("truth_value") == "IN"
        and (not v.get("justifications") or len(v["justifications"]) == 0)
    }
    total_premises = len(all_premises)

    candidates = dict(all_premises)

    if belief_ids:
        candidates = {k: v for k, v in candidates.items() if k in belief_ids}

    if visible_to is not None:
        tags = set(visible_to)
        candidates = {
            k: v for k, v in candidates.items()
            if not v.get("metadata", {}).get("access_tags")
            or all(t in tags for t in v["metadata"]["access_tags"])
        }

    if sample is not None and len(candidates) > sample:
        import random
        sampled_keys = random.sample(sorted(candidates.keys()), sample)
        candidates = {k: candidates[k] for k in sampled_keys}

    source_contents = {}
    review_ids = []
    skipped = 0

    for nid in sorted(candidates.keys()):
        source = candidates[nid].get("source", "")
        if not source:
            skipped += 1
            continue
        if source not in source_contents:
            agent = candidates[nid].get("metadata", {}).get("agent")
            path = resolve_source_path(source, repos=repos, db_dir=db_dir, agent=agent)
            if path and path.exists():
                try:
                    source_contents[source] = path.read_text()
                except (OSError, UnicodeDecodeError):
                    skipped += 1
                    continue
            else:
                print(f"  SKIP {nid}: source not found: {source}", file=sys.stderr)
                skipped += 1
                continue
        review_ids.append(nid)

    results = _review(nodes, premise_ids=review_ids, source_contents=source_contents,
                      model=model, timeout=timeout, on_batch=on_batch,
                      parallel=parallel)

    now = datetime.now().isoformat(timespec="seconds")

    if not dry_run and results:
        result_map = {r["id"]: r for r in results}
        with _with_network(db_path, write=True) as net:
            for nid in review_ids:
                if nid in net.nodes and nid in result_map:
                    r = result_map[nid]
                    net.nodes[nid].metadata["last_premise_reviewed"] = now
                    if r.get("accurate", True) and r.get("well_scoped", True):
                        net.nodes[nid].metadata["premise_review_result"] = "pass"
                    elif not r.get("accurate", True):
                        net.nodes[nid].metadata["premise_review_result"] = r.get("error_type", "inaccurate")
                    else:
                        net.nodes[nid].metadata["premise_review_result"] = "overgeneralized"

    inaccurate = sum(1 for r in results if not r.get("accurate", True))
    overgeneralized = sum(1 for r in results
                         if r.get("accurate", True) and not r.get("well_scoped", True))

    return {
        "results": results,
        "reviewed": len(review_ids),
        "inaccurate": inaccurate,
        "overgeneralized": overgeneralized,
        "total_premises": total_premises,
        "skipped_no_source": skipped,
        "timestamp": now,
    }


@refuses_model_calls()
def repair_premises(
    review_file: str | None = None,
    belief_ids: list[str] | None = None,
    model: str = "claude",
    timeout: int = 300,
    dry_run: bool = False,
    parallel: int = 0,
    on_result: Callable | None = None,
    db_path: str = DEFAULT_DB,
) -> dict:
    """Repair inaccurate premises by rewriting from source or retracting.

    Takes review results (from review_file or by re-reviewing belief_ids)
    and either rewrites premises to match source material or retracts them.

    Returns: {"results": [...], "total_inaccurate": int, "rewritten": int,
              "retracted": int, "failed": int}
    """
    import sys
    from pathlib import Path

    from .check_stale import resolve_source_path
    from .repair_premises import repair_premises as _repair

    if review_file:
        import json as json_mod
        data = json_mod.loads(Path(review_file).read_text())
        review_results_list = data.get("results", [])
    elif belief_ids:
        review_result = review_premises(
            belief_ids=belief_ids, model=model, timeout=timeout,
            dry_run=True, db_path=db_path,
        )
        review_results_list = review_result.get("results", [])
    else:
        raise ValueError("Either review_file or belief_ids must be provided")

    inaccurate = [r for r in review_results_list if not r.get("accurate", True)]
    if not inaccurate:
        return {"results": [], "total_inaccurate": 0, "rewritten": 0,
                "retracted": 0, "failed": 0}

    review_map = {r["id"]: r for r in inaccurate}

    result = export_network(db_path=db_path)
    nodes = result.get("nodes", {})
    repos = result.get("repos", {})
    repos = {k: Path(v) if isinstance(v, str) else v for k, v in repos.items()}
    db_dir = Path(db_path).parent if db_path else None

    source_contents = {}
    repair_ids = []

    for nid in sorted(review_map.keys()):
        if nid not in nodes:
            continue
        source = nodes[nid].get("source", "")
        if not source:
            continue
        if source not in source_contents:
            agent = nodes[nid].get("metadata", {}).get("agent")
            path = resolve_source_path(source, repos=repos, db_dir=db_dir, agent=agent)
            if path and path.exists():
                try:
                    source_contents[source] = path.read_text()
                except (OSError, UnicodeDecodeError):
                    continue
            else:
                print(f"  SKIP {nid}: source not found: {source}", file=sys.stderr)
                continue
        repair_ids.append(nid)

    results = _repair(nodes, premise_ids=repair_ids, source_contents=source_contents,
                      review_results=review_map, model=model, timeout=timeout,
                      parallel=parallel, on_result=on_result)

    if not dry_run:
        for r in results:
            nid = r["id"]
            action = r.get("action")
            if action == "rewrite" and r.get("corrected_text"):
                try:
                    sup = supersede_with_text(nid, r["corrected_text"], db_path=db_path)
                    r["new_id"] = sup["new_id"]
                    set_metadata(sup["new_id"], "repair_action", "rewritten", db_path=db_path)
                except Exception as e:
                    print(f"  ERROR updating {nid}: {e}", file=sys.stderr)
                    r["action"] = "error"
            elif action == "retract":
                try:
                    retract_node(nid,
                                 reason=f"repair-premises: {r.get('rationale', 'inaccurate')}",
                                 db_path=db_path)
                    set_metadata(nid, "repair_action", "retracted", db_path=db_path)
                except Exception as e:
                    print(f"  ERROR retracting {nid}: {e}", file=sys.stderr)
                    r["action"] = "error"

    rewritten = sum(1 for r in results if r.get("action") == "rewrite")
    retracted = sum(1 for r in results if r.get("action") == "retract")
    failed = sum(1 for r in results if r.get("action") == "error")

    return {
        "results": results,
        "total_inaccurate": len(inaccurate),
        "rewritten": rewritten,
        "retracted": retracted,
        "failed": failed,
    }


@refuses_model_calls()
def propose_update(
    belief_ids: list[str] | None = None,
    model: str = "claude",
    timeout: int = 600,
    stale_only: bool = False,
    namespace: str | None = None,
    sample: int | None = None,
    on_batch: Callable | None = None,
    db_path: str = DEFAULT_DB,
) -> dict:
    """Propose structured updates or retractions for beliefs.

    Sends beliefs to an LLM for evaluation, classifying each by failure
    mode and update basis. Computes cascade impact for retract proposals.

    Returns: {"proposals": [...], "reviewed": int, "timestamp": str}
    """
    from .propose_update import propose_updates as _propose

    result = export_network(db_path=db_path)
    nodes = result.get("nodes", {})

    candidates = {
        k: v for k, v in nodes.items()
        if v.get("truth_value") == "IN"
    }

    if belief_ids:
        candidates = {k: v for k, v in candidates.items() if k in belief_ids}

    if stale_only:
        candidates = {
            k: v for k, v in candidates.items()
            if (v.get("metadata") or {}).get("stale_reason")
        }

    if namespace is not None:
        if namespace == "":
            candidates = {k: v for k, v in candidates.items() if ":" not in k}
        else:
            candidates = {
                k: v for k, v in candidates.items()
                if k.startswith(f"{namespace}:")
            }

    if sample is not None and len(candidates) > sample:
        import random
        sampled_keys = random.sample(sorted(candidates.keys()), sample)
        candidates = {k: candidates[k] for k in sampled_keys}

    review_ids = sorted(candidates.keys())

    # Enrich nodes with dependents (export_network doesn't include them)
    with _with_network(db_path) as net:
        for nid in nodes:
            if nid in net.nodes:
                nodes[nid]["dependents"] = sorted(net.nodes[nid].dependents)

    proposals = _propose(nodes, belief_ids=review_ids, model=model,
                         timeout=timeout, on_batch=on_batch)

    cascades = {}
    for p in proposals:
        if p["id"] not in nodes:
            continue
        try:
            cascades[p["id"]] = what_if_retract(p["id"], db_path=db_path)
        except KeyError:
            pass

    now = datetime.now().isoformat(timespec="seconds")
    return {
        "proposals": proposals,
        "cascades": cascades,
        "reviewed": len(review_ids),
        "timestamp": now,
    }


def store_llm_proposals(
    llm_result: dict,
    proposer: str = "llm",
    db_path: str = DEFAULT_DB,
    pg_conninfo=None,
    domain_id=None,
) -> dict:
    """Convert LLM propose_update output into stored proposals.

    Takes the dict returned by propose_update() and creates a pending
    proposal for each item: retract → propose_retraction,
    update → propose_supersession.

    Returns: {"stored": [...], "skipped": [...], "count": int}
    """
    proposals = llm_result.get("proposals", [])
    stored = []
    skipped = []

    for p in proposals:
        node_id = p.get("id", "")
        action = p.get("action", "update")
        proposed_text = p.get("proposed_text")
        failure_mode = p.get("failure_mode", "")
        basis = p.get("basis", "prior-knowledge")
        evidence = p.get("evidence", "")
        comment = p.get("comment", "")

        try:
            if action == "retract":
                result = propose_retraction(
                    node_id,
                    reason=comment,
                    failure_mode=failure_mode,
                    basis=basis,
                    evidence=evidence,
                    proposer=proposer,
                    db_path=db_path,
                    pg_conninfo=pg_conninfo,
                    domain_id=domain_id,
                )
                stored.append({
                    "node_id": node_id,
                    "action": "retract",
                    "proposal_id": result["proposal_id"],
                })
            elif action == "update" and proposed_text:
                result = propose_supersession(
                    node_id,
                    proposed_text,
                    reason=comment,
                    failure_mode=failure_mode,
                    basis=basis,
                    evidence=evidence,
                    proposer=proposer,
                    db_path=db_path,
                    pg_conninfo=pg_conninfo,
                    domain_id=domain_id,
                )
                stored.append({
                    "node_id": node_id,
                    "action": "supersede",
                    "proposal_id": result["proposal_id"],
                    "new_id": result.get("new_id", ""),
                })
            else:
                skipped.append({
                    "node_id": node_id,
                    "reason": "update action with no proposed_text",
                })
        except (KeyError, ValueError) as e:
            skipped.append({
                "node_id": node_id,
                "reason": str(e),
            })

    return {
        "stored": stored,
        "skipped": skipped,
        "count": len(stored),
    }


@refuses_model_calls()
def repair_smuggled(
    review_file: str | None = None,
    belief_ids: list[str] | None = None,
    model: str = "claude",
    timeout: int = 300,
    dry_run: bool = False,
    db_path: str = DEFAULT_DB,
) -> dict:
    """Repair smuggled premises by searching for and linking existing premises.

    Two input modes:
        review_file: path to a review-beliefs JSON report — extract invalid results
        belief_ids: re-review these beliefs inline, then repair invalids

    Returns dict with repairs list and summary counts.
    """
    from .repair import repair_smuggled_beliefs

    if review_file:
        import json as _json
        with open(review_file) as f:
            report = _json.load(f)
        review_results = report.get("results", [])
    elif belief_ids:
        result = review_beliefs(
            belief_ids=belief_ids, model=model, timeout=timeout,
            dry_run=True, db_path=db_path,
        )
        review_results = result["results"]
    else:
        raise ValueError("Provide either review_file or belief_ids")

    invalid = [r for r in review_results if not r.get("valid", True)]

    if not invalid:
        return {
            "repairs": [],
            "total_invalid": 0,
            "repaired": 0,
            "no_candidates": 0,
            "no_match": 0,
            "extraction_failed": 0,
            "errors": 0,
        }

    net = export_network(db_path=db_path)
    nodes = net.get("nodes", {})

    repairs = repair_smuggled_beliefs(
        invalid, nodes, model=model, timeout=timeout,
        db_path=db_path, dry_run=dry_run,
    )

    return {
        "repairs": repairs,
        "total_invalid": len(invalid),
        "repaired": sum(1 for r in repairs if r["status"] == "repaired"),
        "no_candidates": sum(1 for r in repairs if r["status"] == "no_candidates"),
        "no_match": sum(1 for r in repairs if r["status"] == "no_match"),
        "extraction_failed": sum(1 for r in repairs if r["status"] == "extraction_failed"),
        "errors": sum(1 for r in repairs if r["status"] == "error"),
    }


@refuses_model_calls()
def repair(
    review_file: str | None = None,
    belief_ids: list[str] | None = None,
    model: str = "claude",
    timeout: int = 300,
    dry_run: bool = False,
    db_path: str = DEFAULT_DB,
) -> dict:
    """Repair flagged beliefs: triage into search-and-link, soften, abandon, or research.

    Two input modes:
        review_file: path to a review-beliefs JSON report
        belief_ids: re-review these beliefs inline, then repair invalids

    Returns dict with results list and summary counts.
    """
    from .repair import repair_beliefs

    if review_file:
        import json as _json
        with open(review_file) as f:
            report = _json.load(f)
        review_results = report.get("results", [])
    elif belief_ids:
        result = review_beliefs(
            belief_ids=belief_ids, model=model, timeout=timeout,
            dry_run=True, db_path=db_path,
        )
        review_results = result["results"]
    else:
        raise ValueError("Provide either review_file or belief_ids")

    invalid = [r for r in review_results if not r.get("valid", True)]

    if not invalid:
        return {
            "results": [],
            "total_invalid": 0,
            "linked": 0,
            "softened": 0,
            "abandoned": 0,
            "needs_research": 0,
            "failed": 0,
            "errors": 0,
        }

    net = export_network(db_path=db_path)
    nodes = net.get("nodes", {})

    results = repair_beliefs(
        invalid, nodes, model=model, timeout=timeout,
        db_path=db_path, dry_run=dry_run,
    )

    return {
        "results": results,
        "total_invalid": len(invalid),
        "linked": sum(1 for r in results if r["status"] == "linked"),
        "softened": sum(1 for r in results if r["status"] == "softened"),
        "abandoned": sum(1 for r in results if r["status"] == "abandoned"),
        "needs_research": sum(1 for r in results if r["status"] == "needs_research"),
        "failed": sum(1 for r in results if r["status"] in
                       ("triage_failed", "no_candidates", "no_match",
                        "soften_failed", "extraction_failed")),
        "errors": sum(1 for r in results if r["status"] == "error"),
    }


research = repair


@refuses_model_calls()
def detect_contradictions(
    belief_ids: list[str] | None = None,
    model: str = "claude",
    timeout: int = 300,
    sample: int | None = None,
    auto_apply: bool = False,
    semantic: bool = False,
    embedding_model: str | None = None,
    output_path: str | None = None,
    db_path: str = DEFAULT_DB,
) -> dict:
    """Detect contradictions between IN beliefs via LLM analysis.

    When semantic=True, beliefs are clustered by embedding similarity
    before sending to the LLM, so topically related beliefs are
    analyzed together.

    When output_path is set, results are written incrementally after
    each batch/cluster completes.

    Returns: {"contradictions": [...], "checked": int, "found": int,
              "applied": int, "total_in": int}
    """
    from .contradictions import detect_contradictions as _detect
    if semantic:
        from .contradictions import detect_contradictions_semantic as _detect_semantic

    result = export_network(db_path=db_path)
    nodes = result.get("nodes", {})

    candidates = {
        k: v for k, v in nodes.items()
        if v.get("truth_value") == "IN"
    }
    total_in = len(candidates)

    if belief_ids:
        candidates = {k: v for k, v in candidates.items() if k in belief_ids}

    if sample is not None and len(candidates) > sample:
        import random
        sampled_keys = random.sample(sorted(candidates.keys()), sample)
        candidates = {k: candidates[k] for k in sampled_keys}

    check_ids = sorted(candidates.keys())
    if semantic:
        contradictions = _detect_semantic(nodes, belief_ids=check_ids,
                                          model=model, timeout=timeout,
                                          embedding_model=embedding_model,
                                          output_path=output_path)
    else:
        contradictions = _detect(nodes, belief_ids=check_ids, model=model,
                                timeout=timeout,
                                output_path=output_path)

    applied = 0
    applied_details = []
    if auto_apply:
        for c in contradictions:
            try:
                nogood_result = add_nogood(c["claims"], db_path=db_path)
                applied += 1
                applied_details.append({
                    "id": c["id"],
                    "nogood_id": nogood_result.get("nogood_id"),
                    "changed": nogood_result.get("changed", []),
                })
            except Exception as e:
                print(f"  WARN: failed to apply {c['id']}: {e}",
                      file=sys.stderr)

    return {
        "contradictions": contradictions,
        "checked": len(check_ids),
        "found": len(contradictions),
        "applied": applied,
        "applied_details": applied_details,
        "total_in": total_in,
    }


def write_contradiction_plan(contradictions: list[dict], output_path: str,
                             append: bool = False) -> str:
    """Write (or append to) a contradiction plan file for human review.

    Format is parseable by parse_contradiction_plan(). Each nogood lists
    claims and analysis. Change [APPLY] to [SKIP] or delete entries to
    exclude them.
    """
    path = Path(output_path)
    mode = "a" if append else "w"
    with open(path, mode) as f:
        if not append:
            f.write("# Contradiction Plan\n\n")
            f.write("Review each nogood below. Delete any you want to skip,\n")
            f.write("or change APPLY to SKIP. Then run:\n")
            f.write(f"  reasons contradictions --accept {output_path}\n\n")
            f.write("---\n\n")

        for c in contradictions:
            severity = c.get("severity", "")
            f.write(f"### NOGOOD {c['id']} [APPLY]\n")
            if severity:
                f.write(f"- Severity: {severity}\n")
            f.write(f"- Claims: {', '.join(c['claims'])}\n")
            if c.get("analysis"):
                f.write(f"- Analysis: {c['analysis']}\n")
            f.write("\n")

    return str(path)


def parse_contradiction_plan(plan_text: str) -> list[dict]:
    """Parse a contradiction plan file into actionable entries.

    Returns list of {"id": str, "claims": list[str]} for APPLY-marked entries.
    """
    import re
    entries = []
    current_id = None
    current_claims = []

    for line in plan_text.splitlines():
        m = re.match(r"###\s+NOGOOD\s+(\S+)\s+\[(APPLY|SKIP)\]", line)
        if m:
            if current_id and current_claims:
                entries.append({"id": current_id, "claims": current_claims})
            current_id = m.group(1) if m.group(2) == "APPLY" else None
            current_claims = []
            continue

        if current_id and line.strip().startswith("- Claims:"):
            claims_str = line.split(":", 1)[1].strip()
            current_claims = [c.strip().strip("`") for c in claims_str.split(",")
                              if c.strip()]

    if current_id and current_claims:
        entries.append({"id": current_id, "claims": current_claims})

    return entries


def apply_contradiction_plan(
    plan: list[dict],
    db_path: str = DEFAULT_DB,
) -> dict:
    """Apply a reviewed contradiction plan: record nogoods and backtrack.

    Args:
        plan: list of {"id": str, "claims": list[str]} from parse_contradiction_plan
        db_path: Path to database

    Returns: {"applied": int, "nogoods": list[dict], "errors": list[str]}
    """
    nogoods = []
    errors = []
    for entry in plan:
        try:
            result = add_nogood(entry["claims"], db_path=db_path)
            nogoods.append({
                "id": entry["id"],
                "nogood_id": result.get("nogood_id"),
                "changed": result.get("changed", []),
                "backtracked_to": result.get("backtracked_to"),
            })
        except Exception as e:
            errors.append(f"Failed to apply {entry['id']}: {e}")
    return {"applied": len(nogoods), "nogoods": nogoods, "errors": errors}


def _rewrite_dependents(net, old_id: str, new_id: str):
    """Rewrite justifications that reference old_id to point at new_id.

    old_id is a duplicate of new_id, the node kept. A dependent's
    antecedents and outlist are rewritten from old_id to new_id, so that
    derived beliefs survive deduplication. The kept node itself is never
    written as naming itself, since a justification that names its own node
    never holds it IN:
    - "new because old, rest" takes old's place by old's own support: one
      justification (rest plus that justification) for each of old's, any
      of them naming old or new dropped; when old is a premise this drops
      the reference, and if nothing is left the kept node holds outright and
      becomes a premise, as old was;
    - "new unless old" is dropped.
    If that would leave the kept node with no justification, the rewrite
    would make it a premise it never was, so ValueError is raised before
    anything is written.

    The labels are left as they were: the caller brings them to an
    admissible labelling (Network.recompute_all) once its rewrites are done.
    The reference indexes are rebuilt (_rebuild_dependents), which also
    drops what the network knew of its cycles, since a rewrite can close a
    cycle of antecedents.
    """
    old_node = net.nodes[old_id]
    keep = net.nodes[new_id]
    if new_id in old_node.dependents:
        keep.justifications = _justifications_read_as_one(keep, old_node)
    for dep_id in sorted(old_node.dependents - {new_id}):
        for j in net.nodes[dep_id].justifications:
            j.antecedents = _renamed(j.antecedents, old_id, new_id)
            j.outlist = _renamed(j.outlist, old_id, new_id)
            # The dependent was justified against old_id's text; keep that
            # fingerprint so check-links flags the link if new_id says
            # something else.
            if old_id in j.link_hashes:
                j.link_hashes.setdefault(new_id, j.link_hashes.pop(old_id))
    net._rebuild_dependents()


def _renamed(ids: list[str], old_id: str, new_id: str) -> list[str]:
    """ids with old_id read as new_id, each id once, in order."""
    out: list[str] = []
    for i in ids:
        i = new_id if i == old_id else i
        if i not in out:
            out.append(i)
    return out


def _links_kept(ids: list[str], *sources) -> dict[str, str]:
    """The fingerprints the justifications in sources hold for ids, the
    first source's where two hold one: a rewritten justification keeps the
    text each of its links was written against."""
    kept: dict[str, str] = {}
    for j in sources:
        for i in ids:
            if i in j.link_hashes:
                kept.setdefault(i, j.link_hashes[i])
    return kept


def _justifications_read_as_one(keep, old_node) -> list[Justification]:
    """keep's justifications once old_node is read as keep (see
    _rewrite_dependents). An empty list means keep holds outright, a
    premise, as old_node was; ValueError when nothing would be left."""
    names = {keep.id, old_node.id}
    result: list[Justification] = []
    for j in keep.justifications:
        if old_node.id in j.outlist:
            continue
        if old_node.id not in j.antecedents:
            result.append(j)
            continue
        rest = [a for a in j.antecedents if a != old_node.id]
        if not old_node.justifications:
            if not rest and not j.outlist:
                return []
            result.append(Justification(type=j.type, antecedents=rest,
                                        outlist=list(j.outlist), label=j.label,
                                        link_hashes=_links_kept(rest + j.outlist, j)))
            continue
        for d in old_node.justifications:
            if names.intersection(d.antecedents) or names.intersection(d.outlist):
                continue
            antecedents = rest + [a for a in d.antecedents if a not in rest]
            outlist = list(j.outlist) + [o for o in d.outlist if o not in j.outlist]
            result.append(Justification(
                type=j.type, antecedents=antecedents, outlist=outlist, label=j.label,
                link_hashes=_links_kept(antecedents + outlist, j, d)))
    if not result:
        raise ValueError(
            f"{keep.id} rests on {old_node.id} only in a way that names "
            f"{keep.id} itself once {old_node.id} is read as {keep.id}")
    return result


def list_clusters(
    status: str = "IN",
    n_clusters: int | None = None,
    seed: int | None = None,
    embedding_model: str | None = None,
    visible_to: list[str] | None = None,
    db_path: str = DEFAULT_DB,
) -> dict:
    """Cluster beliefs by semantic similarity and return full assignments."""
    from .cluster import list_clusters as _list_clusters, DEFAULT_MODEL

    with _with_network(db_path) as net:
        beliefs = {}
        for nid, n in sorted(net.nodes.items()):
            if status and n.truth_value != status:
                continue
            if visible_to is not None and not _is_visible(n, visible_to):
                continue
            beliefs[nid] = n.text

    if not beliefs:
        return {"clusters": [], "n_clusters": 0, "embedding_model": embedding_model or DEFAULT_MODEL}

    return _list_clusters(
        beliefs,
        n_clusters=n_clusters,
        seed=seed,
        model_name=embedding_model or DEFAULT_MODEL,
    )


def deduplicate(
    threshold: float = 0.5,
    auto: bool = False,
    semantic: bool = False,
    embedding_model: str | None = None,
    db_path: str = DEFAULT_DB,
) -> dict:
    """Find clusters of IN beliefs with similar IDs or text (likely duplicates).

    Uses Jaccard similarity on ID tokens by default, or embedding cosine
    similarity when semantic=True.

    Args:
        threshold: Minimum similarity to consider a pair (default: 0.5)
        auto: If True, retract all but the most-connected belief in each cluster
        semantic: If True, use embedding cosine similarity instead of ID tokens
        embedding_model: Sentence-transformers model (semantic mode only)
        db_path: Path to database

    Returns: {"clusters": list[dict], "retracted": list[str]}
    """
    if semantic:
        from .cluster import ClusterCache, DEFAULT_MODEL
        import numpy as np
    else:
        from .derive import _tokenize_id, _jaccard

    with _with_network(db_path, write=auto) as net:
        in_nodes = [(nid, n) for nid, n in sorted(net.nodes.items())
                    if n.truth_value == "IN"]

        if not in_nodes:
            return {"clusters": [], "retracted": []}

        if semantic:
            beliefs = {nid: n.text for nid, n in in_nodes}
            cache = ClusterCache(embedding_model or DEFAULT_MODEL)
            ids, embeddings = cache.embed(beliefs)
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1, norms)
            normed = embeddings / norms
            sim_matrix = normed @ normed.T
        else:
            tokens = {nid: _tokenize_id(nid) for nid, _ in in_nodes}

        parent = {nid: nid for nid, _ in in_nodes}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb

        if semantic:
            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    if sim_matrix[i, j] >= threshold:
                        union(ids[i], ids[j])
        else:
            for i, (nid_a, _) in enumerate(in_nodes):
                for nid_b, _ in in_nodes[i + 1:]:
                    if _jaccard(tokens[nid_a], tokens[nid_b]) >= threshold:
                        union(nid_a, nid_b)

        # Collect clusters (only groups of 2+)
        from collections import defaultdict
        groups = defaultdict(list)
        for nid, _ in in_nodes:
            groups[find(nid)].append(nid)

        clusters = []
        retracted = []
        for members in groups.values():
            if len(members) < 2:
                continue
            cluster = {
                "beliefs": [
                    {"id": nid, "text": net.nodes[nid].text,
                     "dependents": len(net.nodes[nid].dependents)}
                    for nid in sorted(members)
                ],
                "size": len(members),
            }
            keep = max(members, key=lambda nid: (len(net.nodes[nid].dependents), nid))
            cluster["kept"] = keep
            clusters.append(cluster)

            if auto:
                for nid in members:
                    if nid == keep:
                        continue
                    try:
                        _rewrite_dependents(net, old_id=nid, new_id=keep)
                    except ValueError:
                        # Left IN and not listed as retracted.
                        continue
                    net.retract(nid)
                    retracted.append(nid)

        if retracted:
            net.recompute_all()
        clusters.sort(key=lambda c: -c["size"])
        return {"clusters": clusters, "retracted": retracted}


def write_dedup_plan(clusters: list[dict], output_path: str) -> str:
    """Write a dedup plan file for human review.

    Format is parseable by parse_dedup_plan(). Each cluster lists the
    kept belief and the beliefs to retract. Remove clusters or lines
    you disagree with before accepting.
    """
    path = Path(output_path)
    with open(path, "w") as f:
        f.write("# Deduplication Plan\n\n")
        f.write("Review each cluster below. Delete any cluster you want to skip,\n")
        f.write("or change which belief is KEEP vs RETRACT. Then run:\n")
        f.write("  reasons deduplicate --accept proposed-dedup.md\n\n")
        f.write("---\n\n")

        for i, cluster in enumerate(clusters, 1):
            f.write(f"## Cluster {i} ({cluster['size']} beliefs)\n\n")
            kept = cluster.get("kept")
            for b in cluster["beliefs"]:
                action = "KEEP" if b["id"] == kept else "RETRACT"
                deps = f"  ({b['dependents']} dependents)" if b["dependents"] else ""
                f.write(f"- [{action}] `{b['id']}`{deps}\n")
                f.write(f"  {b['text']}\n")
            f.write("\n")

    return str(path)


def parse_dedup_plan(plan_text: str) -> list[dict]:
    """Parse a dedup plan file into actionable clusters.

    Returns list of {"keep": str, "retract": list[str]} dicts.
    """
    import re
    clusters = []
    current_keep = None
    current_retract = []

    for line in plan_text.splitlines():
        if line.startswith("## Cluster"):
            if current_keep and current_retract:
                clusters.append({"keep": current_keep, "retract": current_retract})
            current_keep = None
            current_retract = []
            continue

        m = re.match(r"- \[(KEEP|RETRACT)\] `(\S+?)`", line)
        if m:
            action, node_id = m.group(1), m.group(2)
            if action == "KEEP":
                current_keep = node_id
            else:
                current_retract.append(node_id)

    if current_keep and current_retract:
        clusters.append({"keep": current_keep, "retract": current_retract})

    return clusters


def apply_dedup_plan(
    plan: list[dict],
    db_path: str = DEFAULT_DB,
) -> dict:
    """Apply a reviewed dedup plan: rewrite justifications and retract duplicates.

    Args:
        plan: list of {"keep": str, "retract": list[str]} from parse_dedup_plan
        db_path: Path to database

    Returns: {"applied": int, "retracted": list[str], "errors": list[str]}
    """
    with _with_network(db_path, write=True) as net:
        retracted = []
        errors = []
        for cluster in plan:
            keep = cluster["keep"]
            if keep not in net.nodes:
                errors.append(f"keep node not found: {keep}")
                continue
            for old_id in cluster["retract"]:
                if old_id not in net.nodes:
                    errors.append(f"retract node not found: {old_id}")
                    continue
                if net.nodes[old_id].truth_value == "OUT":
                    continue
                try:
                    _rewrite_dependents(net, old_id=old_id, new_id=keep)
                except ValueError as e:
                    errors.append(f"not applied: {e}")
                    continue
                net.retract(old_id)
                retracted.append(old_id)
        if retracted:
            net.recompute_all()
        return {"applied": len(plan), "retracted": retracted, "errors": errors}


# ---------------------------------------------------------------------------
# Proposals — propose changes to the hive without mutating truth values
# ---------------------------------------------------------------------------

def _proposals_db(db_path: str):
    """Open a connection to the proposals table in the given database."""
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.executescript(PROPOSALS_SCHEMA)
    cols = [c[1] for c in conn.execute("PRAGMA table_info(proposals)").fetchall()]
    if "tags_json" not in cols:
        conn.execute("ALTER TABLE proposals ADD COLUMN tags_json TEXT DEFAULT '[]'")
    conn.commit()
    return conn


def _next_proposal_id(conn, target_id: str, action: str) -> str:
    """Generate the next proposal ID for a given target and action."""
    prefix = f"prop-{target_id}-{action}-"
    cursor = conn.execute(
        "SELECT COUNT(*) FROM proposals WHERE target_id = ? AND action = ?",
        (target_id, action),
    )
    count = cursor.fetchone()[0]
    return f"{prefix}{count + 1}"


def _stale_older_pending(conn, target_id: str, action: str, now: str) -> list[str]:
    """Mark older pending proposals for the same (target, action) as stale."""
    cursor = conn.execute(
        "SELECT id FROM proposals WHERE target_id = ? AND action = ? "
        "AND status = 'pending'",
        (target_id, action),
    )
    staled = []
    for (pid,) in cursor.fetchall():
        conn.execute(
            "UPDATE proposals SET status = 'stale', updated_at = ?, "
            "resolved_at = ? WHERE id = ?",
            (now, now, pid),
        )
        staled.append(pid)
    return staled


def propose_retraction(
    target_id: str,
    reason: str = "",
    failure_mode: str = "",
    basis: str = "prior-knowledge",
    evidence: str = "",
    proposer: str = "",
    tags: list[str] | None = None,
    db_path: str = DEFAULT_DB,
    pg_conninfo=None,
    domain_id=None,
) -> dict:
    """Create a pending proposal to retract target_id.

    Does not change any truth value. Returns proposal details including
    computed impact. Auto-stales any older pending proposal for the same target.
    """
    if pg_conninfo:
        return _pg_dispatch(pg_conninfo, domain_id, "propose_retraction",
                            target_id=target_id, reason=reason,
                            failure_mode=failure_mode, basis=basis,
                            evidence=evidence, proposer=proposer)

    with _with_network(db_path, write=False) as net:
        if target_id not in net.nodes:
            raise KeyError(f"Node '{target_id}' not found")
        node = net.nodes[target_id]
        if node.truth_value == "OUT":
            raise ValueError(f"Node '{target_id}' is already OUT")

        snapshot = {
            "truth_value": node.truth_value,
            "text_hash": node.text_hash,
        }

    impact = what_if_retract(target_id, db_path=db_path)

    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    conn = _proposals_db(db_path)
    try:
        staled = _stale_older_pending(conn, target_id, "retract", now)
        proposal_id = _next_proposal_id(conn, target_id, "retract")
        conn.execute(
            "INSERT INTO proposals "
            "(id, action, target_id, reason, failure_mode, basis, evidence, "
            "proposer, status, snapshot_json, impact_json, tags_json, "
            "created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?, ?, ?, ?)",
            (
                proposal_id, "retract", target_id, reason, failure_mode,
                basis, evidence, proposer,
                json.dumps(snapshot), json.dumps(impact),
                json.dumps(sorted(tags) if tags else []),
                now, now,
            ),
        )
        conn.commit()
    finally:
        conn.close()

    return {
        "proposal_id": proposal_id,
        "target_id": target_id,
        "action": "retract",
        "status": "pending",
        "impact": impact,
        "staled": staled,
    }


def propose_supersession(
    old_id: str,
    new_text: str,
    new_id: str | None = None,
    reason: str = "",
    failure_mode: str = "",
    basis: str = "prior-knowledge",
    evidence: str = "",
    proposer: str = "",
    tags: list[str] | None = None,
    db_path: str = DEFAULT_DB,
    pg_conninfo=None,
    domain_id=None,
) -> dict:
    """Create a pending proposal to supersede old_id with new_text.

    Does not change any truth value. Auto-generates new_id as
    {old_id}-vN if not specified. Auto-stales any older pending proposal
    for the same target.
    """
    if pg_conninfo:
        return _pg_dispatch(pg_conninfo, domain_id, "propose_supersession",
                            old_id=old_id, new_text=new_text, new_id=new_id,
                            reason=reason, failure_mode=failure_mode,
                            basis=basis, evidence=evidence, proposer=proposer)

    with _with_network(db_path, write=False) as net:
        if old_id not in net.nodes:
            raise KeyError(f"Node '{old_id}' not found")
        node = net.nodes[old_id]
        if node.truth_value == "OUT":
            raise ValueError(f"Node '{old_id}' is already OUT")

        if not new_id:
            base = f"{old_id}-v2"
            new_id = base
            suffix = 3
            while new_id in net.nodes:
                new_id = f"{old_id}-v{suffix}"
                suffix += 1

        if new_id in net.nodes:
            raise ValueError(f"Node '{new_id}' already exists")

        snapshot = {
            "truth_value": node.truth_value,
            "text_hash": node.text_hash,
        }

    impact = what_if_supersede(old_id, new_text, new_id=new_id, db_path=db_path)

    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    conn = _proposals_db(db_path)
    try:
        staled = _stale_older_pending(conn, old_id, "supersede", now)
        proposal_id = _next_proposal_id(conn, old_id, "supersede")
        conn.execute(
            "INSERT INTO proposals "
            "(id, action, target_id, new_id, proposed_text, reason, "
            "failure_mode, basis, evidence, proposer, status, "
            "snapshot_json, impact_json, tags_json, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?, ?, ?, ?)",
            (
                proposal_id, "supersede", old_id, new_id, new_text,
                reason, failure_mode, basis, evidence, proposer,
                json.dumps(snapshot), json.dumps(impact),
                json.dumps(sorted(tags) if tags else []),
                now, now,
            ),
        )
        conn.commit()
    finally:
        conn.close()

    return {
        "proposal_id": proposal_id,
        "target_id": old_id,
        "new_id": new_id,
        "action": "supersede",
        "status": "pending",
        "impact": impact,
        "staled": staled,
    }


def propose_addition(
    node_id: str,
    text: str,
    sl: str = "",
    unless: str = "",
    label: str = "",
    source: str = "",
    source_url: str = "",
    reason: str = "",
    failure_mode: str = "",
    basis: str = "prior-knowledge",
    evidence: str = "",
    proposer: str = "",
    tags: list[str] | None = None,
    db_path: str = DEFAULT_DB,
    pg_conninfo=None,
    domain_id=None,
) -> dict:
    """Create a pending proposal to add a new node to the hive.

    Does not change the network. The proposed node, its text, and
    justification structure are stored in the proposal for later accept.
    """
    if pg_conninfo:
        return _pg_dispatch(pg_conninfo, domain_id, "propose_addition",
                            node_id=node_id, text=text, sl=sl, unless=unless,
                            label=label, source=source, source_url=source_url,
                            reason=reason, failure_mode=failure_mode,
                            basis=basis, evidence=evidence, proposer=proposer)

    with _with_network(db_path, write=False) as net:
        if node_id in net.nodes:
            raise ValueError(f"Node '{node_id}' already exists")

    proposed = {
        "text": text,
        "sl": sl,
        "unless": unless,
        "label": label,
        "source": source,
        "source_url": source_url,
    }

    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    conn = _proposals_db(db_path)
    try:
        staled = _stale_older_pending(conn, node_id, "add", now)
        proposal_id = _next_proposal_id(conn, node_id, "add")
        conn.execute(
            "INSERT INTO proposals "
            "(id, action, target_id, new_id, proposed_text, reason, "
            "failure_mode, basis, evidence, proposer, status, "
            "snapshot_json, impact_json, tags_json, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?, ?, ?, ?)",
            (
                proposal_id, "add", node_id, node_id, text,
                reason, failure_mode, basis, evidence, proposer,
                json.dumps(proposed),
                json.dumps({"total_affected": 0}),
                json.dumps(sorted(tags) if tags else []),
                now, now,
            ),
        )
        conn.commit()
    finally:
        conn.close()

    return {
        "proposal_id": proposal_id,
        "node_id": node_id,
        "action": "add",
        "status": "pending",
        "staled": staled,
    }


def propose_nogood(
    node_ids: list[str],
    reason: str = "",
    basis: str = "prior-knowledge",
    evidence: str = "",
    proposer: str = "",
    tags: list[str] | None = None,
    db_path: str = DEFAULT_DB,
    pg_conninfo=None,
    domain_id=None,
) -> dict:
    """Create a pending proposal to record a nogood (contradiction).

    On accept, calls add_nogood() which triggers dependency-directed
    backtracking to retract the weakest premise.
    """
    if pg_conninfo:
        return _pg_dispatch(pg_conninfo, domain_id, "propose_nogood",
                            node_ids=node_ids, reason=reason,
                            basis=basis, evidence=evidence,
                            proposer=proposer)

    if len(node_ids) < 2:
        raise ValueError("A nogood requires at least 2 node IDs")

    with _with_network(db_path, write=False) as net:
        for nid in node_ids:
            if nid not in net.nodes:
                raise KeyError(f"Node '{nid}' not found")

        snapshot = {
            "node_ids": sorted(node_ids),
            "truth_values": {
                nid: net.nodes[nid].truth_value for nid in node_ids
            },
        }

    target_id = "-".join(sorted(node_ids))

    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    conn = _proposals_db(db_path)
    try:
        staled = _stale_older_pending(conn, target_id, "nogood", now)
        proposal_id = _next_proposal_id(conn, target_id, "nogood")
        conn.execute(
            "INSERT INTO proposals "
            "(id, action, target_id, reason, basis, evidence, "
            "proposer, status, snapshot_json, impact_json, tags_json, "
            "created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?, ?, ?, ?)",
            (
                proposal_id, "nogood", target_id, reason,
                basis, evidence, proposer,
                json.dumps(snapshot),
                json.dumps({"total_affected": 0}),
                json.dumps(sorted(tags) if tags else []),
                now, now,
            ),
        )
        conn.commit()
    finally:
        conn.close()

    return {
        "proposal_id": proposal_id,
        "node_ids": sorted(node_ids),
        "action": "nogood",
        "status": "pending",
        "staled": staled,
    }


def list_proposals(
    status: str = "pending",
    target_id: str | None = None,
    proposer: str | None = None,
    tag: str | None = None,
    db_path: str = DEFAULT_DB,
    pg_conninfo=None,
    domain_id=None,
) -> dict:
    """List proposals, optionally filtered by status, target, proposer, or tag."""
    if pg_conninfo:
        return _pg_dispatch(pg_conninfo, domain_id, "list_proposals",
                            status=status, target_id=target_id,
                            proposer=proposer, tag=tag)

    conn = _proposals_db(db_path)
    try:
        query = "SELECT id, action, target_id, new_id, status, proposer, " \
                "basis, created_at, impact_json, tags_json FROM proposals WHERE 1=1"
        params: list = []
        if status:
            query += " AND status = ?"
            params.append(status)
        if target_id:
            query += " AND target_id = ?"
            params.append(target_id)
        if proposer:
            query += " AND proposer = ?"
            params.append(proposer)
        query += " ORDER BY created_at DESC"

        rows = conn.execute(query, params).fetchall()
        proposals = []
        for row in rows:
            impact = json.loads(row[8]) if row[8] else {}
            row_tags = json.loads(row[9]) if row[9] else []
            if tag and tag not in row_tags:
                continue
            proposals.append({
                "id": row[0],
                "action": row[1],
                "target_id": row[2],
                "new_id": row[3],
                "status": row[4],
                "proposer": row[5],
                "basis": row[6],
                "created_at": row[7],
                "impact": {"total_affected": impact.get("total_affected", 0)},
                "tags": row_tags,
            })
        return {"count": len(proposals), "proposals": proposals}
    finally:
        conn.close()


def show_proposal(
    proposal_id: str,
    db_path: str = DEFAULT_DB,
    pg_conninfo=None,
    domain_id=None,
) -> dict:
    """Show full details of a proposal including snapshot, impact, and history."""
    if pg_conninfo:
        return _pg_dispatch(pg_conninfo, domain_id, "show_proposal",
                            proposal_id=proposal_id)

    conn = _proposals_db(db_path)
    try:
        row = conn.execute(
            "SELECT id, action, target_id, new_id, proposed_text, reason, "
            "failure_mode, basis, evidence, proposer, status, snapshot_json, "
            "impact_json, created_at, updated_at, resolved_at, resolved_by, "
            "result_json, tags_json FROM proposals WHERE id = ?",
            (proposal_id,),
        ).fetchone()
        if not row:
            raise KeyError(f"Proposal '{proposal_id}' not found")
        return {
            "id": row[0],
            "action": row[1],
            "target_id": row[2],
            "new_id": row[3],
            "proposed_text": row[4],
            "reason": row[5],
            "failure_mode": row[6],
            "basis": row[7],
            "evidence": row[8],
            "proposer": row[9],
            "status": row[10],
            "snapshot": json.loads(row[11]) if row[11] else {},
            "impact": json.loads(row[12]) if row[12] else {},
            "created_at": row[13],
            "updated_at": row[14],
            "resolved_at": row[15],
            "resolved_by": row[16],
            "result": json.loads(row[17]) if row[17] else {},
            "tags": json.loads(row[18]) if row[18] else [],
        }
    finally:
        conn.close()


def accept_proposal(
    proposal_id: str,
    voter: str = "",
    db_path: str = DEFAULT_DB,
    pg_conninfo=None,
    domain_id=None,
) -> dict:
    """Apply a pending proposal atomically after re-validation.

    Re-validates against the live network to detect drift. On success,
    applies the change in a single write transaction and marks the
    proposal accepted. On drift, marks it stale without applying.
    """
    if pg_conninfo:
        return _pg_dispatch(pg_conninfo, domain_id, "accept_proposal",
                            proposal_id=proposal_id, voter=voter)

    conn = _proposals_db(db_path)
    try:
        row = conn.execute(
            "SELECT id, action, target_id, new_id, proposed_text, reason, "
            "snapshot_json, impact_json FROM proposals "
            "WHERE id = ? AND status = 'pending'",
            (proposal_id,),
        ).fetchone()
        if not row:
            existing = conn.execute(
                "SELECT status FROM proposals WHERE id = ?",
                (proposal_id,),
            ).fetchone()
            if existing:
                raise ValueError(
                    f"Proposal '{proposal_id}' is '{existing[0]}', not pending"
                )
            raise KeyError(f"Proposal '{proposal_id}' not found")

        _, action, target_id, new_id, proposed_text, reason, \
            snapshot_json, impact_json = row
        snapshot = json.loads(snapshot_json) if snapshot_json else {}
    finally:
        conn.close()

    now = datetime.now(timezone.utc).isoformat(timespec="seconds")

    def _mark_stale(reason_text: str):
        c = _proposals_db(db_path)
        try:
            c.execute(
                "UPDATE proposals SET status = 'stale', updated_at = ?, "
                "resolved_at = ?, resolved_by = ?, "
                "result_json = ? WHERE id = ? AND status = 'pending'",
                (now, now, voter, json.dumps({"reason": reason_text}),
                 proposal_id),
            )
            c.commit()
        finally:
            c.close()
        return {
            "proposal_id": proposal_id,
            "applied": False,
            "status": "stale",
            "reason": reason_text,
        }

    if action == "add":
        with _with_network(db_path, write=False) as net:
            if target_id in net.nodes:
                return _mark_stale(
                    f"Node '{target_id}' now exists (created since proposal)"
                )

        proposed_config = snapshot
        sl = proposed_config.get("sl", "")
        unless = proposed_config.get("unless", "")
        label_val = proposed_config.get("label", "")
        source = proposed_config.get("source", "")
        source_url = proposed_config.get("source_url", "")

        add_result = add_node(
            target_id, proposed_text,
            sl=sl, unless=unless, label=label_val,
            source=source, source_url=source_url,
            db_path=db_path,
        )

        result_data = {"add_result": add_result}

    elif action == "retract":
        with _with_network(db_path, write=False) as net:
            if target_id not in net.nodes:
                return _mark_stale(f"Node '{target_id}' no longer exists")
            node = net.nodes[target_id]
            if node.truth_value == "OUT":
                return _mark_stale(f"Node '{target_id}' is already OUT")
            if snapshot.get("truth_value") and \
               node.truth_value != snapshot["truth_value"]:
                return _mark_stale(
                    f"Truth value drifted: was {snapshot['truth_value']}, "
                    f"now {node.truth_value}"
                )
            if snapshot.get("text_hash") and node.text_hash and \
               node.text_hash != snapshot["text_hash"]:
                return _mark_stale("Node text changed since proposal")

        retract_result = retract_node(target_id, reason=reason,
                                       db_path=db_path)
        result_data = {"retract_result": retract_result}

    elif action == "supersede":
        with _with_network(db_path, write=False) as net:
            if target_id not in net.nodes:
                return _mark_stale(f"Node '{target_id}' no longer exists")
            node = net.nodes[target_id]
            if node.truth_value == "OUT":
                return _mark_stale(f"Node '{target_id}' is already OUT")
            if snapshot.get("truth_value") and \
               node.truth_value != snapshot["truth_value"]:
                return _mark_stale(
                    f"Truth value drifted: was {snapshot['truth_value']}, "
                    f"now {node.truth_value}"
                )
            if snapshot.get("text_hash") and node.text_hash and \
               node.text_hash != snapshot["text_hash"]:
                return _mark_stale("Node text changed since proposal")
            if new_id and new_id in net.nodes:
                return _mark_stale(
                    f"Node '{new_id}' now exists (ID collision)"
                )

        supersede_result = supersede_with_text(
            target_id, proposed_text, new_id=new_id or None,
            db_path=db_path,
        )
        result_data = {"supersede_result": supersede_result}

    elif action == "nogood":
        nogood_node_ids = snapshot.get("node_ids", [])
        if not nogood_node_ids:
            return _mark_stale("No node IDs in proposal snapshot")

        with _with_network(db_path, write=False) as net:
            for nid in nogood_node_ids:
                if nid not in net.nodes:
                    return _mark_stale(f"Node '{nid}' no longer exists")

        nogood_result = add_nogood(nogood_node_ids, db_path=db_path)
        result_data = {"nogood_result": nogood_result}

    else:
        raise ValueError(f"Unknown action '{action}'")

    conn = _proposals_db(db_path)
    try:
        affected = conn.execute(
            "UPDATE proposals SET status = 'accepted', updated_at = ?, "
            "resolved_at = ?, resolved_by = ?, "
            "result_json = ? WHERE id = ? AND status = 'pending'",
            (now, now, voter, json.dumps(result_data), proposal_id),
        ).rowcount
        conn.commit()
        if affected == 0:
            return {
                "proposal_id": proposal_id,
                "applied": False,
                "status": "stale",
                "reason": "Concurrent accept race: proposal no longer pending",
            }
    finally:
        conn.close()

    return {
        "proposal_id": proposal_id,
        "applied": True,
        "status": "accepted",
        "action": action,
        "result": result_data,
    }


def reject_proposal(
    proposal_id: str,
    voter: str = "",
    reason: str = "",
    db_path: str = DEFAULT_DB,
    pg_conninfo=None,
    domain_id=None,
) -> dict:
    """Mark a pending proposal as rejected. No truth change."""
    if pg_conninfo:
        return _pg_dispatch(pg_conninfo, domain_id, "reject_proposal",
                            proposal_id=proposal_id, voter=voter,
                            reason=reason)

    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    conn = _proposals_db(db_path)
    try:
        affected = conn.execute(
            "UPDATE proposals SET status = 'rejected', updated_at = ?, "
            "resolved_at = ?, resolved_by = ?, "
            "result_json = ? WHERE id = ? AND status = 'pending'",
            (now, now, voter, json.dumps({"reason": reason}), proposal_id),
        ).rowcount
        conn.commit()
        if affected == 0:
            existing = conn.execute(
                "SELECT status FROM proposals WHERE id = ?",
                (proposal_id,),
            ).fetchone()
            if not existing:
                raise KeyError(f"Proposal '{proposal_id}' not found")
            raise ValueError(
                f"Proposal '{proposal_id}' is '{existing[0]}', not pending"
            )
    finally:
        conn.close()

    return {
        "proposal_id": proposal_id,
        "status": "rejected",
        "voter": voter,
        "reason": reason,
    }


def withdraw_proposal(
    proposal_id: str,
    proposer: str = "",
    db_path: str = DEFAULT_DB,
    pg_conninfo=None,
    domain_id=None,
) -> dict:
    """Withdraw a pending proposal. No truth change."""
    if pg_conninfo:
        return _pg_dispatch(pg_conninfo, domain_id, "withdraw_proposal",
                            proposal_id=proposal_id, proposer=proposer)

    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    conn = _proposals_db(db_path)
    try:
        affected = conn.execute(
            "UPDATE proposals SET status = 'withdrawn', updated_at = ?, "
            "resolved_at = ?, resolved_by = ? "
            "WHERE id = ? AND status = 'pending'",
            (now, now, proposer, proposal_id),
        ).rowcount
        conn.commit()
        if affected == 0:
            existing = conn.execute(
                "SELECT status FROM proposals WHERE id = ?",
                (proposal_id,),
            ).fetchone()
            if not existing:
                raise KeyError(f"Proposal '{proposal_id}' not found")
            raise ValueError(
                f"Proposal '{proposal_id}' is '{existing[0]}', not pending"
            )
    finally:
        conn.close()

    return {
        "proposal_id": proposal_id,
        "status": "withdrawn",
        "proposer": proposer,
    }
