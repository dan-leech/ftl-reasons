"""Shared fixtures for tests."""

import os
import uuid

import pytest


def pytest_configure(config):
    config.addinivalue_line("markers", "pg: requires PostgreSQL (set DATABASE_URL)")


# A test must write into its temporary directory, never into the checkout.
# The run fails when a file or directory appears in the repository root that
# was not there when it started; artefacts of the test tools are allowed.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_TOOL_ARTEFACTS = {".pytest_cache", "__pycache__", ".venv", "uv.lock",
                   ".coverage", "coverage.xml", "htmlcov"}


def _root_entries():
    return {name for name in os.listdir(_REPO_ROOT)
            if name not in _TOOL_ARTEFACTS and not name.startswith(".coverage.")}


def pytest_sessionstart(session):
    session.config._root_entries_before = _root_entries()


def pytest_sessionfinish(session, exitstatus):
    before = getattr(session.config, "_root_entries_before", None)
    if before is None:
        return
    new = sorted(_root_entries() - before)
    if new:
        reporter = session.config.pluginmanager.get_plugin("terminalreporter")
        message = f"tests left new entries in the repository root: {', '.join(new)}"
        if reporter is not None:
            reporter.ensure_newline()
            reporter.write_line(message, red=True)
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


pg_available = bool(os.environ.get("DATABASE_URL"))
skip_no_pg = pytest.mark.skipif(not pg_available, reason="DATABASE_URL not set")


@pytest.fixture
def pg_api():
    """Provide a PgApi instance with a unique domain_id, cleaned up after test."""
    if not pg_available:
        pytest.skip("DATABASE_URL not set")

    from reasons.pg import PgApi

    conninfo = os.environ["DATABASE_URL"]
    domain_id = str(uuid.uuid4())
    api = PgApi(conninfo, domain_id)
    api.init_db()

    yield api

    # Clean up test data (rollback any failed transaction first)
    api.conn.rollback()
    with api.conn.cursor() as cur:
        for table in ("rms_propagation_log", "rms_justifications",
                      "rms_nogoods", "rms_network_meta", "rms_nodes"):
            cur.execute(f"DELETE FROM {table} WHERE domain_id = %s", (domain_id,))
    api.conn.commit()
    api.close()
