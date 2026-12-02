"""A store moved while a model-call check reads its level.

In a parallel run one worker can move the store between another worker's
identity check and its read of the level; the read then fails with an I/O
error. The refusal names the move, as the identity check would have.
"""

import os
import sqlite3
from unittest.mock import patch

import pytest

from reasons import api, model_calls


@pytest.fixture(autouse=True)
def no_switch_in_env(monkeypatch):
    monkeypatch.delenv(model_calls.NO_MODEL_ENV, raising=False)


def fresh(tmp_path, name):
    db = str(tmp_path / name)
    api.init_db(db_path=db)
    return db


class TestStoreMovedDuringALevelRead:
    """A store moved after the identity check and before the read (another
    worker of a parallel run can move it) is named as moved, not as an
    unreadable level; both refuse."""

    def test_read_failing_after_a_move_names_the_move(self, tmp_path):
        db = fresh(tmp_path, "run.db")

        def moved_then_failed(path, as_store=False):
            os.rename(path, path + ".moved")
            raise sqlite3.OperationalError("disk I/O error")

        with model_calls.using_store(db):
            with patch.object(model_calls, "_read_sqlite_level", moved_then_failed):
                with pytest.raises(model_calls.ModelCallsRefused) as e:
                    model_calls.check_model_calls()
        assert "no longer" in str(e.value)

    def test_read_failing_in_place_still_says_unreadable(self, tmp_path):
        db = fresh(tmp_path, "run.db")

        def failed(path, as_store=False):
            raise sqlite3.OperationalError("disk I/O error")

        with model_calls.using_store(db):
            with patch.object(model_calls, "_read_sqlite_level", failed):
                with pytest.raises(model_calls.ModelCallsRefused) as e:
                    model_calls.check_model_calls()
        assert "cannot be read (disk I/O error)" in str(e.value)
