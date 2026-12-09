"""mem_guard: the after-stop hook runs detached, only when set, and never raises."""
import io
from unittest import mock

from flightrec import mem_guard


def test_after_stop_empty_starts_nothing():
    with mock.patch.object(mem_guard.subprocess, "Popen") as popen:
        mem_guard._run_after_stop("", io.StringIO())
    popen.assert_not_called()


def test_after_stop_runs_detached_with_time_limit():
    log = io.StringIO()
    with mock.patch.object(mem_guard.subprocess, "Popen") as popen:
        mem_guard._run_after_stop("echo hi", log)
    args, kwargs = popen.call_args
    assert args[0] == ["timeout", str(mem_guard.AFTER_STOP_LIMIT_S), "sh", "-c", "echo hi"]
    assert kwargs["start_new_session"] is True
    assert "after-stop started" in log.getvalue()


def test_after_stop_start_failure_is_logged_not_raised():
    log = io.StringIO()
    with mock.patch.object(mem_guard.subprocess, "Popen", side_effect=OSError("boom")):
        mem_guard._run_after_stop("x", log)
    assert "failed to start: boom" in log.getvalue()
