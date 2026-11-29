"""Terminal progress and diagnostics rollback at checkpoint boundaries."""

import io
from types import SimpleNamespace

import pandas as pd
import pytest

from src.data.io import TrainingDiagnostics
from src.rl.training import progress


def metrics(iteration, elapsed):
    return {
        "iteration": iteration,
        "mean_reward": -0.1,
        "loss": 0.2,
        "approximate_kl": 0.001,
        "clip_fraction": 0.0,
        "n_transitions": 8,
        "n_updates": 2,
        "iteration_seconds": 1.0,
        "elapsed_seconds": elapsed,
    }


def test_diagnostics_resume_removes_uncheckpointed_and_torn_rows(tmp_path, monkeypatch):
    monkeypatch.setenv("AQF_DATA_DIR", str(tmp_path))
    with TrainingDiagnostics("rollback", 0, False) as log:
        log.append(metrics(1, 1))
        log.append(metrics(2, 2))
        log.append(metrics(3, 3))
        path = log.path
    with path.open("a") as stream:
        stream.write("4,partial")
    with TrainingDiagnostics("rollback", 2, True) as log:
        assert log.elapsed_seconds == 2
        log.append(metrics(3, 4))
    frame = pd.read_csv(path)
    assert frame.iteration.tolist() == [1, 2, 3]
    assert frame.elapsed_seconds.tolist() == [1, 2, 4]


def test_diagnostics_torn_iteration_prefix_and_legacy_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("AQF_DATA_DIR", str(tmp_path))
    with TrainingDiagnostics("legacy", 12, True) as log:
        assert log.elapsed_seconds == 0
        log.append(metrics(13, 1))
        path = log.path
    with path.open("a") as stream:
        stream.write("1")
    with TrainingDiagnostics("legacy", 13, True) as log:
        assert log.elapsed_seconds == 1
    assert pd.read_csv(path).iteration.tolist() == [13]
    with pytest.raises(FileExistsError):
        TrainingDiagnostics("legacy", 0, False)


def test_progress_eta_elapsed_checkpoint_and_redirected_output(monkeypatch):
    stream = io.StringIO()
    clock = [0.0]
    monkeypatch.setattr(progress.sys, "stderr", stream)
    monkeypatch.setattr(progress, "time", SimpleNamespace(perf_counter=lambda: clock[0]))
    with progress.TrainingProgress(20, 10, True, elapsed=60, checkpoint_iteration=10) as display:
        assert "50.0%" in stream.getvalue()
        clock[0] = 5.0
        display.update(11, metrics(11, 65), 11)
    output = stream.getvalue()
    assert "elapsed 00:01:05" in output
    assert "ETA 00:00:45" in output
    assert "5.00s/it" in output
    assert "reward -0.1" in output and "loss 0.2" in output and "saved 11" in output
    assert "\r" not in output and "\033" not in output


def test_tty_redraw_and_disabled_display(monkeypatch):
    class Terminal(io.StringIO):
        def isatty(self):
            return True

    stream = Terminal()
    monkeypatch.setattr(progress.sys, "stderr", stream)
    with progress.TrainingProgress(2, 0, True) as display:
        display.update(1, metrics(1, 1), None)
        display.update(2, metrics(2, 2), None)
    output = stream.getvalue()
    assert "\r\033[K" in output
    assert "100.0%" in output and "ETA 00:00:00" in output
    stream.seek(0)
    stream.truncate()
    with progress.TrainingProgress(2, 0, False) as display:
        display.update(1, metrics(1, 1), None)
    assert stream.getvalue() == ""
