"""Build dispatch and cache-scope regressions; no WRDS connection."""

import sys
from types import SimpleNamespace

import pandas as pd

from src.data import build
from src.data.actions import fetch_distributions


def test_all_includes_actions_and_reuses_one_session(monkeypatch):
    calls = []
    session = SimpleNamespace(close=lambda: calls.append("close"))
    monkeypatch.setattr(build, "WrdsSession", lambda *args, **kwargs: session)
    monkeypatch.setattr(build, "resolve_wrds_username", lambda value: None)
    for target in build.TARGETS:
        monkeypatch.setitem(
            build.TARGETS, target, lambda actual, start, name=target: calls.append((name, actual, start))
        )
    monkeypatch.setattr(sys, "argv", ["build", "--all", "--start-date", "1991-01-02"])
    build.main()
    assert [row[0] for row in calls[:-1]] == ["market", "constituents", "stocks", "actions"]
    assert all(row[1] is session and row[2] == "1991-01-02" for row in calls[:-1])
    assert calls[-1] == "close"


def test_actions_target_is_independent_of_stock_rebuild(monkeypatch):
    calls = []
    session = SimpleNamespace(close=lambda: calls.append("close"))
    monkeypatch.setattr(build, "WrdsSession", lambda *args, **kwargs: session)
    monkeypatch.setattr(build, "resolve_wrds_username", lambda value: None)
    monkeypatch.setattr(
        build,
        "fetch_distributions",
        lambda actual, start: calls.append((actual, start)) or pd.DataFrame({"permno": [1]}),
    )
    monkeypatch.setattr(sys, "argv", ["build", "actions"])
    build.main()
    assert calls == [(session, build.DEFAULT_START), "close"]


def test_distribution_query_matches_stock_universe_and_keeps_all_components():
    calls = []
    sentinel = pd.DataFrame({"permno": [1]})
    session = SimpleNamespace(pull=lambda *args, **kwargs: calls.append((args, kwargs)) or sentinel)
    assert fetch_distributions(session, "1991-01-02") is sentinel
    args, _ = calls[0]
    assert args[:2] == ("wrds_crsp", "stock_distributions")
    query = " ".join(args[2].split())
    assert "d.disexdt >= '1991-01-02'" in query
    assert "select permno from crsp.dsp500list_v2 where mbrenddt >= '1991-01-02'" in query
    assert "disordinaryflg =" not in query  # ingestion keeps unsupported and ordinary events too
